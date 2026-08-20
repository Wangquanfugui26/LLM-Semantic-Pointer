"""微型 RoPE Transformer（纯 numpy，float64）。

用于对「语义指针 KV 缓存 + RoPE 位置补偿」做真实的数学验证，
而非占位哈希模拟。包含：

- 多头自注意力（因果掩码）
- RoPE（旋转位置编码，支持任意位置偏移）
- Pre-Norm LayerNorm + FFN
- KV 缓存：按 token 输出各层 K/V
- 指定位置复用缓存 KV 的前向（speculative forward）

实验只关心「缓存 KV 在另一位置复用后，注意力分布/隐状态/logits
与原生前向的差异」，因此无需训练，随机初始化即可。
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np


def rope_freqs(head_dim: int, theta: float = 10000.0) -> np.ndarray:
    """RoPE 频率表：freqs[i] = theta^(-2i/head_dim)。"""
    i = np.arange(0, head_dim, 2, dtype=np.float64)
    return 1.0 / (theta ** (i / head_dim))


def apply_rope(x: np.ndarray, positions: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """对最后一维（head_dim，偶数）施加 RoPE 旋转。

    x: [..., head_dim]；positions: [... ] 或与 x 前导维一致的数组。
    返回旋转后的 x（相同 shape）。
    """
    head_dim = x.shape[-1]
    half = head_dim // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    # positions -> [..., 1]，freqs -> [half]
    pos = np.asarray(positions, dtype=np.float64)[..., None]
    angles = pos * freqs  # [..., half]
    cos = np.cos(angles)
    sin = np.sin(angles)
    # 旋转：x1' = x1*cos - x2*sin ; x2' = x1*sin + x2*cos
    return np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)


def rope_compensate(k: np.ndarray, delta: int, freqs: np.ndarray) -> np.ndarray:
    """对缓存 K 向量做位置补偿：旋转 delta 角度。

    k: [L, n_heads, head_dim]（缓存时位置 0 的 K）。
    返回等价于「在位置 delta 处计算」的 K。
    """
    if delta == 0:
        return k
    L, n_heads, head_dim = k.shape
    pos = np.full((L,), delta, dtype=np.float64)
    # 对每个 token 的每个 head 施加相同旋转
    k_flat = k.reshape(-1, head_dim)
    pos_flat = np.repeat(pos, n_heads)
    return apply_rope(k_flat, pos_flat, freqs).reshape(L, n_heads, head_dim)


class MiniTransformer:
    """2 层微型 GPT 风格 Transformer（RoPE，Pre-Norm）。"""

    def __init__(
        self,
        vocab: int = 512,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 128,
        theta: float = 10000.0,
        seed: int = 42,
    ) -> None:
        self.vocab = vocab
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.head_dim = d_model // n_heads
        self.d_ff = d_ff
        self.theta = theta
        self.freqs = rope_freqs(self.head_dim, theta)

        rng = np.random.default_rng(seed)
        std = 0.02
        self.wte = rng.normal(0.0, std, (vocab, d_model))
        self.layers: List[dict] = []
        for _ in range(n_layers):
            layer = {
                "wq": rng.normal(0.0, std, (d_model, d_model)),
                "wk": rng.normal(0.0, std, (d_model, d_model)),
                "wv": rng.normal(0.0, std, (d_model, d_model)),
                "wo": rng.normal(0.0, std, (d_model, d_model)),
                "w1": rng.normal(0.0, std, (d_model, d_ff)),
                "w2": rng.normal(0.0, std, (d_ff, d_model)),
                "ln1_g": np.ones(d_model),
                "ln1_b": np.zeros(d_model),
                "ln2_g": np.ones(d_model),
                "ln2_b": np.zeros(d_model),
            }
            self.layers.append(layer)
        self.ln_f_g = np.ones(d_model)
        self.ln_f_b = np.zeros(d_model)

    # ---------- 基础运算 ----------
    @staticmethod
    def _layer_norm(x: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
        mean = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        return (x - mean) / np.sqrt(var + 1e-5) * g + b

    @staticmethod
    def _gelu(x: np.ndarray) -> np.ndarray:
        return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))

    @staticmethod
    def _softmax(x: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        if mask is not None:
            x = x + mask
        e = np.exp(x - x.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)

    # ---------- 前向 ----------
    def forward(
        self,
        tokens: np.ndarray,
        return_hidden: bool = False,
    ) -> Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]], Optional[List[np.ndarray]]]:
        """原生前向。

        tokens: [N] 词表索引。
        返回 (logits[N, vocab], kv_layers[(K, V) 每层 [N, n_heads, head_dim]], hiddens)。
        """
        N = tokens.shape[0]
        positions = np.arange(N, dtype=np.float64)
        x = self.wte[tokens]  # [N, d]
        kv_layers = []
        hiddens: List[np.ndarray] = [x]

        for layer in self.layers:
            # Pre-Norm -> QKV
            h = self._layer_norm(x, layer["ln1_g"], layer["ln1_b"])
            q = h @ layer["wq"]
            k = h @ layer["wk"]
            v = h @ layer["wv"]
            q = q.reshape(N, self.n_heads, self.head_dim)
            k = k.reshape(N, self.n_heads, self.head_dim)
            v = v.reshape(N, self.n_heads, self.head_dim)
            # RoPE 施加于 q/k
            q = apply_rope(q.reshape(-1, self.head_dim), np.repeat(positions, self.n_heads), self.freqs).reshape(
                N, self.n_heads, self.head_dim
            )
            k = apply_rope(k.reshape(-1, self.head_dim), np.repeat(positions, self.n_heads), self.freqs).reshape(
                N, self.n_heads, self.head_dim
            )
            kv_layers.append((k.copy(), v.copy()))

            # 因果注意力
            scores = np.einsum("nhd,mhd->nhm", q, k) / np.sqrt(self.head_dim)  # [N, H, N]
            mask = np.triu(np.full((N, N), -1e9), k=1)[:, None, :]  # [N, 1, N] 广播到 [N, H, N]
            attn = self._softmax(scores, mask)  # [N, H, N]
            out = np.einsum("nhm,mhd->nhd", attn, v).reshape(N, self.d_model) @ layer["wo"]
            x = x + out

            # FFN
            h = self._layer_norm(x, layer["ln2_g"], layer["ln2_b"])
            x = x + self._gelu(h @ layer["w1"]) @ layer["w2"]

            hiddens.append(x.copy())

        logits = self._layer_norm(x, self.ln_f_g, self.ln_f_b) @ self.wte.T
        if return_hidden:
            return logits, kv_layers, hiddens
        return logits, kv_layers, None

    def forward_with_spliced_kv(
        self,
        tokens: np.ndarray,
        kv_layers: List[Tuple[np.ndarray, np.ndarray]],
        splice_pos: int,
        splice_len: int,
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        """投机前向：位置 [splice_pos, splice_pos+splice_len) 的 KV 用缓存替代。

        用于验证「跳过静态块 Prefill、直接接续」时输出与原生前向的差异。
        tokens 必须是完整序列（含被替换的块）。
        返回 (logits, attn_dists)。
        """
        N = tokens.shape[0]
        positions = np.arange(N, dtype=np.float64)
        x = self.wte[tokens]
        attn_dists = []
        hiddens: List[np.ndarray] = [x]
        for li, layer in enumerate(self.layers):
            h = self._layer_norm(x, layer["ln1_g"], layer["ln1_b"])
            q = (h @ layer["wq"]).reshape(N, self.n_heads, self.head_dim)
            # 缓存 K/V 替换对应位置
            k_cached, v_cached = kv_layers[li]
            k = k_cached  # [N, H, D] 由外部准备（已补偿到目标位置）
            v = v_cached
            q = apply_rope(q.reshape(-1, self.head_dim), np.repeat(positions, self.n_heads), self.freqs).reshape(
                N, self.n_heads, self.head_dim
            )
            scores = np.einsum("nhd,mhd->nhm", q, k) / np.sqrt(self.head_dim)
            mask = np.triu(np.full((N, N), -1e9), k=1)[:, None, :]
            attn = self._softmax(scores, mask)
            attn_dists.append(attn[:, :, splice_pos : splice_pos + splice_len].copy())
            out = np.einsum("nhm,mhd->nhd", attn, v).reshape(N, self.d_model) @ layer["wo"]
            x = x + out

            h = self._layer_norm(x, layer["ln2_g"], layer["ln2_b"])
            x = x + self._gelu(h @ layer["w1"]) @ layer["w2"]
            hiddens.append(x.copy())

        logits = self._layer_norm(x, self.ln_f_g, self.ln_f_b) @ self.wte.T
        return logits, attn_dists, hiddens

    # ---------- 工具 ----------
    def prefill_block(self, block_tokens: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """离线 Prefill 一个语义块（位置 0 起），返回 (K, V) 拼接缓存。

        返回的 K 是「位置 0 处」的 K，复用需经 rope_compensate 补偿。
        """
        _, kv, _ = self.forward(block_tokens)
        K = np.stack([kv[li][0] for li in range(self.n_layers)], axis=0)  # [layers, L, H, D]
        V = np.stack([kv[li][1] for li in range(self.n_layers)], axis=0)
        return K, V

    def splice_kv_for_position(
        self,
        K: np.ndarray,
        V: np.ndarray,
        target_pos: int,
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """把缓存块 KV 补偿到目标位置，组织成 forward_with_spliced_kv 所需结构。

        注意：缓存块 K 是位置 0 的；整块平移到 target_pos 时，块内每个
        token 的绝对位置变为 target_pos + i，需要对 K 施加对应旋转。
        但 forward_with_spliced_kv 内部会用完整序列的 positions 对 q 做 RoPE，
        而 K 需要与目标位置的 q 对齐 —— 这里直接返回补偿后的 K/V 全量填充。
        """
        L = K.shape[0]
        n_layers = K.shape[1]
        n_heads = K.shape[2]
        head_dim = K.shape[3]
        layers = []
        for li in range(n_layers):
            k_li = K[:, li].copy()  # [L, H, D]
            v_li = V[:, li].copy()
            # 块内每个 token 的绝对位置 = target_pos + i
            pos = np.arange(L, dtype=np.float64) + target_pos
            k_comp = apply_rope(
                k_li.reshape(-1, head_dim),
                np.repeat(pos, n_heads),
                self.freqs,
            ).reshape(L, n_heads, head_dim)
            layers.append((k_comp, v_li))
        return layers


def flops_estimate(
    N: int,
    block_len: int,
    vocab: int,
    d_model: int,
    n_heads: int,
    n_layers: int,
    d_ff: int,
) -> Tuple[float, float]:
    """估算 Prefill FLOPs（乘加计数，单位 MAC）。

    返回 (全量 N 的 FLOPs, 剔除静态块后的 FLOPs)。
    每层：QKV 投影 3*N*d*d；注意力 scores N*N*d（N*N*head_dim*n_heads）；
    attn@V N*N*d；输出投影 N*d*d；FFN 2*N*d*d_ff。共 n_layers 层 + embedding 查表不计。
    """
    head_dim = d_model // n_heads

    def layer_flops(n: int) -> float:
        attn_scores = n * n * n_heads * head_dim  # 即 N*N*d
        return (
            3 * n * d_model * d_model          # QKV
            + attn_scores                       # scores
            + attn_scores                       # attn@V
            + n * d_model * d_model             # 输出投影
            + 2 * n * d_model * d_ff            # FFN
        )

    total = n_layers * layer_flops(N)
    reduced = n_layers * layer_flops(N - block_len)
    return float(total), float(reduced)
