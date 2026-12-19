"""Bit-exact reference of the tile datapath, docs/spec_v1.md sections 4-5.

run_tile() follows the canonical loop of spec 5.1 word by word, so it also checks the SRAM/stream packing.
"""

import json
from pathlib import Path

import numpy as np

N_LANE = 16
K_PAR = 4
W_BITS = 2
WW = N_LANE * K_PAR * W_BITS          # 128-bit weight word
M_MAX = (1 << 16) - 1
SH_MAX = 31
ACC_W = 24                            # spec 3, signed accumulator

CODE_ZERO, CODE_POS, CODE_NEG = 0b00, 0b01, 0b11


# ---------------------------------------------------------------- ternary codes and packing

def encode(t: np.ndarray) -> np.ndarray:
    """{-1, 0, +1} -> 2-bit codes (spec 4)."""
    t = np.asarray(t)
    if not np.isin(t, (-1, 0, 1)).all():
        raise ValueError("weights must be ternary")
    return np.where(t == 1, CODE_POS, np.where(t == -1, CODE_NEG, CODE_ZERO)).astype(np.uint8)


def decode(c: np.ndarray) -> np.ndarray:
    """2-bit codes -> {-1, 0, +1}; reserved 2'b10 decodes to 0."""
    c = np.asarray(c)
    return np.where(c == CODE_POS, 1, np.where(c == CODE_NEG, -1, 0)).astype(np.int64)


def ceil_to(n: int, m: int) -> int:
    return -(-n // m) * m


def pad_matrix(w: np.ndarray) -> np.ndarray:
    """Zero-pad (N, K) to (ceil N_LANE, ceil K_PAR)."""
    n, k = w.shape
    return np.pad(w, ((0, ceil_to(n, N_LANE) - n), (0, ceil_to(k, K_PAR) - k)))


def pack_words(w: np.ndarray) -> list[int]:
    """Ternary (N, K) -> 128-bit words, rg outer, kb inner; bit[(lane*K_PAR + j)*2 +: 2] = W[rg*N_LANE+lane][kb*K_PAR+j]."""
    codes = encode(pad_matrix(w))
    n, k = codes.shape
    shifts = (np.arange(K_PAR) * W_BITS).astype(np.uint8)
    words = []
    for rg in range(n // N_LANE):
        for kb in range(k // K_PAR):
            blk = codes[rg * N_LANE:(rg + 1) * N_LANE, kb * K_PAR:(kb + 1) * K_PAR]
            lane_bytes = (blk << shifts).sum(axis=1).astype(np.uint8)       # byte `lane` = 4 codes of that lane
            words.append(int.from_bytes(lane_bytes.tobytes(), "little"))
    return words


def unpack_word(word: int) -> np.ndarray:
    """128-bit word -> (N_LANE, K_PAR) codes."""
    b = np.frombuffer(word.to_bytes(WW // 8, "little"), dtype=np.uint8)
    return np.stack([(b >> (W_BITS * j)) & 0b11 for j in range(K_PAR)], axis=1)


# ---------------------------------------------------------------- requant and parameters

def requant(acc, bias, m, sh, relu: bool) -> np.ndarray:
    """INT8 output of spec 5.3: clamp(((acc + bias) * M + 2^(SH-1)) >>> SH, lo, 127)."""
    z = np.asarray(acc, dtype=np.int64) + np.asarray(bias, dtype=np.int64)
    sh = np.asarray(sh, dtype=np.int64)
    p = z * np.asarray(m, dtype=np.int64)
    rnd = np.where(sh > 0, np.int64(1) << np.maximum(sh - 1, 0), 0)
    return np.clip((p + rnd) >> sh, 0 if relu else -128, 127)


def pack_params(bias, m, sh) -> list[int]:
    """Per-channel 64-bit entries: [31:0] bias, [47:32] M, [52:48] SH."""
    bias, m, sh = (np.asarray(a, dtype=np.int64) for a in (bias, m, sh))
    if ((m < 0) | (m > M_MAX)).any() or ((sh < 0) | (sh > SH_MAX)).any():
        raise ValueError("M or SH out of range")
    if ((bias < -(1 << 31)) | (bias >= (1 << 31))).any():
        raise ValueError("bias out of INT32 range")
    return [(int(b) & 0xFFFF_FFFF) | (int(mm) << 32) | (int(s) << 48) for b, mm, s in zip(bias, m, sh)]


def unpack_param(e: int) -> tuple[int, int, int]:
    bias = e & 0xFFFF_FFFF
    return bias - (1 << 32) if bias >> 31 else bias, (e >> 32) & M_MAX, (e >> 48) & 0x1F


def fit_scale(scale: float) -> tuple[int, int]:
    """Largest SH <= 31 with M = floor(scale * 2^SH + 0.5) <= 65535."""
    for sh in range(SH_MAX, -1, -1):
        m = int(np.floor(scale * 2.0 ** sh + 0.5))
        if m <= M_MAX:
            return m, sh
    raise ValueError(f"scale {scale} too large for M_W = 16")


# ---------------------------------------------------------------- tile

def run_tile(words: list[int], x_buf: np.ndarray, cfg: dict, params: list[int] | None = None) -> np.ndarray:
    """Canonical loop of spec 5.1. Returns Y as (T, N): INT8 if cfg['out'] == 0, INT32 if 1."""
    k, n, t_len = cfg["K"], cfg["N"], cfg["T"]
    if k % K_PAR or n % N_LANE:
        raise ValueError("K must be a multiple of K_PAR and N of N_LANE")
    if (t_len - 1) * cfg["X_STRIDE"] + k + cfg["X_BASE"] > len(x_buf):
        raise ValueError("window runs past X buffer")
    x_buf = np.asarray(x_buf, dtype=np.int64)
    nkb = k // K_PAR
    dec = [decode(unpack_word(words[cfg["W_BASE"] + i])) for i in range(n // N_LANE * nkb)]
    if cfg["out"] == 0:
        bias, m, sh = (np.array(v) for v in zip(*(unpack_param(params[cfg["P_BASE"] + c]) for c in range(n))))
    y = np.zeros((t_len, n), dtype=np.int64)
    for t in range(t_len):
        base = cfg["X_BASE"] + t * cfg["X_STRIDE"]
        for rg in range(n // N_LANE):
            acc = np.zeros(N_LANE, dtype=np.int64)
            for kb in range(nkb):
                acc += dec[rg * nkb + kb] @ x_buf[base + kb * K_PAR: base + (kb + 1) * K_PAR]
            if ((acc < -(1 << (ACC_W - 1))) | (acc >= (1 << (ACC_W - 1)))).any():
                raise OverflowError(f"accumulator overflow, ACC_W = {ACC_W}")
            rows = slice(rg * N_LANE, (rg + 1) * N_LANE)
            y[t, rows] = acc if cfg["out"] == 1 else requant(acc, bias[rows], m[rows], sh[rows], cfg["relu"])
    return y


def conv_x_buffer(x: np.ndarray, ksize: int) -> tuple[np.ndarray, int]:
    """(Cin, L) INT8 -> time-major X buffer with 'same' zero padding plus zero tail for K_pad over-read; returns (buf, K_pad)."""
    cin, length = x.shape
    p = ksize // 2
    k = ksize * cin
    k_pad = ceil_to(k, K_PAR)
    buf = np.pad(x.T, ((p, p), (0, 0))).reshape(-1)
    return np.pad(buf, (0, k_pad - k)), k_pad


def conv_matrix(w: np.ndarray) -> np.ndarray:
    """w[co][ci][k] -> W[co][k*Cin + ci] (kci order, spec 5.2)."""
    return w.transpose(0, 2, 1).reshape(w.shape[0], -1)


# ---------------------------------------------------------------- hex export

def write_hex(path: Path, values, bits: int) -> None:
    """One two's-complement value per line, for $readmemh."""
    mask = (1 << bits) - 1
    digits = bits // 4
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="\n") as f:
        for v in values:
            f.write(f"{int(v) & mask:0{digits}x}\n")


def read_hex(path: Path, bits: int, signed: bool = True) -> list[int]:
    out = []
    for line in Path(path).read_text().split():
        v = int(line, 16)
        out.append(v - (1 << bits) if signed and v >> (bits - 1) else v)
    return out


def write_cfg(path: Path, cfg: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="\n") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
