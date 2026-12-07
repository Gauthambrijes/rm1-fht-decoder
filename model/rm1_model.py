"""Reference models for the RM(1,m) FHT decoder.

Two models live here:

* ``decode_float``  - ideal soft ML decoding on real-valued channel outputs
                      (same algorithm as ml_decode_rm1 in the reed-muller-codes repo).
* ``decode_fixed``  - the bit-exact model of the RTL: integer inputs, integer
                      Hadamard transform, |.| and an argmax that keeps the
                      lowest index on ties. Its output must match the RTL exactly.

Conventions (shared with the reed-muller-codes repo):
* coordinate x of a codeword is the point of GF(2)^m whose bit i is x_i
* message u = [a0, a1, ..., am]; codeword c(x) = a0 + a.x (mod 2)
* BPSK: bit 0 -> +1, bit 1 -> -1, so positive soft values favour bit 0
"""

import numpy as np


# ---------------------------------------------------------------- encoding
def encode(m: int, u: np.ndarray) -> np.ndarray:
    """u: (batch, m+1) bits -> codewords (batch, 2^m) bits."""
    u = np.atleast_2d(u).astype(np.int64)
    n = 1 << m
    x = np.arange(n)
    bits = (x[:, None] >> np.arange(m)) & 1            # (n, m)
    return ((u[:, :1] + u[:, 1:] @ bits.T) % 2).astype(np.uint8)


# ---------------------------------------------------------------- transform
def fht(y: np.ndarray) -> np.ndarray:
    """Unnormalised Walsh-Hadamard transform along the last axis.

    Stage k (h = 2^k) combines elements i and i+h for every i with bit k
    clear: out[i] = a + b, out[i+h] = a - b. The RTL uses the same order.
    Works for float or integer arrays (integer arithmetic stays exact).
    """
    out = np.array(y, copy=True)
    n = out.shape[-1]
    h = 1
    while h < n:
        out = out.reshape(*out.shape[:-1], n // (2 * h), 2, h)
        a, b = out[..., 0, :].copy(), out[..., 1, :].copy()
        out[..., 0, :], out[..., 1, :] = a + b, a - b
        out = out.reshape(*out.shape[:-3], n)
        h *= 2
    return out


def _spectrum_to_message(spec: np.ndarray, m: int) -> np.ndarray:
    # np.argmax returns the FIRST maximum, i.e. the lowest index on ties.
    a = np.abs(spec).argmax(axis=1)
    a0 = spec[np.arange(len(a)), a] < 0
    u = np.zeros((len(a), m + 1), dtype=np.uint8)
    u[:, 0] = a0
    u[:, 1:] = (a[:, None] >> np.arange(m)) & 1
    return u


def decode_float(m: int, y: np.ndarray) -> np.ndarray:
    return _spectrum_to_message(fht(np.atleast_2d(y).astype(np.float64)), m)


def decode_fixed(m: int, q: np.ndarray) -> np.ndarray:
    """Bit-exact model of the RTL. q: integer soft values, shape (batch, 2^m)."""
    return _spectrum_to_message(fht(np.atleast_2d(q).astype(np.int64)), m)


# ---------------------------------------------------------------- quantiser
def quantise(y: np.ndarray, w: int, scale: float) -> np.ndarray:
    """Round y*scale to a signed w-bit integer, saturating at the ends."""
    lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
    return np.clip(np.rint(y * scale), lo, hi).astype(np.int64)


def awgn_channel(m: int, n_blocks: int, ebn0_db: float, rng: np.random.Generator):
    """Random messages through BPSK/AWGN. Returns (u, y)."""
    n, k = 1 << m, m + 1
    rate = k / n
    sigma = np.sqrt(1.0 / (2 * rate * 10 ** (ebn0_db / 10)))
    u = rng.integers(0, 2, (n_blocks, k), dtype=np.uint8)
    y = 1.0 - 2.0 * encode(m, u) + sigma * rng.standard_normal((n_blocks, n))
    return u, y


# ---------------------------------------------------------------- vector I/O
def to_hex_words(q: np.ndarray, w: int) -> list[str]:
    """Pack each row of signed w-bit values into one hex word, sample 0 in the LSBs."""
    n = q.shape[1]
    digits = (n * w + 3) // 4
    mask = (1 << w) - 1
    words = []
    for row in q:
        v = 0
        for i, s in enumerate(row):
            v |= (int(s) & mask) << (i * w)
        words.append(f"{v:0{digits}x}")
    return words


def msg_to_int(u: np.ndarray) -> np.ndarray:
    """Message bits [a0, a1..am] -> integer with a0 in bit 0 (the RTL's u_hat)."""
    return (u.astype(np.int64) << np.arange(u.shape[1])).sum(axis=1)
