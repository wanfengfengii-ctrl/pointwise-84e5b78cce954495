"""GF(256) arithmetic used by the second-shot erasure code.

The field is GF(2^8) with the standard AES/Rijndael reduction polynomial
``x^8 + x^4 + x^3 + x + 1`` (``0x11D``).  Only the standard library is used;
the log/antilog tables are 256 bytes each, computed once at import time.
"""

_POLY = 0x11D

# exp[i] = generator (0x03) ** i, log[v] = discrete logarithm of v.
_exp = [0] * 512
_log = [0] * 256

_x = 1
for _i in range(255):
    _exp[_i] = _x
    _log[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= _POLY
for _i in range(255, 512):
    _exp[_i] = _exp[_i - 255]


def mul(a: int, b: int) -> int:
    """Multiply two field elements."""
    if a == 0 or b == 0:
        return 0
    return _exp[_log[a] + _log[b]]


def inverse(a: int) -> int:
    """Multiplicative inverse of a non-zero field element."""
    return _exp[255 - _log[a]]


# Scaled multiplication tables: _MULT[c][v] == mul(c, v), kept as bytes so a
# block transform is a C-level translate instead of a Python per-byte loop.
_MULT = [bytes(mul(c, v) for v in range(256)) for c in range(256)]


def combine_blocks(coef_a: int, a, coef_b: int, b) -> bytes:
    """Return coef_a*a XOR coef_b*b over GF(256) for equal-length blocks."""
    if coef_a == 1 and coef_b == 1:
        n = len(a)
        return (
            int.from_bytes(a, "big") ^ int.from_bytes(b, "big")
        ).to_bytes(n, "big")
    left = a if coef_a == 1 else a.translate(_MULT[coef_a])
    right = b if coef_b == 1 else b.translate(_MULT[coef_b])
    n = len(a)
    return (
        int.from_bytes(left, "big") ^ int.from_bytes(right, "big")
    ).to_bytes(n, "big")


def scale_block(coef: int, block, out=None) -> bytearray:
    """Return every byte of *block* multiplied by *coef* in GF(256).

    When *out* is given it must be a writable buffer of the same length and
    is written in place and returned, avoiding per-block allocations.
    """
    if out is None:
        out = bytearray(len(block))
    if coef == 1:
        out[:] = block
        return out
    if coef == 0:
        out[:] = b"\x00" * len(block)
        return out
    table = _MULT[coef]
    if isinstance(block, memoryview):
        block = block.tobytes()
    out[:] = block.translate(table)
    return out
