"""loadwire: two-shot, four-channel little-endian i16 wire transport.

Public API:
    Encoder().first(a, b, emit)   -> emits slots 0..2 (first shot)
    Encoder().last(c, d, emit)    -> emits slots 3..6 (second shot)
    Receiver(n, deliver).slot(i, chunks) / .cut() / .finish()
"""

from .codec import (
    CHUNK_LIMIT,
    CHANNEL_NAMES,
    CRC_SIZE,
    FIRST_SLOTS,
    HEADER_SIZE,
    KIND_GF2,
    KIND_RAW,
    KIND_XOR,
    LAST_SLOTS,
    MAGIC,
    MAX_N,
    MIN_N,
    VERSION,
    Encoder,
    Receiver,
)

__all__ = [
    "Encoder",
    "Receiver",
    "MAGIC",
    "VERSION",
    "HEADER_SIZE",
    "CRC_SIZE",
    "CHUNK_LIMIT",
    "MIN_N",
    "MAX_N",
    "KIND_RAW",
    "KIND_XOR",
    "KIND_GF2",
    "FIRST_SLOTS",
    "LAST_SLOTS",
    "CHANNEL_NAMES",
]
