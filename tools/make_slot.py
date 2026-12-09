#!/usr/bin/env python3
"""Standalone loadwire slot builder (standard library only).

This script reproduces the exact slot frame documented in loadwire/codec.py
without importing the package, so a wire harness can forge slots by itself.

Slot frame (big-endian framing fields; the payload is untouched channel
bytes, themselves little-endian i16 samples):

    magic   u32  0x4C574952 ("LWIR")
    ver    u8   1
    slot   u8   global slot index 0..6
    kind   u8   0 = raw channel, 1 = XOR parity, 2 = GF(256) parity
    rsv    u8   0
    n      u32 channel length n (even, 2..1048576); payload length is also n
    payload n bytes
    crc    u32 zlib.crc32 over all preceding bytes

Total frame length = n + 16 <= n + 32.  First-shot rows (slots 0..2):
    0 = a, 1 = b, 2 = a XOR b.
Second-shot rows (slots 3..6):
    3 = c, 4 = d, 5 = c XOR d, 6 = c XOR gf256_mul(2, d),
with GF(2^8) modulus 0x11D.

Usage:
    python3 make_slot.py raw    SLOT N INFILE OUTFILE
    python3 make_slot.py xor    SLOT N INFILE1 INFILE2 OUTFILE
    python3 make_slot.py gf256  SLOT N INFILE_C INFILE_D OUTFILE
    python3 make_slot.py selftest

'-' means stdin/stdout where an in/out file is expected.  Reads and writes
stream in 32 KiB blocks; parity commands keep only one block per input in
memory at a time.
"""

from __future__ import annotations

import sys
import zlib

MAGIC = 0x4C574952
VERSION = 1
HEADER_SIZE = 12
CRC_SIZE = 4
BLOCK = 32 * 1024
KIND_RAW, KIND_XOR, KIND_GF2 = 0, 1, 2
_POLY = 0x11D


def build_gf_tables() -> tuple[list[int], list[int]]:
    exp = [0] * 512
    log = [0] * 256
    x = 1
    for i in range(255):
        exp[i] = x
        log[x] = i
        x <<= 1
        if x & 0x100:
            x ^= _POLY
    for i in range(255, 512):
        exp[i] = exp[i - 255]
    return exp, log


_EXP, _LOG = build_gf_tables()
# gf256_mul(2, v) table, needed by the slot-6 parity.
_MUL2 = bytes(
    _EXP[_LOG[v] + 1] if v else 0 for v in range(256)
)


def xor_bytes(left: bytes, right: bytes) -> bytes:
    n = len(left)
    return (
        int.from_bytes(left, "big") ^ int.from_bytes(right, "big")
    ).to_bytes(n, "big")


def header(slot: int, kind: int, n: int) -> bytes:
    return (
        MAGIC.to_bytes(4, "big")
        + bytes((VERSION, slot, kind, 0))
        + n.to_bytes(4, "big")
    )


def _open_read(path: str):
    return sys.stdin.buffer if path == "-" else open(path, "rb")


def _open_write(path: str):
    return sys.stdout.buffer if path == "-" else open(path, "wb")


def _read_exact(stream, n: int) -> bytes:
    data = stream.read(n)
    if len(data) != n:
        raise SystemExit(
            f"input too short: need {n} bytes, got {len(data)}"
        )
    extra = stream.read(1)
    if extra:
        raise SystemExit("input has trailing bytes beyond declared n")
    return data


def write_raw(slot: int, n: int, in_path: str, out_path: str) -> None:
    with _open_read(in_path) as src, _open_write(out_path) as dst:
        data = _read_exact(src, n)
        hdr = header(slot, KIND_RAW, n)
        dst.write(hdr)
        dst.write(data)
        dst.write(zlib.crc32(hdr + data).to_bytes(4, "big"))


def _stream_parity(
    slot: int,
    kind: int,
    n: int,
    left_path: str,
    right_path: str,
    out_path: str,
    transform_right,
) -> None:
    hdr = header(slot, kind, n)
    with (
        _open_read(left_path) as left,
        _open_read(right_path) as right,
        _open_write(out_path) as dst,
    ):
        dst.write(hdr)
        running = zlib.crc32(hdr)
        remaining = n
        while remaining:
            size = min(BLOCK, remaining)
            lb = left.read(size)
            rb = right.read(size)
            if len(lb) != size or len(rb) != size:
                raise SystemExit("an input ended before n bytes")
            rb = transform_right(rb)
            block = xor_bytes(lb, rb)
            running = zlib.crc32(block, running)
            dst.write(block)
            remaining -= size
        if left.read(1) or right.read(1):
            raise SystemExit("an input has trailing bytes beyond declared n")
        dst.write((running & 0xFFFFFFFF).to_bytes(4, "big"))


def write_xor(slot: int, n: int, p1: str, p2: str, out_path: str) -> None:
    _stream_parity(slot, KIND_XOR, n, p1, p2, out_path, lambda b: b)


def write_gf256(slot: int, n: int, c_path: str, d_path: str, out_path: str) -> None:
    _stream_parity(
        slot, KIND_GF2, n, c_path, d_path, out_path,
        lambda b: b.translate(_MUL2),
    )


def selftest() -> None:
    """Round-trip check of the framing layout and GF(256) identities."""
    n = 256
    a = bytes((i * 7) & 0xFF for i in range(n))
    b = bytes((i * 13 + 5) & 0xFF for i in range(n))

    hdr = header(0, KIND_RAW, n)
    frame = hdr + a + zlib.crc32(hdr + a).to_bytes(4, "big")
    assert len(frame) == n + HEADER_SIZE + CRC_SIZE
    assert frame[:4] == b"LWIR"
    assert frame[4:8] == bytes((VERSION, 0, KIND_RAW, 0))
    assert int.from_bytes(frame[8:12], "big") == n

    # XOR parity recovers a from b and the parity.
    parity = bytes(x ^ y for x, y in zip(a, b))
    assert bytes(x ^ y for x, y in zip(parity, b)) == a

    # GF(256): the mul-2 table must be the standard AES doubling.
    expected = bytearray(n)
    for i, v in enumerate(b):
        v <<= 1
        if v & 0x100:
            v ^= _POLY
        expected[i] = v
    assert b.translate(_MUL2) == bytes(expected)

    # Slot-6 identity: slot6 = c XOR mul2(d), so
    # d = mul_inv2(slot6 XOR c).
    inv2 = _EXP[255 - _LOG[2]]
    inv2_table = bytes(
        _EXP[_LOG[v] + _LOG[inv2]] if v else 0 for v in range(256)
    )
    slot6 = bytes(x ^ y for x, y in zip(a, b.translate(_MUL2)))
    recovered_d = xor_bytes(slot6, a).translate(inv2_table)
    assert recovered_d == b
    print("selftest OK")


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[1] == "selftest":
        selftest()
        return 0
    if len(argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    cmd = argv[1]
    slot = int(argv[2])
    if not 0 <= slot <= 6:
        print("slot must be 0..6", file=sys.stderr)
        return 2
    if cmd == "raw" and len(argv) == 6:
        write_raw(slot, int(argv[3]), argv[4], argv[5])
    elif cmd == "xor" and len(argv) == 7:
        write_xor(slot, int(argv[3]), argv[4], argv[5], argv[6])
    elif cmd == "gf256" and len(argv) == 7:
        write_gf256(slot, int(argv[3]), argv[4], argv[5], argv[6])
    else:
        print(__doc__, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
