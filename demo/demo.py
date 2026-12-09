#!/usr/bin/env python3
"""End-to-end demonstration of the loadwire two-shot protocol.

Flow:
  1. Four little-endian i16 channels are prepared.  Channel ``a`` is built so
     the actually delivered samples include the i16 extremes -32768 and 32767.
  2. A deliberately corrupted slot is shown being rejected in a controlled
     way (counted as one bad slot, never delivered as data).
  3. A real shift with one first-shot and one second-shot loss is run; the
     receiver reconstructs every channel from the erasure slots.
  4. The peak-to-peak value is computed from the *received* (reconstructed)
     bytes and must equal 32767 - (-32768) = 65535.

Run:  python3 demo/demo.py
Exits non-zero on any failed expectation.
"""

from __future__ import annotations

import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import loadwire  # noqa: E402

N = 8 * 1024  # even n, well inside [2, 1048576]


def build_channels() -> dict[str, bytes]:
    # Channel a: deterministic i16 values spanning the full legal range,
    # with both extremes pinned at known positions.
    count = N // 2
    samples_a = [
        -32768 + int(65535 * i / max(1, count - 1)) for i in range(count)
    ]
    samples_a[0] = -32768
    samples_a[-1] = 32767
    a = struct.pack("<%dh" % count, *samples_a)

    base = bytearray()
    x = 0x1234ABCD
    while len(base) < N:
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        x &= 0xFFFFFFFF
        base += x.to_bytes(4, "big")
    b = bytes((v + 11) & 0xFF for v in base[:N])
    c = bytes((v + 23) & 0xFF for v in base[:N])
    d = bytes((v + 47) & 0xFF for v in base[:N])
    return {"a": a, "b": b, "c": c, "d": d}


class Wire:
    """In-memory wire with per-shot loss/corruption injection."""

    def __init__(self, drop=(), corrupt=()) -> None:
        self.frames: dict[int, bytes] = {}
        self.drop = set(drop)
        self.corrupt = set(corrupt)

    def emit(self, slot: int, chunks) -> None:
        frame = b"".join(chunks)
        if slot in self.drop:
            return
        if slot in self.corrupt:
            ba = bytearray(frame)
            ba[loadwire.HEADER_SIZE + 3] ^= 0xA5  # payload bit flip
            frame = bytes(ba)
        self.frames[slot] = frame


class Sink:
    def __init__(self) -> None:
        self.got: dict[str, bytes] = {}
        self.order: list[str] = []

    def deliver(self, name: str, chunks) -> None:
        assert name not in self.got, f"{name} delivered twice"
        parts = []
        for piece in chunks:
            assert isinstance(piece, bytes)
            assert len(piece) <= loadwire.CHUNK_LIMIT
            parts.append(piece)
        data = b"".join(parts)
        assert len(data) == N
        self.got[name] = data
        self.order.append(name)


def controlled_rejection(channels: dict[str, bytes]) -> None:
    """A corrupted slot is counted bad but never breaks the shift."""
    print("[1] Controlled rejection of a malformed slot")
    wire = Wire(corrupt=(6,))  # damage one second-shot parity slot
    sink = Sink()
    enc = loadwire.Encoder()
    recv = loadwire.Receiver(N, sink.deliver)

    enc.first(channels["a"], channels["b"], wire.emit)
    for slot in loadwire.FIRST_SLOTS:
        recv.slot(slot, iter([wire.frames[slot]]))
    recv.cut()

    enc.last(channels["c"], channels["d"], wire.emit)
    bad_seen = 0
    for slot in loadwire.LAST_SLOTS:
        before = recv._bad_last
        recv.slot(slot, iter([wire.frames[slot]]))
        if recv._bad_last > before:
            bad_seen += 1
            print(f"    slot {slot}: CRC mismatch -> counted as one bad slot")
    verdict = recv.finish()
    print(f"    finish() -> {verdict!r}; bad slot was isolated, no bad data delivered")
    assert bad_seen == 1
    assert verdict == "accepted"
    assert set(sink.got) == set(loadwire.CHANNEL_NAMES)


def lossy_shift(channels: dict[str, bytes]):
    """One loss per shot; everything is reconstructed from received bytes."""
    print("\n[2] Real shift with one loss per shot")
    wire = Wire(drop=(2, 5))  # XOR parity of each shot is missing
    sink = Sink()
    enc = loadwire.Encoder()
    recv = loadwire.Receiver(N, sink.deliver)

    enc.first(channels["a"], channels["b"], wire.emit)
    for slot in loadwire.FIRST_SLOTS:
        if slot in wire.frames:
            recv.slot(slot, iter([wire.frames[slot]]))
        else:
            print(f"    slot {slot}: lost on the wire (empty offer)")
            recv.slot(slot, iter([]))
    recv.cut()

    enc.last(channels["c"], channels["d"], wire.emit)
    for slot in loadwire.LAST_SLOTS:
        if slot in wire.frames:
            recv.slot(slot, iter([wire.frames[slot]]))
        else:
            print(f"    slot {slot}: lost on the wire (empty offer)")
            recv.slot(slot, iter([]))
    verdict = recv.finish()
    print(f"    finish() -> {verdict!r}")
    return sink, verdict


def peak_to_peak(data: bytes) -> int:
    samples = struct.unpack("<%dh" % (len(data) // 2), data)
    return max(samples) - min(samples)


def main() -> int:
    channels = build_channels()
    controlled_rejection(channels)
    sink, verdict = lossy_shift(channels)

    assert verdict == "accepted"
    assert sink.order == list(loadwire.CHANNEL_NAMES)
    for name in loadwire.CHANNEL_NAMES:
        assert sink.got[name] == channels[name], f"{name} mismatch"
    print("    all four channels reconstructed byte-for-byte in order a,b,c,d")

    print("\n[3] Peak-to-peak from the actually received channel a")
    received_a = sink.got["a"]
    samples = struct.unpack("<%dh" % (N // 2), received_a)
    lo, hi = min(samples), max(samples)
    pp = peak_to_peak(received_a)
    print(f"    received min={lo}, max={hi}, peak-to-peak={pp}")
    assert lo == -32768 and hi == 32767
    assert pp == 65535
    print("\nDEMO OK: peak-to-peak = 65535")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
