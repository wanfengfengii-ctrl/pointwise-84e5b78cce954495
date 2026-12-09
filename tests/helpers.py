"""Helpers shared by the loadwire verification tests."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import loadwire  # noqa: E402

CHUNK = loadwire.CHUNK_LIMIT


def make_channels(n: int, seed: int = 0) -> dict[str, bytes]:
    """Four distinct deterministic n-byte channels of i16-like data."""
    base = bytearray()
    step = max(1, n // 16)
    x = seed or 1
    while len(base) < n:
        # xorshift32 for reproducible pseudo-random bytes.
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        x &= 0xFFFFFFFF
        base += x.to_bytes(4, "big")
    base = base[:n]
    return {
        name: bytes((v + k * 37) & 0xFF for v in base)
        for k, name in enumerate(loadwire.CHANNEL_NAMES)
    }


class Wire:
    """Collects emitted slot frames, optionally losing/corrupting them."""

    def __init__(self, drop=(), corrupt=()) -> None:
        self.frames: dict[int, bytes] = {}
        self.drop = set(drop)
        self.corrupt = set(corrupt)
        self.emit_sizes: list[tuple[int, list[int]]] = []

    def emit(self, slot: int, chunks) -> None:
        sizes: list[int] = []
        parts: list[bytes] = []
        for piece in chunks:
            assert isinstance(piece, bytes)
            assert len(piece) <= CHUNK, "emit chunk exceeds 32 KiB"
            sizes.append(len(piece))
            parts.append(piece)
        self.emit_sizes.append((slot, sizes))
        if slot in self.drop:
            return
        frame = b"".join(parts)
        if slot in self.corrupt:
            frame = self._damage(frame)
        self.frames[slot] = frame

    @staticmethod
    def _damage(frame: bytes) -> bytes:
        # Flip a payload byte so the CRC check fails.
        idx = loadwire.HEADER_SIZE + len(frame) // 4
        ba = bytearray(frame)
        ba[idx] ^= 0xFF
        return bytes(ba)


class Deliveries:
    def __init__(self) -> None:
        self.got: dict[str, bytes] = {}
        self.chunk_sizes: dict[str, list[int]] = {}
        self.order: list[str] = []

    def reset(self) -> None:
        """Clear per-shift state before reusing the sink for a new shift."""
        self.got = {}
        self.chunk_sizes = {}
        self.order = []

    def deliver(self, name: str, chunks) -> None:
        assert name not in self.got, f"channel {name} delivered twice"
        sizes: list[int] = []
        parts: list[bytes] = []
        for piece in chunks:
            assert isinstance(piece, bytes)
            assert len(piece) <= CHUNK
            sizes.append(len(piece))
            parts.append(piece)
        self.got[name] = b"".join(parts)
        self.chunk_sizes[name] = sizes
        self.order.append(name)


def run_shift(
    n: int,
    channels: dict[str, bytes],
    drop=(),
    corrupt=(),
    frame_mangler=None,
) -> tuple[Wire, Deliveries, str | None]:
    """Encode one full shift, feed the receiver and return the outcome."""
    wire = Wire(drop=drop, corrupt=corrupt)
    out = Deliveries()
    enc = loadwire.Encoder()
    recv = loadwire.Receiver(n, out.deliver)

    enc.first(channels["a"], channels["b"], wire.emit)
    for slot in loadwire.FIRST_SLOTS:
        # A lost slot is still offered in order, but with no usable chunks.
        if slot in wire.frames:
            recv.slot(slot, iter([wire.frames[slot]]))
        else:
            recv.slot(slot, iter([]))
    recv.cut()

    enc.last(channels["c"], channels["d"], wire.emit)
    for slot in loadwire.LAST_SLOTS:
        if slot not in wire.frames:
            recv.slot(slot, iter([]))
            continue
        frame = wire.frames[slot]
        if frame_mangler is not None:
            frame = frame_mangler(slot, frame)
        if frame is not None:
            recv.slot(slot, iter([frame]))
        else:
            recv.slot(slot, iter([]))
    verdict = recv.finish()
    return wire, out, verdict
