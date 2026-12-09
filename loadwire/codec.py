"""loadwire: two-shot four-channel wire protocol with erasure protection.

Slot frame (all framing integers are big-endian; the carried channel data
itself stays untouched as little-endian i16 bytes):

    +-----------+----------+----------+----------+----------+-----------+
    | magic u32 | ver  u8  | slot u8  | kind u8  |  rsv u8  | n u32     |
    | payload (exactly n bytes)                                  | crc u32|
    +-----------+----------+----------+----------+----------+-----------+

    magic   0x4C574952 ("LWIR")
    ver     1
    slot    0..6, global slot index
    kind    0 = raw channel, 1 = XOR parity (a^b), 2 = GF(256) parity
    n       channel length in bytes, also the payload length (same for all
            four channels); even, 2..1048576
    crc     zlib.crc32 over every preceding frame byte

Total frame length is n + 16, which is <= n + 32.

First shot (encoder ``first``): slots 0,1 hold channels a,b and slot 2 holds
a XOR b, so any single lost/failed slot is reconstructable.  After the first
shot is checked the encoder receives c,d.

Second shot (encoder ``last``): slots 3,4 hold c,d, slot 5 holds c XOR d and
slot 6 holds c XOR gf256-mul(2, d); the 2x4 coefficient matrix has every
column pair independent over GF(256), so any two of the four slots recover
both channels (up to two lost/failed slots).
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Iterable

from .gf import combine_blocks, inverse, mul, scale_block

MAGIC = 0x4C574952
VERSION = 1
HEADER_SIZE = 12
CRC_SIZE = 4
CHUNK_LIMIT = 32 * 1024
MIN_N = 2
MAX_N = 1_048_576
MAX_FRAME_OVERHEAD = 32

KIND_RAW = 0
KIND_XOR = 1
KIND_GF2 = 2

# Slot index -> (kind, coefficient row on the two channels of that shot).
# Each row is (coef on first channel, coef on second channel).
_FIRST_ROWS = {
    0: (KIND_RAW, (1, 0)),
    1: (KIND_RAW, (0, 1)),
    2: (KIND_XOR, (1, 1)),
}
_LAST_ROWS = {
    3: (KIND_RAW, (1, 0)),
    4: (KIND_RAW, (0, 1)),
    5: (KIND_XOR, (1, 1)),
    6: (KIND_GF2, (1, 2)),
}
FIRST_SLOTS = (0, 1, 2)
LAST_SLOTS = (3, 4, 5, 6)
CHANNEL_NAMES = ("a", "b", "c", "d")

Emit = Callable[[int, Iterable[bytes]], None]
Deliver = Callable[[str, Iterable[bytes]], None]


def _check_n(n: int) -> int:
    if not isinstance(n, int) or isinstance(n, bool):
        raise TypeError("n must be an int")
    if n < MIN_N or n > MAX_N or n % 2:
        raise ValueError("n must be an even number of bytes in [2, 1048576]")
    return n


def _as_bytes(data: bytes, name: str, n: int) -> bytes:
    if not isinstance(data, bytes):
        raise TypeError(f"{name} must be bytes")
    if len(data) != n:
        raise ValueError(f"{name} must be exactly {n} bytes")
    return data


def _header(slot: int, kind: int, n: int) -> bytes:
    return (
        MAGIC.to_bytes(4, "big")
        + bytes((VERSION, slot, kind, 0))
        + n.to_bytes(4, "big")
    )


class Encoder:
    """Streaming encoder for one four-channel shift at a fixed length n."""

    def __init__(self) -> None:
        self._phase = 0  # 0 = awaiting first(), 1 = awaiting last(), 2 = done
        self._n = 0

    # -- first shot -------------------------------------------------------
    def first(self, a: bytes, b: bytes, emit: Emit) -> None:
        """Emit slots 0..2 for channels a and b."""
        if self._phase != 0:
            raise RuntimeError("first() must be the first call of a shift")
        if not callable(emit):
            raise TypeError("emit must be callable")
        n = _check_n(len(a))
        _as_bytes(b, "b", n)
        self._n = n

        self._emit_raw(0, a, emit)
        self._emit_raw(1, b, emit)
        self._emit_parity(2, KIND_XOR, a, b, (1, 1), emit)
        self._phase = 1

    # -- second shot ------------------------------------------------------
    def last(self, c: bytes, d: bytes, emit: Emit) -> None:
        """Emit slots 3..6 for channels c and d (after the first-shot check)."""
        if self._phase != 1:
            raise RuntimeError("last() is only valid after first()")
        if not callable(emit):
            raise TypeError("emit must be callable")
        n = self._n
        _as_bytes(c, "c", n)
        _as_bytes(d, "d", n)

        self._emit_raw(3, c, emit)
        self._emit_raw(4, d, emit)
        self._emit_parity(5, KIND_XOR, c, d, (1, 1), emit)
        self._emit_parity(6, KIND_GF2, c, d, (1, 2), emit)
        self._phase = 2  # shift finished; a new shift may begin with first()

    # -- helpers ----------------------------------------------------------
    def _emit_raw(self, slot: int, data: bytes, emit: Emit) -> None:
        rows = _FIRST_ROWS if slot < 3 else _LAST_ROWS
        kind = rows[slot][0]
        header = _header(slot, kind, self._n)
        crc = zlib.crc32(header)
        crc = zlib.crc32(data, crc) & 0xFFFFFFFF

        def chunks() -> Iterable[bytes]:
            yield header
            for off in range(0, len(data), CHUNK_LIMIT):
                yield data[off : off + CHUNK_LIMIT]
            yield crc.to_bytes(4, "big")

        emit(slot, chunks())

    def _emit_parity(
        self,
        slot: int,
        kind: int,
        left: bytes,
        right: bytes,
        row: tuple[int, int],
        emit: Emit,
    ) -> None:
        n = self._n
        header = _header(slot, kind, n)
        coef_l, coef_r = row

        def chunks() -> Iterable[bytes]:
            yield header
            running = zlib.crc32(header)
            for off in range(0, n, CHUNK_LIMIT):
                lb = left[off : off + CHUNK_LIMIT]
                rb = right[off : off + CHUNK_LIMIT]
                blk = combine_blocks(coef_l, lb, coef_r, rb)
                running = zlib.crc32(blk, running)
                yield blk
            yield (running & 0xFFFFFFFF).to_bytes(4, "big")

        emit(slot, chunks())


class Receiver:
    """Ordered, once-per-slot receiver for one fixed channel length n.

    After ``finish`` (or a failed ``cut`` followed by the second shot) the
    instance resets and can serve another shift of the same n.
    """

    def __init__(self, n: int, deliver: Deliver) -> None:
        _check_n(n)
        if not callable(deliver):
            raise TypeError("deliver must be callable")
        self._n = n
        self._deliver = deliver
        self._phase = 0  # 0 first shot, 1 second shot
        self._next_slot = 0
        self._bad_first = 0
        self._bad_last = 0
        # One reusable frame buffer: its lifetime never overlaps a stored
        # payload because validated payloads are moved out before the next
        # slot call.
        self._frame_buf = bytearray(HEADER_SIZE + n + CRC_SIZE)
        # Validated first-shot payloads, kept byte-for-byte until finish in
        # case cut() could not deliver (a first shot with >=2 failures).
        self._first: dict[int, bytearray] = {}
        self._last: dict[int, bytearray] = {}
        self._delivered: set[str] = set()
        self._cut_done = False

    # -- slot ingestion ---------------------------------------------------
    def slot(self, i: int, chunks: Iterable[bytes]) -> None:
        """Ingest one slot in index order; each index is accepted at most once."""
        if not isinstance(i, int) or isinstance(i, bool):
            raise TypeError("slot index must be an int")
        if i != self._next_slot:
            raise RuntimeError(
                f"slots must arrive in order exactly once: "
                f"got {i}, expected {self._next_slot}"
            )
        self._next_slot += 1

        n = self._n
        frame_len = HEADER_SIZE + n + CRC_SIZE
        buf = self._frame_buf
        view = memoryview(buf)
        total = 0
        overflow = False
        for piece in chunks:  # must read the iterator to exhaustion, synchronously
            if not isinstance(piece, bytes):
                raise TypeError("each chunk must be bytes")
            end = total + len(piece)
            if end <= frame_len:
                view[total:end] = piece
            else:
                overflow = True
                room = max(0, frame_len - total)
                if room:
                    view[total : total + room] = piece[:room]
            total = end

        bad = overflow or total != frame_len or not self._valid_frame(i, buf)
        if bad:
            self._count_bad(i)
            return

        # Move the payload out of the reusable buffer without an extra
        # full-size copy: swap in a fresh frame buffer and detach the
        # payload region from the old one.
        old = self._frame_buf
        self._frame_buf = bytearray(frame_len)
        payload = old[HEADER_SIZE : HEADER_SIZE + n]
        if i < 3:
            self._first[i] = payload
        else:
            self._last[i] = payload

    def _valid_frame(self, slot: int, buf: bytearray) -> bool:
        n = self._n
        if len(buf) != HEADER_SIZE + n + CRC_SIZE:
            return False
        magic = int.from_bytes(buf[0:4], "big")
        if magic != MAGIC:
            return False
        ver, idx, kind, rsv = buf[4], buf[5], buf[6], buf[7]
        if ver != VERSION or idx != slot or rsv != 0:
            return False
        rows = _FIRST_ROWS if slot < 3 else _LAST_ROWS
        expect = rows.get(slot)
        if expect is None or kind != expect[0]:
            return False
        if int.from_bytes(buf[8:HEADER_SIZE], "big") != n:
            return False
        expect_crc = int.from_bytes(
            buf[HEADER_SIZE + n : HEADER_SIZE + n + CRC_SIZE], "big"
        )
        return (zlib.crc32(buf[: HEADER_SIZE + n]) & 0xFFFFFFFF) == expect_crc

    def _count_bad(self, slot: int) -> None:
        if slot < 3:
            self._bad_first += 1
        else:
            self._bad_last += 1

    # -- first-shot cut ---------------------------------------------------
    def cut(self) -> None:
        """Close the first shot: deliver a,b in order if <=1 slot failed."""
        if self._cut_done:
            raise RuntimeError("cut() may only be called once per shift")
        if self._phase != 0 or self._next_slot != 3:
            raise RuntimeError("cut() is only valid after slots 0..2")
        self._cut_done = True

        # Failures (empty/corrupt/offered-bad) are already counted in
        # slot(); a missing payload simply means that slot call failed.
        missing = sum(1 for s in FIRST_SLOTS if s not in self._first)
        self._bad_first = max(self._bad_first, missing)
        if self._bad_first <= 1:
            recovered = self._recover(_FIRST_ROWS, self._first)
            if recovered is not None:
                self._deliver_pair(("a", "b"), recovered)
            # a,b are delivered and the first shot is closed; its payloads
            # must not linger into the second shot.
            self._first = {}
        # On a withheld cut (>=2 failures) the surviving payloads stay in
        # self._first for a possible finish() catch-up.
        self._phase = 1
        self._next_slot = 3

    # -- second-shot finish -----------------------------------------------
    def finish(self) -> str:
        """Close the second shot; return ``accepted`` or ``incomplete``."""
        if self._phase != 1 or not self._cut_done:
            raise RuntimeError("finish() is only valid after cut() and slots 3..6")
        if self._next_slot != 7:
            raise RuntimeError("finish() requires all of slots 3..6 to be offered")

        # Failures (empty/corrupt/offered-bad) are already counted in
        # slot(); a missing payload simply means that slot call failed.
        missing = sum(1 for s in LAST_SLOTS if s not in self._last)
        self._bad_last = max(self._bad_last, missing)
        total_bad = self._bad_first + self._bad_last

        # A shot with fewer than two surviving slots cannot be reconstructed
        # at all; treat it as an unrecoverable failure.  The first shot only
        # needs checking when cut() withheld its delivery (a successful cut
        # already released its payloads after handing a,b over).
        first_pending = (
            "a" not in self._delivered or "b" not in self._delivered
        )
        first_recoverable = (not first_pending) or len(self._first) >= 2
        last_recoverable = len(self._last) >= 2
        accepted = (
            total_bad <= 2 and first_recoverable and last_recoverable
        )
        if accepted:
            # First-shot catch-up: only relevant when cut() withheld delivery.
            if "a" not in self._delivered or "b" not in self._delivered:
                got = self._recover(_FIRST_ROWS, self._first)
                if got is not None:
                    pending = tuple(
                        name
                        for name in ("a", "b")
                        if name not in self._delivered
                    )
                    self._deliver_pair(pending, got)
            got = self._recover(_LAST_ROWS, self._last)
            if got is not None:
                pending = tuple(
                    name
                    for name in ("c", "d")
                    if name not in self._delivered
                )
                self._deliver_pair(pending, got)

        self._reset()
        return "accepted" if accepted else "incomplete"

    # -- erasure recovery -------------------------------------------------
    def _recover(
        self,
        rows: dict[int, tuple[int, tuple[int, int]]],
        payloads: dict[int, bytearray],
    ) -> tuple[bytearray, bytearray] | None:
        """Solve the GF(256) 2x2 system from any two surviving slots.

        Rows are coefficient vectors (p, q) over GF(256) on the two unknown
        channels: payload == p*first XOR q*second.  Any two rows of the fixed
        matrices have a non-zero determinant, so two good slots always solve.
        Only a fixed set of 32 KiB scratch blocks is ever allocated beyond
        the two output buffers, keeping the live working set small.
        """
        good = sorted(payloads)
        if len(good) < 2:
            return None
        s1, s2 = good[0], good[1]
        p1, q1 = rows[s1][1]
        p2, q2 = rows[s2][1]
        det = mul(p1, q2) ^ mul(p2, q1)
        if det == 0:  # cannot happen with the fixed matrices, stay explicit
            return None
        inv_det = inverse(det)
        # 2x2 inverse over GF(256), subtraction == XOR:
        #   first  = inv_det * (q2*y1 XOR q1*y2)
        #   second = inv_det * (p2*y1 XOR p1*y2)
        y1, y2 = payloads[s1], payloads[s2]
        n = self._n
        x_out = bytearray(n)
        y_out = bytearray(n)
        # Reused scratch space (worst case block size is CHUNK_LIMIT).
        t1 = bytearray(CHUNK_LIMIT)
        t2 = bytearray(CHUNK_LIMIT)
        xor_buf = bytearray(CHUNK_LIMIT)
        xor_view = memoryview(xor_buf)

        for off in range(0, n, CHUNK_LIMIT):
            b1 = y1[off : off + CHUNK_LIMIT]
            b2 = y2[off : off + CHUNK_LIMIT]
            length = len(b1)
            sl1 = memoryview(t1)[:length]
            sl2 = memoryview(t2)[:length]
            sxor = xor_view[:length]
            x_dst = memoryview(x_out)[off : off + length]
            y_dst = memoryview(y_out)[off : off + length]

            # first  = inv_det * (q2*y1 XOR q1*y2)
            scale_block(q2, b1, sl1)
            scale_block(q1, b2, sl2)
            self._xor_into(sl1, sl2, sxor)
            scale_block(inv_det, sxor, x_dst)

            # second = inv_det * (p2*y1 XOR p1*y2)
            scale_block(p2, b1, sl1)
            scale_block(p1, b2, sl2)
            self._xor_into(sl1, sl2, sxor)
            scale_block(inv_det, sxor, y_dst)
        return x_out, y_out

    @staticmethod
    def _xor_into(left, right, out) -> None:
        """out = left XOR right for equal-length writable buffer blocks."""
        n = len(left)
        value = int.from_bytes(left, "big") ^ int.from_bytes(right, "big")
        out[:] = value.to_bytes(n, "big")

    # -- delivery ---------------------------------------------------------
    def _deliver_pair(
        self, names: tuple[str, ...], pair: tuple[bytes, bytes]
    ) -> None:
        # pair order always matches the two channels of the current shot.
        shot_names = ("a", "b") if names and names[0] in ("a", "b") else (
            "c",
            "d",
        )
        for name in names:
            if name in self._delivered:
                continue
            data = pair[shot_names.index(name)]
            self._delivered.add(name)

            def chunks(data=data) -> Iterable[bytes]:
                for off in range(0, len(data), CHUNK_LIMIT):
                    yield bytes(data[off : off + CHUNK_LIMIT])

            self._deliver(name, chunks())

    # -- shift reuse ------------------------------------------------------
    def _reset(self) -> None:
        self._phase = 0
        self._next_slot = 0
        self._bad_first = 0
        self._bad_last = 0
        self._first = {}
        self._last = {}
        self._delivered = set()
        self._cut_done = False
        # Fresh frame buffer for the next shift so no capacity carries over.
        self._frame_buf = bytearray(HEADER_SIZE + self._n + CRC_SIZE)
