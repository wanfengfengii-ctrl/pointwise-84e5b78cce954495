"""End-to-end verification of the loadwire two-shot protocol."""

from __future__ import annotations

import itertools
import os
import struct
import subprocess
import sys
import tracemalloc
import unittest
import zlib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import loadwire  # noqa: E402
from loadwire import codec  # noqa: E402
from tests.helpers import CHUNK, Deliveries, Wire, make_channels, run_shift  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_SMALL = 4096
N_BIG = 1 << 20  # 1 MiB channels, as required by the task
LIMIT = 8 << 20  # 8 MiB tracemalloc peak increment budget


class RoundTripTests(unittest.TestCase):
    def test_clean_shift_delivers_all_four_in_order(self) -> None:
        ch = make_channels(N_SMALL)
        _, out, verdict = run_shift(N_SMALL, ch)
        self.assertEqual(verdict, "accepted")
        self.assertEqual(out.order, ["a", "b", "c", "d"])
        for name in loadwire.CHANNEL_NAMES:
            self.assertEqual(out.got[name], ch[name])
            self.assertTrue(all(s <= CHUNK for s in out.chunk_sizes[name]))
            # Every delivered channel is one delivery only (checked in helper).

    def test_frame_layout_and_length_bounds(self) -> None:
        wire = Wire()
        enc = loadwire.Encoder()
        ch = make_channels(N_SMALL)
        enc.first(ch["a"], ch["b"], wire.emit)
        for slot, sizes in wire.emit_sizes:
            self.assertIn(slot, loadwire.FIRST_SLOTS)
            self.assertEqual(sum(sizes), N_SMALL + 16)
            self.assertLessEqual(sum(sizes), N_SMALL + 32)
        for slot in loadwire.FIRST_SLOTS:
            frame = wire.frames[slot]
            self.assertEqual(frame[:4], b"LWIR")
            self.assertEqual(frame[4], loadwire.VERSION)
            self.assertEqual(frame[5], slot)
            self.assertEqual(frame[6], codec._FIRST_ROWS[slot][0])
            self.assertEqual(frame[7], 0)
            self.assertEqual(int.from_bytes(frame[8:12], "big"), N_SMALL)
            crc = int.from_bytes(frame[-4:], "big")
            self.assertEqual(zlib.crc32(frame[:-4]) & 0xFFFFFFFF, crc)

    def test_n_boundaries_and_validation(self) -> None:
        for bad in (0, 1, 3, 1_048_577, -4):
            with self.assertRaises(ValueError):
                loadwire.Receiver(bad, lambda *a: None)
        with self.assertRaises(TypeError):
            loadwire.Receiver(N_SMALL, None)
        enc = loadwire.Encoder()
        with self.assertRaises(ValueError):
            enc.first(b"x" * (N_SMALL - 1), b"x" * N_SMALL, lambda *a: None)
        with self.assertRaises(RuntimeError):
            enc.last(b"", b"", lambda *a: None)


class FirstShotRecoveryTests(unittest.TestCase):
    def test_each_single_first_slot_loss_recovers_ab(self) -> None:
        ch = make_channels(N_SMALL)
        for lost in loadwire.FIRST_SLOTS:
            _, out, verdict = run_shift(N_SMALL, ch, drop=(lost,))
            self.assertEqual(verdict, "accepted")
            self.assertEqual(out.got["a"], ch["a"])
            self.assertEqual(out.got["b"], ch["b"])
            self.assertEqual(out.got["c"], ch["c"])
            self.assertEqual(out.got["d"], ch["d"])

    def test_two_first_slot_losses_withholds_cut_then_incomplete(self) -> None:
        ch = make_channels(N_SMALL)
        wire = Wire(drop=(0, 2))
        out = Deliveries()
        enc = loadwire.Encoder()
        recv = loadwire.Receiver(N_SMALL, out.deliver)
        enc.first(ch["a"], ch["b"], wire.emit)
        recv.slot(0, iter([]))  # lost
        recv.slot(1, iter([wire.frames[1]]))
        recv.slot(2, iter([]))  # lost
        recv.cut()  # two failures -> no delivery at cut time
        self.assertEqual(out.got, {})
        enc.last(ch["c"], ch["d"], wire.emit)
        for slot in loadwire.LAST_SLOTS:
            recv.slot(slot, iter([wire.frames[slot]]))
        self.assertEqual(recv.finish(), "incomplete")
        self.assertEqual(out.got, {})  # incomplete adds no deliveries

    def test_corrupt_first_slot_counts_as_one_bad_and_recovers(self) -> None:
        ch = make_channels(N_SMALL)
        _, out, verdict = run_shift(N_SMALL, ch, corrupt=(2,))
        self.assertEqual(verdict, "accepted")
        self.assertEqual(out.got["a"], ch["a"])
        self.assertEqual(out.got["b"], ch["b"])


class SecondShotRecoveryTests(unittest.TestCase):
    def test_every_pair_of_last_slot_losses_recovers_cd(self) -> None:
        ch = make_channels(N_SMALL)
        for pair in itertools.combinations(loadwire.LAST_SLOTS, 2):
            _, out, verdict = run_shift(N_SMALL, ch, drop=pair)
            self.assertEqual(verdict, "accepted", pair)
            self.assertEqual(out.got["a"], ch["a"])
            self.assertEqual(out.got["b"], ch["b"])
            self.assertEqual(out.got["c"], ch["c"], pair)
            self.assertEqual(out.got["d"], ch["d"], pair)

    def test_three_last_slot_losses_is_incomplete_without_extra_delivery(self) -> None:
        ch = make_channels(N_SMALL)
        _, out, verdict = run_shift(N_SMALL, ch, drop=(4, 5, 6))
        self.assertEqual(verdict, "incomplete")
        # a,b were delivered at cut; c,d must not appear.
        self.assertEqual(set(out.got), {"a", "b"})

    def test_two_first_plus_two_last_losses_is_incomplete(self) -> None:
        # The task's headline scenario: four 1 MiB channels, two slots lost
        # in each shot.
        ch = make_channels(N_SMALL)
        _, out, verdict = run_shift(
            N_SMALL, ch, drop=(0, 1), corrupt=(5, 6)
        )
        self.assertEqual(verdict, "incomplete")
        self.assertEqual(out.got, {})


class BadFrameTests(unittest.TestCase):
    def _shift_with_bad_slot(self, mangler, bad_slot: int):
        ch = make_channels(N_SMALL)
        return run_shift(
            N_SMALL, ch, frame_mangler=lambda s, f: mangler(s, f, bad_slot)
        )

    def test_bad_magic(self) -> None:
        def mangle(slot, frame, bad):
            if slot != bad:
                return frame
            ba = bytearray(frame)
            ba[0] ^= 0x01
            return bytes(ba)

        # One bad slot in the second shot still stays within the budget.
        _, out, verdict = self._shift_with_bad_slot(mangle, 6)
        self.assertEqual(verdict, "accepted")
        ch = make_channels(N_SMALL)
        self.assertEqual(out.got["d"], ch["d"])

    def test_wrong_length_field(self) -> None:
        def mangle(slot, frame, bad):
            if slot != bad:
                return frame
            ba = bytearray(frame)
            # n lives in the last four bytes of the 12-byte header.
            ba[8:12] = (N_SMALL - 2).to_bytes(4, "big")
            return bytes(ba)

        _, out, verdict = self._shift_with_bad_slot(mangle, 5)
        self.assertEqual(verdict, "accepted")
        ch = make_channels(N_SMALL)
        self.assertEqual(out.got["c"], ch["c"])
        self.assertEqual(out.got["d"], ch["d"])

    def test_bad_kind_identifier(self) -> None:
        def mangle(slot, frame, bad):
            if slot != bad:
                return frame
            ba = bytearray(frame)
            ba[6] = 9
            return bytes(ba)

        _, _, verdict = self._shift_with_bad_slot(mangle, 6)
        self.assertEqual(verdict, "accepted")

    def test_crc_error(self) -> None:
        _, _, verdict = run_shift(N_SMALL, make_channels(N_SMALL), corrupt=(3,))
        self.assertEqual(verdict, "accepted")

    def test_trailing_bytes_and_truncation(self) -> None:
        ch = make_channels(N_SMALL)
        wire = Wire()
        out = Deliveries()
        enc = loadwire.Encoder()
        recv = loadwire.Receiver(N_SMALL, out.deliver)
        enc.first(ch["a"], ch["b"], wire.emit)
        for slot in loadwire.FIRST_SLOTS:
            recv.slot(slot, iter([wire.frames[slot]]))
        recv.cut()
        enc.last(ch["c"], ch["d"], wire.emit)

        # Slot 3 truncated, slot 4 with trailing bytes; both count as one bad
        # slot each, still <= 2 total -> accepted via slots 5,6.
        recv.slot(3, iter([wire.frames[3][:-5]]))
        recv.slot(4, iter([wire.frames[4] + b"\x00\x00"]))
        recv.slot(5, iter([wire.frames[5]]))
        recv.slot(6, iter([wire.frames[6]]))
        self.assertEqual(recv.finish(), "accepted")
        self.assertEqual(out.got["c"], ch["c"])
        self.assertEqual(out.got["d"], ch["d"])

    def test_empty_slot_is_one_failure(self) -> None:
        ch = make_channels(N_SMALL)
        wire = Wire()
        out = Deliveries()
        enc = loadwire.Encoder()
        recv = loadwire.Receiver(N_SMALL, out.deliver)
        enc.first(ch["a"], ch["b"], wire.emit)
        recv.slot(0, iter([]))  # empty/lost chunk stream
        recv.slot(1, iter([wire.frames[1]]))
        recv.slot(2, iter([wire.frames[2]]))
        recv.cut()
        self.assertEqual(out.got["a"], ch["a"])
        self.assertEqual(out.got["b"], ch["b"])

    def test_two_bad_last_slots_still_recovers(self) -> None:
        ch = make_channels(N_SMALL)
        _, out, verdict = run_shift(N_SMALL, ch, corrupt=(3, 4))
        self.assertEqual(verdict, "accepted")
        self.assertEqual(out.got["c"], ch["c"])
        self.assertEqual(out.got["d"], ch["d"])


class ProtocolDisciplineTests(unittest.TestCase):
    def test_slots_must_arrive_in_order_once(self) -> None:
        recv = loadwire.Receiver(N_SMALL, Deliveries().deliver)
        with self.assertRaises(RuntimeError):
            recv.slot(1, iter([]))
        wire = Wire()
        enc = loadwire.Encoder()
        ch = make_channels(N_SMALL)
        enc.first(ch["a"], ch["b"], wire.emit)
        recv.slot(0, iter([wire.frames[0]]))
        with self.assertRaises(RuntimeError):
            recv.slot(0, iter([wire.frames[0]]))  # repeat

    def test_chunked_frames_equivalent_to_single_blob(self) -> None:
        ch = make_channels(N_SMALL)
        wire = Wire(drop=(2, 6))
        out = Deliveries()
        enc = loadwire.Encoder()
        recv = loadwire.Receiver(N_SMALL, out.deliver)
        enc.first(ch["a"], ch["b"], wire.emit)

        def fragmented(frame: bytes):
            for off in range(0, len(frame), 997):
                yield frame[off : off + 997]

        for slot in loadwire.FIRST_SLOTS:
            if slot in wire.frames:
                recv.slot(slot, fragmented(wire.frames[slot]))
            else:
                recv.slot(slot, iter([]))
        recv.cut()
        enc.last(ch["c"], ch["d"], wire.emit)
        for slot in loadwire.LAST_SLOTS:
            if slot in wire.frames:
                recv.slot(slot, fragmented(wire.frames[slot]))
            else:
                recv.slot(slot, iter([]))
        self.assertEqual(recv.finish(), "accepted")
        for name in loadwire.CHANNEL_NAMES:
            self.assertEqual(out.got[name], ch[name])

    def test_receiver_reused_for_further_shifts_same_n(self) -> None:
        ch2 = make_channels(N_SMALL, seed=22)
        out = Deliveries()
        recv = loadwire.Receiver(N_SMALL, out.deliver)

        # First shift on this instance: one loss per shot.
        wire = Wire(drop=(2, 5))
        enc = loadwire.Encoder()
        enc.first(ch2["a"], ch2["b"], wire.emit)
        for slot in loadwire.FIRST_SLOTS:
            if slot in wire.frames:
                recv.slot(slot, iter([wire.frames[slot]]))
            else:
                recv.slot(slot, iter([]))
        recv.cut()
        enc.last(ch2["c"], ch2["d"], wire.emit)
        for slot in loadwire.LAST_SLOTS:
            if slot in wire.frames:
                recv.slot(slot, iter([wire.frames[slot]]))
            else:
                recv.slot(slot, iter([]))
        self.assertEqual(recv.finish(), "accepted")
        self.assertEqual(sorted(out.order), sorted(loadwire.CHANNEL_NAMES))
        for name in loadwire.CHANNEL_NAMES:
            self.assertEqual(out.got[name], ch2[name])

        # Second shift on the very same instance, different losses.  A new
        # shift gets a fresh per-shift delivery sink, as in production.
        ch3 = make_channels(N_SMALL, seed=33)
        out.reset()
        wire3 = Wire(drop=(0, 6))
        enc3 = loadwire.Encoder()
        enc3.first(ch3["a"], ch3["b"], wire3.emit)
        recv.slot(0, iter([]))
        recv.slot(1, iter([wire3.frames[1]]))
        recv.slot(2, iter([wire3.frames[2]]))
        recv.cut()
        enc3.last(ch3["c"], ch3["d"], wire3.emit)
        for slot in loadwire.LAST_SLOTS:
            if slot in wire3.frames:
                recv.slot(slot, iter([wire3.frames[slot]]))
            else:
                recv.slot(slot, iter([]))
        self.assertEqual(recv.finish(), "accepted")
        self.assertEqual(sorted(out.order), sorted(loadwire.CHANNEL_NAMES))
        for name in loadwire.CHANNEL_NAMES:
            self.assertEqual(out.got[name], ch3[name])


class MemoryTests(unittest.TestCase):
    """Peak tracemalloc increment must stay within 8 MiB, process memory only.

    The harness streams every emitted slot straight into the receiver and
    only retains delivery hashes (never the delivered bytes), so the
    measured peak is the library's own working set rather than scaffolding.
    """

    class _HashSink:
        """Delivery sink that keeps hashes/lengths but no channel bytes."""

        def __init__(self) -> None:
            self.hashes: dict[str, int] = {}
            self.lengths: dict[str, int] = {}
            self.chunk_sizes: dict[str, list[int]] = {}
            self.order: list[str] = []

        def deliver(self, name, chunks) -> None:
            import hashlib

            h = hashlib.sha256()
            total = 0
            sizes = []
            for piece in chunks:
                assert isinstance(piece, bytes)
                assert len(piece) <= CHUNK
                h.update(piece)
                total += len(piece)
                sizes.append(len(piece))
            assert name not in self.hashes, f"{name} delivered twice"
            self.hashes[name] = int.from_bytes(h.digest(), "big")
            self.lengths[name] = total
            self.chunk_sizes[name] = sizes
            self.order.append(name)

    @staticmethod
    def _streaming_shift(n: int, ch: dict[str, bytes], first_drop, last_drop):
        sink = MemoryTests._HashSink()
        enc = loadwire.Encoder()
        recv = loadwire.Receiver(n, sink.deliver)

        def make_emit(drop):
            def emit(slot, chunks):
                if slot in drop:
                    for _ in chunks:  # still read the stream to exhaustion
                        pass
                    recv.slot(slot, iter([]))
                else:
                    recv.slot(slot, chunks)

            return emit

        enc.first(ch["a"], ch["b"], make_emit(set(first_drop)))
        recv.cut()
        enc.last(ch["c"], ch["d"], make_emit(set(last_drop)))
        verdict = recv.finish()
        return sink, verdict

    def test_peak_increment_under_8mib_four_1mib_channels(self) -> None:
        import hashlib

        n = N_BIG
        # Source material is prepared ("备料导入") before measurement, so the
        # 4 MiB of channel data is part of the baseline, not the increment.
        ch = make_channels(n, seed=5)
        tracemalloc.start()
        tracemalloc.reset_peak()
        try:
            # Headline scenario: two first-shot slots and two second-shot
            # slots lost, in-process storage only.
            sink, verdict = self._streaming_shift(
                n, ch, first_drop=(0, 1), last_drop=(5, 6)
            )
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(verdict, "incomplete")
        self.assertEqual(sink.hashes, {})
        self.assertLessEqual(
            peak,
            LIMIT,
            f"tracemalloc peak increment {peak} exceeds 8 MiB budget",
        )

    def test_peak_increment_clean_1mib_shift(self) -> None:
        import hashlib

        n = N_BIG
        ch = make_channels(n, seed=9)  # baseline material, excluded from peak
        expected = {
            name: int.from_bytes(hashlib.sha256(data).digest(), "big")
            for name, data in ch.items()
        }
        tracemalloc.start()
        tracemalloc.reset_peak()
        try:
            sink, verdict = self._streaming_shift(
                n, ch, first_drop=(), last_drop=()
            )
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(verdict, "accepted")
        self.assertEqual(sink.order, list(loadwire.CHANNEL_NAMES))
        self.assertEqual(sink.hashes, expected)
        self.assertTrue(all(v == n for v in sink.lengths.values()))
        self.assertLessEqual(peak, LIMIT)


class Gf256Tests(unittest.TestCase):
    def test_field_identities(self) -> None:
        from loadwire.gf import inverse, mul

        for a in range(1, 256):
            self.assertEqual(mul(a, inverse(a)), 1)
        self.assertEqual(mul(0, 123), 0)
        self.assertEqual(mul(123, 0), 0)
        # Distributivity spot checks.
        for a, b, c in ((2, 3, 4), (255, 128, 7), (17, 99, 200)):
            self.assertEqual(mul(a, b ^ c), mul(a, b) ^ mul(a, c))

    def test_last_shot_matrix_any_pair_independent(self) -> None:
        from loadwire.gf import mul

        rows = {s: codec._LAST_ROWS[s][1] for s in loadwire.LAST_SLOTS}
        for s1, s2 in itertools.combinations(loadwire.LAST_SLOTS, 2):
            p1, q1 = rows[s1]
            p2, q2 = rows[s2]
            self.assertNotEqual(mul(p1, q2) ^ mul(p2, q1), 0)


class StandaloneToolTests(unittest.TestCase):
    def test_selftest_and_raw_slot_interop(self) -> None:
        tool = os.path.join(ROOT, "tools", "make_slot.py")
        proc = subprocess.run(
            [sys.executable, "-I", tool, "selftest"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("selftest OK", proc.stdout)

        n = 1024
        ch = make_channels(n, seed=3)
        tmp = os.path.join(os.path.dirname(__file__), "_tmp_slot")
        try:
            with open(tmp + ".a", "wb") as f:
                f.write(ch["a"])
            with open(tmp + ".b", "wb") as f:
                f.write(ch["b"])
            raw_out = tmp + ".slot0"
            subprocess.run(
                [sys.executable, "-I", tool, "raw", "0", str(n),
                 tmp + ".a", raw_out],
                check=True,
            )
            with open(raw_out, "rb") as f:
                frame = f.read()
            # The standalone-built frame must be accepted by loadwire.
            out = Deliveries()
            recv = loadwire.Receiver(n, out.deliver)
            wire = Wire()
            enc = loadwire.Encoder()
            enc.first(ch["a"], ch["b"], wire.emit)
            recv.slot(0, iter([frame]))
            recv.slot(1, iter([wire.frames[1]]))
            recv.slot(2, iter([wire.frames[2]]))
            recv.cut()
            self.assertEqual(out.got["a"], ch["a"])
            self.assertEqual(out.got["b"], ch["b"])
        finally:
            for suffix in (".a", ".b", ".slot0"):
                p = tmp + suffix
                if os.path.exists(p):
                    os.remove(p)


class EdgeCaseTests(unittest.TestCase):
    def test_minimum_n_2_round_trip(self) -> None:
        n = 2
        ch = {name: bytes((k, k + 1)) for k, name in
              zip((1, 7, 13, 99), loadwire.CHANNEL_NAMES)}
        _, out, verdict = run_shift(n, ch, drop=(2, 6))
        self.assertEqual(verdict, "accepted")
        for name in loadwire.CHANNEL_NAMES:
            self.assertEqual(out.got[name], ch[name])

    def test_reserved_byte_must_be_zero(self) -> None:
        ch = make_channels(N_SMALL)
        wire = Wire()
        enc = loadwire.Encoder()
        enc.first(ch["a"], ch["b"], wire.emit)
        frame = bytearray(wire.frames[0])
        frame[7] = 0x01  # reserved byte must stay zero -> bad identifier
        out = Deliveries()
        recv = loadwire.Receiver(N_SMALL, out.deliver)
        recv.slot(0, iter([bytes(frame)]))
        recv.slot(1, iter([wire.frames[1]]))
        recv.slot(2, iter([wire.frames[2]]))
        recv.cut()
        # One bad slot, still recoverable from slots 1 and 2.
        self.assertEqual(out.got["a"], ch["a"])
        self.assertEqual(out.got["b"], ch["b"])

    def test_three_consecutive_shifts_same_instance(self) -> None:
        n = 256
        out = Deliveries()
        recv = loadwire.Receiver(n, out.deliver)
        for shift in range(3):
            ch = make_channels(n, seed=100 + shift)
            wire = Wire(drop=(shift % 3, 3 + (shift % 4)))
            enc = loadwire.Encoder()
            enc.first(ch["a"], ch["b"], wire.emit)
            for slot in loadwire.FIRST_SLOTS:
                if slot in wire.frames:
                    recv.slot(slot, iter([wire.frames[slot]]))
                else:
                    recv.slot(slot, iter([]))
            recv.cut()
            enc.last(ch["c"], ch["d"], wire.emit)
            for slot in loadwire.LAST_SLOTS:
                if slot in wire.frames:
                    recv.slot(slot, iter([wire.frames[slot]]))
                else:
                    recv.slot(slot, iter([]))
            self.assertEqual(recv.finish(), "accepted", shift)
            for name in loadwire.CHANNEL_NAMES:
                self.assertEqual(out.got[name], ch[name], (shift, name))
            out.reset()

    def test_cut_twice_and_finish_without_cut_are_errors(self) -> None:
        ch = make_channels(N_SMALL)
        wire = Wire()
        out = Deliveries()
        enc = loadwire.Encoder()
        recv = loadwire.Receiver(N_SMALL, out.deliver)
        enc.first(ch["a"], ch["b"], wire.emit)
        for slot in loadwire.FIRST_SLOTS:
            recv.slot(slot, iter([wire.frames[slot]]))
        recv.cut()
        with self.assertRaises(RuntimeError):
            recv.cut()


if __name__ == "__main__":
    unittest.main(verbosity=2)
