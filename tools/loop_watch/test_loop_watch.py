import unittest
from unittest.mock import patch

import loop_watch as lw


class Passive(unittest.TestCase):
    def test_invalid_input_does_not_advance(self):
        w = lw.LoopWatch()
        for token in (-1, 1.5, True, "1"):
            with self.assertRaises(ValueError):
                w.push(token)
        self.assertEqual(w.summary()["observed"], 0)

    def test_stable_cycle(self):
        w = lw.LoopWatch()
        events = [i for i in range(1, 600) if w.push(i % 111)]
        self.assertEqual(events, [333, 461])
        self.assertEqual(w.summary()["period"], 111)
        self.assertEqual(w.summary()["distance"], 333)

    def test_exact_delayed_block(self):
        for change in (False, True):
            w = lw.LoopWatch()
            xs = list(range(256)) + list(range(128))
            if change:
                xs[-1] += 100
            for token in xs:
                w.push(token)
            self.assertIsNone(w.summary()["cycle"])
            self.assertEqual(w.summary()["replay"], None if change else 384)

    def test_hash_collisions(self):
        with patch.object(lw, "hash", return_value=1, create=True):
            w = lw.LoopWatch()
            for i in list(range(300)) + list(range(30, 158)):
                w.push(i)
            self.assertEqual(w.summary()["replay"], 428)
            self.assertEqual(w.summary()["distance"], 270)

    def test_no_visible_or_heartbeat(self):
        monitor = lw.ReasoningStream(42, {43})
        tokens = [None, 2, None, 2, 42] + [1] * 600
        self.assertEqual(list(monitor.observe(iter(tokens))), tokens)
        self.assertEqual(monitor.watch.summary()["observed"], 2)
        self.assertIsNone(monitor.watch.summary()["cycle"])

    def test_stop_and_request_reset(self):
        for _ in range(2):
            monitor = lw.ReasoningStream(42, {43})
            list(monitor.observe(iter([5] * 90 + [43] + [5] * 400)))
            self.assertEqual(monitor.watch.summary()["observed"], 90)
            self.assertIsNone(monitor.watch.summary()["cycle"])

    def test_close_drains(self):
        closed = []

        def stream():
            try:
                yield 5
                yield 6
            finally:
                closed.append(True)

        gen = lw.ReasoningStream(20).observe(stream())
        self.assertEqual(next(gen), 5)
        gen.close()
        self.assertEqual(closed, [True])

    def test_limit_is_explicit(self):
        with patch.object(lw, "MAX_TOKENS", 5):
            w = lw.LoopWatch()
            for i in range(6):
                w.push(i)
            self.assertEqual(w.summary()["observed"], 5)
            self.assertTrue(w.summary()["incomplete"])


if __name__ == "__main__":
    unittest.main()
