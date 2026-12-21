"""Exercise the persistent direct worker protocol without opening a device."""

import io
import json
import unittest
from unittest.mock import patch

from . import resident, session, test_direct


class ResidentTests(unittest.TestCase):
    def setUp(self):
        fixture = test_direct.DirectTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.args, self.fixture = fixture.args, fixture.result
        self.args.ids = None
        self.args.resident = True
        self.open = self.enterContext(patch.object(resident.subprocess, "Popen"))
        self.proc = self.open.return_value.__enter__.return_value
        self.proc.poll.return_value = None
        self.proc.wait.return_value = 0

    def reply(self, index, **changes):
        row = dict(self.fixture, request_index=index, reset_ms=0.15,
                   load_ms=75 if index == 1 else 0)
        return json.dumps({**row, **changes}).encode() + b"\n"

    def test_one_header_and_multiple_independent_requests(self):
        self.proc.stdout = io.BytesIO(self.reply(1) + self.reply(2))
        with session(self.args.model, binary=self.args.binary, steps=2) as send:
            self.assertFalse(send({"ids": [1, 2]})["reused"])
            self.assertTrue(send({"ids": [3], "steps": 2})["reused"])
        self.open.assert_called_once()
        first, second = self.proc.stdin.write.call_args_list
        self.assertTrue(first.args[0].startswith(b"FVR1\n"))
        self.assertEqual(second.args[0], b"1 2 3\n")
        self.proc.stdin.close.assert_called_once()
        self.proc.kill.assert_not_called()

    def test_reject_bad_frames_before_writing(self):
        with resident.session(self.args) as send:
            for row in ([], {}, {"ids": [2], "prompt": "x"}, {"ids": []},
                        {"ids": [2], "steps": True}, {"ids": [2], "steps": 257},
                        {"ids": [2], "model": "changed"}, {"prompt": " "}):
                with self.subTest(row=row), self.assertRaises(ValueError):
                    send(row)
        self.proc.stdin.write.assert_not_called()
        self.proc.kill.assert_called_once()

    def test_abort_stale_reloaded_or_broken_worker(self):
        for line in (self.reply(1), self.reply(2, allocated_bytes=129),
                     self.reply(2, load_ms=1), self.reply(2, reset_ms=-1),
                     b"malformed\n", b"unterminated"):
            self.proc.reset_mock()
            self.proc.stdout = io.BytesIO(self.reply(1) + line)
            with self.assertRaises(RuntimeError), resident.session(self.args) as send:
                send({"ids": [2]})
                send({"ids": [3]})
            self.proc.kill.assert_called_once()

    def test_cli_limits_and_exclusive_inputs(self):
        for raw in (b"...\n", b"x" * (128 * 1024 + 1), b"\xff\n"):
            with patch.object(resident.sys, "stdin") as source, self.assertRaises(ValueError):
                source.buffer = io.BytesIO(raw)
                resident.serve(self.args)
        self.args.ids = [3]
        with self.assertRaises(ValueError):
            resident.serve(self.args)
        self.proc.stdin.write.assert_not_called()

    def test_empty_eof_and_one_json_reply_per_request(self):
        with patch.object(resident.sys, "stdin") as source, patch.object(resident.sys, "stdout") as sink:
            source.buffer = io.BytesIO()
            resident.serve(self.args)
            self.proc.stdin.write.assert_not_called()
            self.proc.kill.assert_called_once()
            sink.write.assert_not_called()
        self.proc.reset_mock()
        self.proc.stdout = io.BytesIO(self.reply(1) + self.reply(2))
        with patch.object(resident.sys, "stdin") as source, patch.object(resident.sys, "stdout") as sink:
            source.buffer = io.BytesIO(b'{"ids":[1,2]}\n{"ids":[7]}\n')
            self.assertIsNone(resident.serve(self.args))
            lines = "".join(c.args[0] for c in sink.write.call_args_list).splitlines()
            self.assertEqual([json.loads(line)["input_tokens"] for line in lines], [2, 1])
            self.assertEqual(sink.flush.call_count, 2)
            self.proc.kill.assert_not_called()

    def test_catching_a_failed_request_cannot_resume_the_session(self):
        self.proc.stdout = io.BytesIO(b"broken\n" + self.reply(1))
        with self.assertRaisesRegex(RuntimeError, "worker failed"), resident.session(self.args) as send:
            with self.assertRaisesRegex(RuntimeError, "invalid resident reply"):
                send({"ids": [2]})
            with self.assertRaisesRegex(RuntimeError, "worker closed"):
                send({"ids": [3]})
        self.proc.stdin.write.assert_called_once()
        self.proc.kill.assert_called_once()
