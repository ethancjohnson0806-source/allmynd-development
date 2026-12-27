import contextlib
import io
import os
import re
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import run as runner


STAMP_RE = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?: [+-]\d{4})?")


class SessionTimestampTests(unittest.TestCase):
    def test_stamp_and_elapsed_format(self):
        self.assertRegex(runner._session_stamp(), STAMP_RE)
        self.assertEqual(runner._format_elapsed(0), "0m 00s")
        self.assertEqual(runner._format_elapsed(83), "1m 23s")
        self.assertEqual(runner._format_elapsed(3723), "1h 02m 03s")
        self.assertEqual(runner._format_elapsed(-5), "0m 00s")

    def test_main_prints_visible_start_and_end_on_quit(self):
        out = io.StringIO()
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                with patch("builtins.input", return_value="/quit"), \
                     contextlib.redirect_stdout(out):
                    runner.main()
            finally:
                os.chdir(cwd)
        text = out.getvalue()
        start = [ln for ln in text.splitlines() if "Session start:" in ln]
        end = [ln for ln in text.splitlines() if "Session end:" in ln]
        self.assertEqual(len(start), 1)
        self.assertEqual(len(end), 1)
        self.assertRegex(start[0], STAMP_RE)
        self.assertRegex(end[0], STAMP_RE)
        self.assertIn("elapsed", end[0])

    def test_main_prints_end_on_eof(self):
        out = io.StringIO()
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                with patch("builtins.input", side_effect=EOFError), \
                     contextlib.redirect_stdout(out):
                    runner.main()
            finally:
                os.chdir(cwd)
        text = out.getvalue()
        self.assertEqual(len([ln for ln in text.splitlines() if "Session start:" in ln]), 1)
        self.assertEqual(len([ln for ln in text.splitlines() if "Session end:" in ln]), 1)


if __name__ == "__main__":
    unittest.main()
