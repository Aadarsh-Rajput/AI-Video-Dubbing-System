import sys
import tempfile
import types
import unittest
from pathlib import Path

from dubbing.models import Segment
from dubbing.tts import synthesise_segments


class FakeCommunicate:
    calls = 0

    def __init__(self, text, voice):
        self.text = text
        self.voice = voice

    async def save(self, path):
        type(self).calls += 1
        Path(path).write_bytes(b"fake mp3")


class TtsTests(unittest.TestCase):
    def test_duplicate_lines_are_voiced_once(self):
        fake_edge_tts = types.SimpleNamespace(Communicate=FakeCommunicate)
        original = sys.modules.get("edge_tts")
        sys.modules["edge_tts"] = fake_edge_tts
        FakeCommunicate.calls = 0
        try:
            with tempfile.TemporaryDirectory() as tmp:
                segments = [
                    Segment(0.0, 1.0, "Why does the sun rise every evening?"),
                    Segment(2.0, 3.0, "Why does the sun rise every evening?"),
                    Segment(4.0, 5.0, "A different line."),
                ]
                paths = synthesise_segments(
                    segments, "en-US-AriaNeural", Path(tmp), concurrency=4
                )
                self.assertEqual(paths[0], paths[1])
                self.assertNotEqual(paths[0], paths[2])
                self.assertEqual(FakeCommunicate.calls, 2)
                self.assertTrue(all(path.stat().st_size > 0 for path in paths))
        finally:
            if original is None:
                sys.modules.pop("edge_tts", None)
            else:
                sys.modules["edge_tts"] = original


if __name__ == "__main__":
    unittest.main()
