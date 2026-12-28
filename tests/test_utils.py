"""Unit tests for the pure logic (no ffmpeg, network, or models needed).

Run from the project root:
    python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dubbing.models import Segment
from dubbing.utils import (
    atempo_filter,
    cache_key,
    clean_text,
    compute_speed,
    format_duration,
    format_srt_timestamp,
    merge_short_segments,
    segment_windows,
    segments_to_srt,
)


class TestCleanText(unittest.TestCase):
    def test_collapses_whitespace(self):
        self.assertEqual(clean_text("  hello \n  world  "), "hello world")

    def test_empty(self):
        self.assertEqual(clean_text(""), "")
        self.assertEqual(clean_text("   "), "")


class TestMergeShortSegments(unittest.TestCase):
    def test_short_fragment_merges_with_next(self):
        segments = [
            Segment(0.0, 0.5, "Yes."),
            Segment(0.6, 4.0, "That is exactly what happened yesterday."),
        ]
        merged = merge_short_segments(segments)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].start, 0.0)
        self.assertEqual(merged[0].end, 4.0)
        self.assertIn("Yes.", merged[0].text)

    def test_long_segments_stay_separate(self):
        segments = [
            Segment(0.0, 5.0, "This is a reasonably long first sentence here."),
            Segment(5.2, 10.0, "And this is a reasonably long second sentence."),
        ]
        self.assertEqual(len(merge_short_segments(segments)), 2)

    def test_big_gap_prevents_merge(self):
        segments = [
            Segment(0.0, 0.5, "Yes."),
            Segment(5.0, 9.0, "A new thought after a long pause in the video."),
        ]
        self.assertEqual(len(merge_short_segments(segments)), 2)

    def test_empty_and_silent_segments_dropped(self):
        segments = [
            Segment(0.0, 2.0, "   "),
            Segment(2.0, 2.0, "zero length"),
            Segment(3.0, 7.0, "Real speech that should survive the filter."),
        ]
        merged = merge_short_segments(segments)
        self.assertEqual(len(merged), 1)
        self.assertTrue(merged[0].text.startswith("Real speech"))

    def test_merging_never_exceeds_max_duration(self):
        segments = [
            Segment(float(i), float(i) + 0.9, "word") for i in range(30)
        ]
        for seg in merge_short_segments(segments):
            self.assertLessEqual(seg.duration, 12.0 + 0.9)


class TestSegmentWindows(unittest.TestCase):
    def test_window_extends_into_following_silence(self):
        segments = [Segment(1.0, 3.0, "a"), Segment(5.0, 7.0, "b")]
        windows = segment_windows(segments, total_duration=10.0)
        self.assertEqual(windows[0], (1.0, 4.0))  # 1s -> next start at 5s
        self.assertEqual(windows[1], (5.0, 5.0))  # 5s -> end of video

    def test_window_never_shrinks_below_slot(self):
        # Overlapping segments (Whisper can emit these): window >= own slot.
        segments = [Segment(0.0, 4.0, "a"), Segment(3.0, 6.0, "b")]
        windows = segment_windows(segments, total_duration=6.0)
        self.assertGreaterEqual(windows[0][1], 4.0)


class TestComputeSpeed(unittest.TestCase):
    def test_clip_that_fits_is_not_slowed_down(self):
        self.assertEqual(compute_speed(2.0, 4.0), 1.0)
        self.assertEqual(compute_speed(4.0, 4.0), 1.0)

    def test_long_clip_speeds_up_by_exact_ratio(self):
        self.assertAlmostEqual(compute_speed(5.0, 4.0), 1.25)

    def test_speed_is_clamped_to_natural_range(self):
        self.assertEqual(compute_speed(10.0, 4.0), 1.35)
        self.assertEqual(compute_speed(10.0, 4.0, max_speed=1.5), 1.5)

    def test_degenerate_inputs(self):
        self.assertEqual(compute_speed(0.0, 4.0), 1.0)
        self.assertEqual(compute_speed(4.0, 0.0), 1.0)


class TestAtempoFilter(unittest.TestCase):
    def test_normal_speed(self):
        self.assertEqual(atempo_filter(1.25), "atempo=1.2500")

    def test_large_speed_is_chained(self):
        parts = atempo_filter(3.0).split(",")
        self.assertEqual(parts[0], "atempo=2.0")
        product = 1.0
        for part in parts:
            product *= float(part.split("=")[1])
        self.assertAlmostEqual(product, 3.0, places=3)

    def test_rejects_non_positive(self):
        with self.assertRaises(ValueError):
            atempo_filter(0)


class TestSrt(unittest.TestCase):
    def test_timestamp_format(self):
        self.assertEqual(format_srt_timestamp(0), "00:00:00,000")
        self.assertEqual(format_srt_timestamp(61.5), "00:01:01,500")
        self.assertEqual(format_srt_timestamp(3661.234), "01:01:01,234")
        self.assertEqual(format_srt_timestamp(-5), "00:00:00,000")

    def test_srt_document(self):
        srt = segments_to_srt(
            [Segment(0.0, 2.5, "Hello."), Segment(3.0, 5.0, "World.")]
        )
        self.assertIn("1\n00:00:00,000 --> 00:00:02,500\nHello.", srt)
        self.assertIn("2\n00:00:03,000 --> 00:00:05,000\nWorld.", srt)


class TestMisc(unittest.TestCase):
    def test_cache_key_is_stable_and_distinct(self):
        self.assertEqual(cache_key("voice", "hello"), cache_key("voice", "hello"))
        self.assertNotEqual(cache_key("voice", "hello"), cache_key("voice", "bye"))

    def test_format_duration(self):
        self.assertEqual(format_duration(42.34), "42.3s")
        self.assertEqual(format_duration(125), "2m 05s")
        self.assertEqual(format_duration(3909), "1h 05m 09s")


if __name__ == "__main__":
    unittest.main()
