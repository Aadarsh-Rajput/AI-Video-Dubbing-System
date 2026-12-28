"""Command-line interface.

Examples:
    python -m dubbing "https://www.youtube.com/watch?v=VIDEO_ID" --output dubbed.mp4
    python -m dubbing --input-file my_video.mp4 --output dubbed.mp4 --model base
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .pipeline import DubbingOptions, run
from .tts import DEFAULT_VOICE

EXAMPLE_VOICES = (
    "en-US-AriaNeural (female, US), en-US-GuyNeural (male, US), "
    "en-GB-SoniaNeural (female, UK), en-IN-NeerjaNeural (female, Indian English)"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dubbing",
        description=(
            "Dub a YouTube video (any language) into English, keeping each "
            "line in time with the original speech."
        ),
        epilog=(
            "Examples:\n"
            '  python -m dubbing "https://www.youtube.com/watch?v=XXXX" '
            "--output dubbed.mp4\n"
            "  python -m dubbing --input-file clip.mp4 --output dubbed.mp4 "
            "--model base\n\n"
            f"Some voices to try: {EXAMPLE_VOICES}\n"
            "Full voice list:  edge-tts --list-voices"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "url",
        nargs="?",
        help="YouTube URL of the video to dub (omit when using --input-file)",
    )
    parser.add_argument(
        "--input-file",
        type=Path,
        help="Dub a local video file instead of downloading from YouTube",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dubbed.mp4"),
        help="Output video path (default: dubbed.mp4). A .srt, "
        ".transcript.json and .report.json are written next to it.",
    )
    parser.add_argument(
        "--model",
        default="small",
        choices=["tiny", "base", "small", "medium", "large-v3"],
        help="Whisper model size. Bigger = more accurate but slower. "
        "'small' is a good balance; 'base' for quick tests (default: small)",
    )
    parser.add_argument(
        "--voice",
        default=DEFAULT_VOICE,
        help=f"edge-tts voice for the English dub (default: {DEFAULT_VOICE})",
    )
    parser.add_argument(
        "--source-language",
        default=None,
        help="Language code of the original speech, e.g. hi, es, ja. "
        "Default: auto-detect",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=Path(".dubbing_cache"),
        help="Folder for downloads and cached intermediates "
        "(default: .dubbing_cache)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="How many text-to-speech requests to run at once (default: 4)",
    )
    parser.add_argument(
        "--max-speed",
        type=float,
        default=1.35,
        help="Maximum speed-up allowed when fitting a line into its time "
        "slot; higher fits more but sounds rushed (default: 1.35)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore cached intermediates and redo every stage",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if bool(args.url) == bool(args.input_file):
        parser.error("give exactly one of: a YouTube URL, or --input-file PATH")

    options = DubbingOptions(
        url=args.url,
        input_file=args.input_file,
        output=args.output,
        model=args.model,
        voice=args.voice,
        source_language=args.source_language,
        work_dir=args.work_dir,
        concurrency=args.concurrency,
        max_speed=args.max_speed,
        force=args.force,
    )
    try:
        run(options)
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(
            "\nStopped. Re-run the same command to resume from the cache.",
            file=sys.stderr,
        )
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
