"""The pipeline: download -> extract -> transcribe/translate -> voice ->
fit to time slots -> assemble -> mux.

Each stage is timed, printed as it runs, and recorded in a report JSON
next to the output video (the report includes total processing time,
which the assignment asks for). Intermediates live in a per-video cache
folder, so an interrupted run resumes instead of starting over.
"""

from __future__ import annotations

import json
import shutil
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import audio, download, transcribe as transcribe_mod, tts
from .models import Segment
from .utils import (
    cache_key,
    compute_speed,
    format_duration,
    merge_short_segments,
    segment_windows,
    segments_to_srt,
)


@dataclass
class DubbingOptions:
    url: str | None = None
    input_file: Path | None = None
    output: Path = Path("dubbed.mp4")
    model: str = "small"
    voice: str = tts.DEFAULT_VOICE
    source_language: str | None = None
    work_dir: Path = Path(".dubbing_cache")
    concurrency: int = 4
    max_speed: float = 1.35
    force: bool = False  # ignore caches and redo every stage


@dataclass
class StageTimer:
    """Times each stage and keeps a record for the report."""

    stages: dict = field(default_factory=dict)

    @contextmanager
    def stage(self, name: str, label: str):
        print(f"\n[{name}] {label}")
        start = time.perf_counter()
        yield
        elapsed = time.perf_counter() - start
        self.stages[name] = round(elapsed, 2)
        print(f"[{name}] done in {format_duration(elapsed)}")


def _cache_dir_for(options: DubbingOptions, video_id: str) -> Path:
    return options.work_dir / video_id


def run(options: DubbingOptions) -> dict:
    """Run the full dubbing pipeline. Returns the report dictionary."""
    audio.require_ffmpeg()
    if bool(options.url) == bool(options.input_file):
        raise ValueError("Give exactly one of: a YouTube URL, or --input-file.")

    overall_start = time.perf_counter()
    timer = StageTimer()
    report: dict = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input": options.url or str(options.input_file),
        "model": options.model,
        "voice": options.voice,
    }

    # ---- Stage 1: get the source video ----------------------------------
    if options.url:
        info = download.fetch_video_info(options.url)
        video_id = info["id"]
        report["title"] = info["title"]
        print(f"Video: {info['title']}  ({format_duration(info['duration'])})")
        cache_dir = _cache_dir_for(options, video_id)
        with timer.stage("1/7 download", "Downloading video with yt-dlp..."):
            source_video = download.download_video(options.url, cache_dir)
    else:
        source_video = options.input_file
        if not source_video.exists():
            raise FileNotFoundError(f"Input file not found: {source_video}")
        stat = source_video.stat()
        video_id = "local-" + cache_key(source_video.name, stat.st_size, int(stat.st_mtime))
        report["title"] = source_video.name
        cache_dir = _cache_dir_for(options, video_id)
        timer.stages["1/7 download"] = 0.0
        print(f"\n[1/7 download] skipped (local file: {source_video})")

    cache_dir.mkdir(parents=True, exist_ok=True)
    video_duration = audio.probe_duration(source_video)
    report["video_duration_seconds"] = round(video_duration, 2)
    print(f"Source duration: {format_duration(video_duration)}")
    print(f"Cache folder:    {cache_dir}  (safe to delete after finishing)")

    # ---- Stage 2: extract audio for Whisper ------------------------------
    wav_path = cache_dir / "audio_16k.wav"
    with timer.stage("2/7 extract", "Extracting audio track (16 kHz mono)..."):
        if wav_path.exists() and not options.force:
            print("  using cached audio")
        else:
            audio.extract_audio(source_video, wav_path)

    # ---- Stage 3: transcribe + translate to English ----------------------
    transcript_cache = cache_dir / f"transcript_{options.model}.json"
    with timer.stage(
        "3/7 transcribe",
        f"Transcribing + translating to English (Whisper '{options.model}')...",
    ):
        if transcript_cache.exists() and not options.force:
            data = json.loads(transcript_cache.read_text(encoding="utf-8"))
            raw_segments = [Segment.from_dict(s) for s in data["segments"]]
            report["transcription"] = data["meta"]
            print(f"  using cached transcript ({len(raw_segments)} segments)")
        else:
            raw_segments, meta = transcribe_mod.transcribe(
                wav_path,
                model_size=options.model,
                source_language=options.source_language,
            )
            report["transcription"] = meta
            transcript_cache.write_text(
                json.dumps(
                    {"meta": meta, "segments": [s.to_dict() for s in raw_segments]},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

    if not raw_segments:
        raise RuntimeError(
            "No speech was found in this video, so there is nothing to dub. "
            "Check the video actually contains spoken audio."
        )

    segments = merge_short_segments(raw_segments)
    report["segments_before_merge"] = len(raw_segments)
    report["segments_after_merge"] = len(segments)
    print(
        f"  {len(raw_segments)} raw segments -> {len(segments)} after merging "
        "very short fragments"
    )

    # ---- Stage 4: synthesise English speech ------------------------------
    tts_dir = cache_dir / "tts"
    with timer.stage(
        "4/7 voice", f"Synthesising English speech ({options.voice})..."
    ):
        clip_paths = tts.synthesise_segments(
            segments, options.voice, tts_dir, concurrency=options.concurrency
        )

    # ---- Stage 5: fit each clip into its original time slot --------------
    fitted_dir = cache_dir / "fitted"
    windows = segment_windows(segments, video_duration)
    trimmed = 0
    sped_up = 0
    with timer.stage("5/7 timing", "Fitting each line into its original time slot..."):
        fitted_paths: list[Path] = []
        for seg, clip_path, (_start, window) in zip(segments, clip_paths, windows):
            clip_duration = audio.probe_duration(clip_path)
            speed = compute_speed(clip_duration, window, max_speed=options.max_speed)
            if speed > 1.001:
                sped_up += 1
            if clip_duration / speed > window + 0.05:
                trimmed += 1  # even at max speed it overran; end is trimmed
            fitted = fitted_dir / (
                cache_key(clip_path.name, round(window, 3), round(speed, 3)) + ".wav"
            )
            if not (fitted.exists() and not options.force):
                audio.fit_clip(clip_path, fitted, window, speed)
            fitted_paths.append(fitted)
    report["lines_sped_up"] = sped_up
    report["lines_trimmed_at_max_speed"] = trimmed
    print(
        f"  {sped_up}/{len(segments)} lines sped up slightly to fit; "
        f"{trimmed} still overran at max speed and were trimmed"
    )

    # ---- Stage 6: assemble the full dubbed track -------------------------
    # Timeline pieces: [silence to first line] line, line, ... [tail silence]
    # Each fitted line already includes its trailing pause, so joining them
    # in order reproduces the original timing exactly.
    dubbed_audio = cache_dir / "dubbed_audio.wav"
    with timer.stage("6/7 assemble", "Assembling the full dubbed audio track..."):
        parts: list[Path] = []
        first_start = segments[0].start
        if first_start > 0.05:
            lead = cache_dir / f"silence_lead_{round(first_start, 3)}.wav"
            if not lead.exists() or options.force:
                audio.make_silence(lead, first_start)
            parts.append(lead)
        parts.extend(fitted_paths)

        covered_until = windows[-1][0] + windows[-1][1]
        tail = video_duration - covered_until
        if tail > 0.05:
            tail_path = cache_dir / f"silence_tail_{round(tail, 3)}.wav"
            if not tail_path.exists() or options.force:
                audio.make_silence(tail_path, tail)
            parts.append(tail_path)

        audio.concat_wavs(parts, dubbed_audio)

    # ---- Stage 7: mux dubbed audio onto the original video ---------------
    with timer.stage("7/7 mux", "Combining dubbed audio with the original video..."):
        if audio.has_video_stream(source_video):
            report["mux_method"] = audio.mux(source_video, dubbed_audio, options.output)
        else:
            # Audio-only input: the "dubbed video" is just the dubbed audio.
            options.output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(dubbed_audio, options.output)
            report["mux_method"] = "audio-only input; output is the dubbed audio"

    # ---- Sidecar files: subtitles, transcript, report --------------------
    srt_path = options.output.with_suffix(".srt")
    srt_path.write_text(segments_to_srt(segments), encoding="utf-8")

    transcript_path = options.output.with_suffix(".transcript.json")
    transcript_path.write_text(
        json.dumps([s.to_dict() for s in segments], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    total = time.perf_counter() - overall_start
    report["stages_seconds"] = timer.stages
    report["total_processing_seconds"] = round(total, 2)
    report["output_video"] = str(options.output)
    report["output_srt"] = str(srt_path)
    report["output_transcript_json"] = str(transcript_path)

    report_path = options.output.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print(f"Dubbed video : {options.output}")
    print(f"Subtitles    : {srt_path}")
    print(f"Transcript   : {transcript_path}")
    print(f"Run report   : {report_path}")
    print(
        f"Total processing time: {format_duration(total)} "
        f"({total:.1f} seconds) for a {format_duration(video_duration)} video"
    )
    print("=" * 60)
    return report
