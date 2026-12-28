<div align="center">

<img src="./banner-styled.svg" width="100%" alt="AI Video Dubbing System" />

<br />

<img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
<img src="https://img.shields.io/badge/Whisper-Speech%20AI-000000?style=for-the-badge&logo=openai&logoColor=white" alt="Whisper" />
<img src="https://img.shields.io/badge/edge--tts-Neural%20Voice-0e75b6?style=for-the-badge" alt="edge-tts" />
<img src="https://img.shields.io/badge/ffmpeg-Audio%20Pipeline-007808?style=for-the-badge&logo=ffmpeg&logoColor=white" alt="ffmpeg" />
<img src="https://github.com/Aadarsh-Rajput/AI-Video-Dubbing-System/actions/workflows/daily-checks.yml/badge.svg" alt="Daily project checks" />
<img src="https://img.shields.io/badge/License-MIT-e8830c?style=for-the-badge" alt="MIT License" />

</div>

# AI Video Dubbing System (any language → English)

Give this tool a YouTube link. It downloads the video, listens to the
speech, translates it to English, speaks the English in a natural voice,
and puts that voice back onto the video **in time with the original
speech**. You get a dubbed MP4, English subtitles (`.srt`), the transcript
(`.json`), and a report with the total processing time.

```bash
python -m dubbing "https://www.youtube.com/watch?v=VIDEO_ID" --output dubbed.mp4
```

---

## ✨ Highlights

- 🌍 **Any language → English** in one command, no API keys needed
- ⏱️ **Timing-matched dubbing** — every English line fits its original time slot, speed-clamped so voices stay natural
- 🎙️ **Neural voices** with concurrency, retries and per-line caching
- ♻️ **Resumable** — downloads, transcripts and voiced lines are cached; re-running picks up where it stopped
- 📄 **Four outputs** — dubbed MP4, English subtitles, transcript JSON and a processing-time report
- ✅ **Tested on real long videos** — Hindi videos of 30 minutes and about 2 hours, end to end

## How it works (architecture)

```mermaid
flowchart LR
    A[YouTube URL] --> B[yt-dlp download]
    B --> C[ffmpeg audio extract]
    C --> D[Whisper translate<br/>with timestamps]
    D --> E[Merge short fragments]
    E --> F[edge-tts neural voice]
    F --> G[ffmpeg timing fit]
    G --> H[Dubbed MP4 + subtitles]
```

```
 YouTube URL
     │
     ▼
 1. yt-dlp            download the video (best quality, merged to MP4)
     │
     ▼
 2. ffmpeg            extract the audio as 16 kHz mono WAV
     │
     ▼
 3. Whisper           listen + translate to English in one pass.
    (faster-whisper)  Every line comes with start/end timestamps.
     │
     ▼
 4. merge             join very short fragments ("Yes.") to the next line
     │
     ▼
 5. edge-tts          speak each English line in a neural voice
     │                (4 at a time, retries, cached on disk)
     ▼
 6. ffmpeg timing     fit each spoken line into its original time slot:
     │                speed up slightly if too long (max 1.35x),
     │                pad with silence if too short
     ▼
 7. ffmpeg assemble   join silence + lines in order = full dubbed track
     │
     ▼
 8. ffmpeg mux        original picture (copied, untouched) + dubbed audio
     │
     ▼
 dubbed.mp4  +  dubbed.srt  +  dubbed.transcript.json  +  dubbed.report.json
```

### Project layout

| File | Job |
|---|---|
| `dubbing/cli.py` | Command-line options (`python -m dubbing --help`) |
| `dubbing/pipeline.py` | Runs the 7 stages in order, times each one, writes the report |
| `dubbing/download.py` | yt-dlp download (reuses the cached file on re-runs) |
| `dubbing/transcribe.py` | Whisper: speech → English text with timestamps |
| `dubbing/tts.py` | edge-tts voices, with concurrency, retries and caching |
| `dubbing/audio.py` | All ffmpeg work: extract, fit, assemble, mux |
| `dubbing/utils.py` | Pure logic: segment merging, timing maths, SRT format |
| `dubbing/models.py` | The `Segment` type (start, end, text) |
| `tests/test_utils.py` | Unit tests for the pure logic |

---

## Setup

You need **Python 3.10+**, **ffmpeg**, and an internet connection
(Whisper's model downloads once; edge-tts speaks over the internet).
The `yt-dlp[default,deno]` requirement also installs yt-dlp's JavaScript
challenge solver and the Deno runtime; current YouTube downloads can fail
with HTTP 403 without them.

### Windows

```powershell
winget install Gyan.FFmpeg        # then close and reopen the terminal
ffmpeg -version                    # check it worked

cd AI-Video-Dubbing-System
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### macOS / Linux

```bash
brew install ffmpeg                # macOS
sudo apt install ffmpeg            # Ubuntu/Debian
ffmpeg -version                    # check it worked

cd AI-Video-Dubbing-System
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> First run downloads the Whisper model once (`small` ≈ 500 MB) and caches
> it. Later runs reuse it.

---

## Run it

```bash
# Basic: dub a YouTube video into English
python -m dubbing "https://www.youtube.com/watch?v=VIDEO_ID" --output dubbed.mp4

# Choose model and voice
python -m dubbing "https://www.youtube.com/watch?v=VIDEO_ID" \
    --output dubbed.mp4 --model small --voice en-US-AriaNeural

# Dub a local file instead (good for quick tests)
python -m dubbing --input-file my_video.mp4 --output dubbed.mp4 --model base

# See every option
python -m dubbing --help
```

Useful options:

| Option | Meaning | Default |
|---|---|---|
| `--model` | Whisper size: `tiny`/`base`/`small`/`medium`/`large-v3`. Bigger = more accurate, slower | `small` |
| `--voice` | edge-tts voice. Try `en-US-GuyNeural`, `en-GB-SoniaNeural`, `en-IN-NeerjaNeural`. Full list: `edge-tts --list-voices` | `en-US-AriaNeural` |
| `--source-language` | Original language code (`hi`, `es`, `ja`, …) if auto-detect struggles | auto-detect |
| `--concurrency` | TTS requests at once | `4` |
| `--max-speed` | Max speed-up when fitting a line into its slot | `1.35` |
| `--force` | Ignore caches, redo everything | off |

**Outputs** (written next to `--output`): the dubbed `.mp4`, English
subtitles `.srt`, transcript `.transcript.json`, and `.report.json` with
per-stage timings and the **total processing time**.

**Resume:** downloads, transcripts and voiced lines are cached in
`.dubbing_cache/`. If a run stops (crash, Ctrl+C, network), just run the
same command again — it picks up where it left off. Delete
`.dubbing_cache/` when you no longer need it (it can be large for long
videos).

---

## Long videos

Tested end-to-end on Hindi videos of 30 minutes and about 2 hours. For long videos: test a 2–3 minute clip first, keep a few GB free, keep the laptop plugged in with sleep disabled, and re-run the same command to resume from cache if anything stops.

## Design decisions (and why)

1. **Whisper `translate` task, not transcribe-then-translate.** Whisper can
   output English directly from any language, with timestamps, in one
   pass. A separate translation step would add cost and lose the link
   between a line and its timing.
2. **faster-whisper over openai-whisper.** Same models, but CTranslate2
   int8 inference is several times faster on CPU and segments stream out
   one by one. For a 2-hour video on a laptop this is the difference
   between practical and painful. openai-whisper is kept as a fallback.
3. **Timing: use the pause after each line.** A dubbed line may use its own
   slot *plus* the silence until the next line starts — nobody is speaking
   then. This free room means most lines need no speed change at all.
4. **Speed-up is clamped at 1.35x.** English is often longer or shorter
   than the original. Slight speed-up with ffmpeg `atempo` keeps pitch
   natural, but beyond ~1.35x speech sounds rushed and robotic. So: fit
   exactly if possible, clamp at 1.35x, pad short lines with silence
   (a pause sounds more natural than slowed-down speech), and only as a
   last resort trim a line that still overruns. Trims are counted in the
   report, never silent.
5. **Merge tiny fragments before voicing.** Whisper emits fragments like
   "Yes." Voicing each alone sounds choppy and wastes requests, so short
   fragments merge with the next line (with caps on length and gap).
6. **Everything is cached per video.** Download, transcript, and every
   voiced/fitted clip are stored under a hash of their inputs. Long jobs
   survive crashes and re-runs are cheap.
7. **ffmpeg does all audio work; Python never loads the track into RAM.**
   Pieces are fitted and concatenated as files, so a 2-hour video uses
   little memory.
8. **Video stream is copied, not re-encoded** (when the codec allows):
   faster, and picture quality is bit-for-bit the original. Re-encoding is
   only a fallback.

## Honest limitations

- **One voice for everyone.** No speaker diarisation: a panel discussion
  will be dubbed in a single voice, and overlapping speech will be merged
  or garbled by Whisper.
- **Background music/effects are lost.** The original audio is replaced,
  not mixed under the dub. Music-heavy videos will sound bare.
- **Lip-sync is approximate.** Lines start on time and fit their slot, but
  mouth movements will not match English words.
- **Translation quality = Whisper's.** Idioms, names and technical terms
  can be wrong, especially with noisy audio or rare languages. A bigger
  `--model` helps.
- **edge-tts needs internet** and is an unofficial free service; very long
  videos make many requests (mitigated by concurrency limits, retries and
  caching).
- **No emotion/prosody transfer.** The dub voice is clear and natural but
  will not laugh, whisper or shout with the original speaker.

---

## Tests

```bash
python -m unittest discover -s tests -v
```

These cover the pure logic: segment merging, time-window calculation,
speed fitting and its clamp, `atempo` filter building, and SRT formatting.
They need no ffmpeg, network or model downloads.

---


---

Built by [Aadarsh Rajput](https://github.com/Aadarsh-Rajput) · [LinkedIn](https://www.linkedin.com/in/aadarsh-rajput-00701a368)
