"""Automated video dubbing: any language in, English dub out, in time
with the original speech.

Pipeline: yt-dlp (download) -> ffmpeg (extract audio) -> Whisper
(transcribe + translate to English, with timestamps) -> edge-tts
(English voices) -> ffmpeg (fit each line to its time slot, assemble,
mux back onto the video).
"""

__version__ = "1.0.0"
