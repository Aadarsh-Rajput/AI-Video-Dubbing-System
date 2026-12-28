"""Download a YouTube video with yt-dlp (or reuse the cached copy)."""

from __future__ import annotations

from pathlib import Path


class DownloadError(RuntimeError):
    pass


def _import_yt_dlp():
    try:
        import yt_dlp  # noqa: F401
    except ImportError as exc:
        raise DownloadError(
            "yt-dlp is not installed, so YouTube URLs cannot be downloaded.\n"
            "Fix:  pip install -r requirements.txt\n"
            "(Local files still work without it: use --input-file.)"
        ) from exc
    return yt_dlp


def fetch_video_info(url: str) -> dict:
    """Look up id/title/duration without downloading (used for the cache key)."""
    yt_dlp = _import_yt_dlp()
    opts = {"quiet": True, "no_warnings": True, "noplaylist": True}
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as exc:  # yt-dlp raises its own error types
        raise DownloadError(f"Could not read that YouTube URL: {exc}") from exc
    if info is None:
        raise DownloadError("Could not read that YouTube URL (no video info).")
    return {
        "id": str(info.get("id") or "unknown"),
        "title": str(info.get("title") or "Untitled"),
        "duration": float(info.get("duration") or 0),
    }


def download_video(url: str, dest_dir: Path) -> Path:
    """Download best video+audio merged into one MP4 inside ``dest_dir``.

    If the file is already there (a previous run), it is reused — re-running
    the tool never re-downloads a 2-hour video.
    """
    yt_dlp = _import_yt_dlp()
    dest_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(dest_dir.glob("source.*"))
    existing = [p for p in existing if p.suffix.lower() in {".mp4", ".mkv", ".webm"}]
    if existing and existing[0].stat().st_size > 0:
        return existing[0]

    opts = {
        # Prefer H.264/AAC in MP4 so the final mux can stream-copy the video;
        # fall back to whatever best combination exists.
        "format": (
            "bestvideo[ext=mp4][vcodec^=avc1]+bestaudio[ext=m4a]/"
            "bestvideo+bestaudio/best"
        ),
        "merge_output_format": "mp4",
        "outtmpl": str(dest_dir / "source.%(ext)s"),
        "noplaylist": True,
        "quiet": False,
        "no_warnings": True,
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([url])
    except Exception as exc:
        raise DownloadError(f"Download failed: {exc}") from exc

    downloaded = sorted(dest_dir.glob("source.*"))
    downloaded = [p for p in downloaded if p.suffix.lower() in {".mp4", ".mkv", ".webm"}]
    if not downloaded:
        raise DownloadError("Download finished but no video file was produced.")
    return downloaded[0]
