"""Small data types shared by every pipeline stage."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class Segment:
    """One piece of speech: English text plus where it belongs in time.

    ``start`` and ``end`` are seconds from the beginning of the video,
    taken from Whisper's timestamps for the original speech. Keeping them
    is what lets the English dub land in the same place as the original.
    """

    start: float
    end: float
    text: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Segment":
        return cls(
            start=float(data["start"]),
            end=float(data["end"]),
            text=str(data["text"]),
        )
