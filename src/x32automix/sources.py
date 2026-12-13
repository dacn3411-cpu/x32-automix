"""Finding and reading recordings.

Two layouts are supported:

* **X-Live session folder** (X32 SD/USB card): an 8-hex-digit folder holding
  ``00000001.WAV``, ``00000002.WAV`` ... Each file is a multichannel (8/16/32ch)
  32-bit PCM WAV; the recorder starts a new file at the FAT32 4 GiB limit, so
  the files are one continuous recording that must be joined in order.
* **Individual track files** (e.g. a DAW recording via the X-USB card, or
  exported stems): every WAV/FLAC/AIFF is one source; mono files are one track,
  multichannel files are split into one track per channel.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

AUDIO_EXT = {".wav", ".flac", ".aif", ".aiff", ".w64", ".rf64"}
_XLIVE_FILE = re.compile(r"^[0-9a-fA-F]{8}\.wav$", re.IGNORECASE)


class SourceError(Exception):
    pass


@dataclass
class Stream:
    """One continuous recording made of one or more files with the same layout."""

    files: list[Path]
    channels: int
    samplerate: int
    frames: int
    file_frames: list[int] = field(default_factory=list)
    is_xlive: bool = False

    @property
    def label(self) -> str:
        if self.is_xlive:
            return f"X-Live {self.files[0].parent.name} ({len(self.files)}개 파일)"
        return self.files[0].name


def _info(p: Path):
    try:
        return sf.info(str(p))
    except Exception as e:  # noqa: BLE001
        raise SourceError(f"오디오 파일을 읽을 수 없습니다: {p.name} ({e})") from e


def find_xlive_sessions(folder: Path) -> list[Path]:
    """Sub-folders of `folder` that look like X-Live sessions."""
    out = []
    for d in sorted(folder.iterdir()):
        if d.is_dir() and any(_XLIVE_FILE.match(f.name) for f in d.iterdir() if f.is_file()):
            out.append(d)
    return out


def discover(paths: list[str | Path]) -> list[Stream]:
    """Turn user-selected files/folders into streams."""
    streams: list[Stream] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in AUDIO_EXT
                           and not f.name.startswith("._"))
            if not files:
                sessions = find_xlive_sessions(p)
                if sessions:
                    names = ", ".join(s.name for s in sessions[:10])
                    raise SourceError(
                        "이 폴더에는 여러 X-Live 세션이 있습니다. 세션 폴더 하나를 선택하세요: " + names)
                raise SourceError(f"폴더에 오디오 파일이 없습니다: {p}")
            xl = [f for f in files if _XLIVE_FILE.match(f.name)]
            if xl and len(xl) == len(files):
                streams.append(_xlive_stream(xl))
            else:
                streams.extend(_single_stream(f) for f in files)
        elif p.is_file():
            streams.append(_single_stream(p))
        else:
            raise SourceError(f"경로를 찾을 수 없습니다: {p}")
    if not streams:
        raise SourceError("선택한 항목에서 오디오를 찾지 못했습니다.")
    rates = {s.samplerate for s in streams}
    if len(rates) > 1:
        raise SourceError(f"샘플레이트가 서로 다른 파일이 섞여 있습니다: {sorted(rates)} Hz")
    return streams


def _single_stream(f: Path) -> Stream:
    i = _info(f)
    return Stream([f], i.channels, i.samplerate, i.frames, [i.frames])


def _xlive_stream(files: list[Path]) -> Stream:
    files = sorted(files, key=lambda f: int(f.stem, 16))
    infos = [_info(f) for f in files]
    ch = {i.channels for i in infos}
    sr = {i.samplerate for i in infos}
    if len(ch) != 1 or len(sr) != 1:
        raise SourceError("X-Live 세션 안의 파일들의 채널 수/샘플레이트가 다릅니다.")
    frames = [i.frames for i in infos]
    return Stream(files, ch.pop(), sr.pop(), sum(frames), frames, is_xlive=True)


class StreamReader:
    """Reads fixed-size blocks across file boundaries; zero-pads past the end."""

    def __init__(self, stream: Stream, start: int = 0):
        self.s = stream
        self.fi = 0
        self.fh: sf.SoundFile | None = None
        self._seek(start)

    def _seek(self, pos: int) -> None:
        self.close()
        self.fi = 0
        while self.fi < len(self.s.files) and pos >= self.s.file_frames[self.fi]:
            pos -= self.s.file_frames[self.fi]
            self.fi += 1
        if self.fi < len(self.s.files):
            self.fh = sf.SoundFile(str(self.s.files[self.fi]))
            self.fh.seek(pos)

    def read(self, n: int) -> np.ndarray:
        out = np.zeros((n, self.s.channels), dtype=np.float32)
        got = 0
        while got < n and self.fh is not None:
            d = self.fh.read(n - got, dtype="float32", always_2d=True)
            out[got:got + len(d)] = d
            got += len(d)
            if got < n:  # end of this file -> next one
                self.fh.close()
                self.fi += 1
                self.fh = sf.SoundFile(str(self.s.files[self.fi])) if self.fi < len(self.s.files) else None
        return out

    def close(self) -> None:
        if self.fh is not None:
            self.fh.close()
            self.fh = None


class MultiReader:
    """Reads the same time span from several streams at once."""

    def __init__(self, streams: list[Stream], start: int = 0):
        self.readers = [StreamReader(s, start) for s in streams]

    def read(self, n: int) -> list[np.ndarray]:
        return [r.read(n) for r in self.readers]

    def close(self) -> None:
        for r in self.readers:
            r.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()
