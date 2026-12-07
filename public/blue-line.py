#!/usr/bin/env python3
"""Blue Line — mute St. Louis Blues breaks and hand SPDIF to Spotify.

Watches the Brave picture. It finds the top scoreboard on its own — you don't
draw a box. Video stays on HDMI. Game audio is heard through a low-latency tap
to the SPDIF device, so lip sync stays intact. When the top scoreboard or the
Blue Note mark is on screen, the game keeps the receiver. When that graphic
has been gone for a few seconds, Brave is muted and Spotify plays. Saved
commercials and silence are not used to make that call.

Quick start (Linux Mint, Cinnamon on X11, Spotify desktop app already open):
  sudo apt install python3-numpy pulseaudio-utils playerctl xdotool
  python3 blue-line.py setup
  python3 blue-line.py run

Full-screen the game and leave this running. The scoreboard locks by itself
at the top of the picture. Nothing to draw.
If audio ever gets stuck: python3 blue-line.py stop
"""

from __future__ import annotations

import argparse
import base64
import ctypes
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import wave
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

try:
    import numpy as np
except ImportError:
    sys.stderr.write(
        "Blue Line needs numpy.\n"
        "Install it with: sudo apt install python3-numpy\n"
    )
    raise SystemExit(1)


SR = 16000
N_FFT = 2048
HOP = 1024
N_MELS = 40
APP = "blue-line"
SINK_NAME = "blue_line_game"

DEFAULTS: dict = {
    "spdif_sink": "auto",
    "latency_msec": 20,
    "match_threshold": 0.88,
    "match_seconds": 1.5,
    "silence_seconds": 2.0,
    "game_silence_seconds": 12.0,
    "silence_rms": 0.006,
    "return_seconds": 2.2,
    "min_break_seconds": 2.4,
    "spotify_player": "spotify",
    "panel_port": 8770,
    "notify": True,
    "apps": ["brave"],
    "spotify_mode": "pause",
    "bug_region": {"x": 0.33, "y": 0.012, "w": 0.34, "h": 0.105},
    "bug_auto": True,
    "bug_threshold": 0.8,
    "bug_hold_threshold": 0.62,
    "bug_absent_seconds": 2.0,
    "bug_absent_game_seconds": 6.0,
    "break_hold_seconds": 5.0,
    "bug_return_seconds": 0.45,
    "catch_intermission": False,
    "visual_max_distance": 36,
    "visual_seconds": 1.1,
}


def config_dir() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / APP


def data_dir() -> Path:
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / APP


def config_path() -> Path:
    return config_dir() / "config.json"


def load_config() -> dict:
    cfg = dict(DEFAULTS)
    path = config_path()
    if path.exists():
        try:
            stored = json.loads(path.read_text())
            if isinstance(stored, dict):
                cfg.update({k: stored[k] for k in stored if k in DEFAULTS or k == "spdif_sink"})
        except (OSError, json.JSONDecodeError):
            pass
    cfg["data_dir"] = str(data_dir())
    return cfg


def save_config(cfg: dict) -> None:
    config_dir().mkdir(parents=True, exist_ok=True)
    keep = {k: cfg[k] for k in DEFAULTS if k in cfg}
    config_path().write_text(json.dumps(keep, indent=2) + "\n")


def hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def make_filterbank(
    sr: int = SR, n_fft: int = N_FFT, n_mels: int = N_MELS, fmin: float = 80.0, fmax: float = 7600.0
) -> np.ndarray:
    n_freq = n_fft // 2 + 1
    mels = np.linspace(hz_to_mel(np.array(fmin)), hz_to_mel(np.array(min(fmax, sr / 2 - 1))), n_mels + 2)
    bins = np.floor((n_fft + 1) * mel_to_hz(mels) / sr).astype(int)
    bins = np.clip(bins, 0, n_freq - 1)
    fb = np.zeros((n_mels, n_freq), dtype=np.float32)
    for i in range(n_mels):
        left, center, right = int(bins[i]), int(bins[i + 1]), int(bins[i + 2])
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        for j in range(left, min(center, n_freq)):
            fb[i, j] = (j - left) / (center - left)
        for j in range(center, min(right, n_freq)):
            fb[i, j] = (right - j) / max(1, right - center)
    return fb


FILTERBANK = make_filterbank()
HANN = np.hanning(N_FFT).astype(np.float32)


def pcm_to_mels(x: np.ndarray, fb: np.ndarray = FILTERBANK) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.size < N_FFT:
        x = np.pad(x, (0, N_FFT - x.size))
    n = 1 + (x.size - N_FFT) // HOP
    out = np.empty((n, fb.shape[0]), dtype=np.float32)
    for i in range(n):
        frame = x[i * HOP : i * HOP + N_FFT] * HANN
        power = np.abs(np.fft.rfft(frame)) ** 2
        mel = np.log1p(fb @ power)
        out[i] = mel / (np.linalg.norm(mel) + 1e-8)
    return out


def best_score(live: np.ndarray, ref: np.ndarray) -> float:
    """Mean cosine of the recent live frames against the best alignment in ref."""
    if live.size == 0 or ref.size == 0:
        return 0.0
    if ref.shape[0] < 4 or live.shape[0] < 4:
        return 0.0
    window = live
    if ref.shape[0] < window.shape[0]:
        window = live[-ref.shape[0] :]
    sims = window @ ref.T
    w, m = sims.shape
    if m < w:
        return 0.0
    span = m - w + 1
    scores = np.zeros(span, dtype=np.float32)
    for i in range(w):
        scores += sims[i, i : i + span]
    scores /= w
    return float(scores.max())


def match_library(live: np.ndarray, ads: list[dict], threshold: float) -> tuple[float, str | None]:
    best = 0.0
    name = None
    if live.shape[0] < 4:
        return 0.0, None
    for ad in ads:
        score = best_score(live, ad["mels"])
        if score > best:
            best = score
            name = ad["name"]
    if best < threshold:
        return best, None
    return best, name


class StreamMel:
    def __init__(self) -> None:
        self.buf = np.zeros(0, dtype=np.float32)

    def push(self, x: np.ndarray) -> list[np.ndarray]:
        if x.size == 0:
            return []
        self.buf = np.concatenate([self.buf, np.asarray(x, dtype=np.float32)])
        frames: list[np.ndarray] = []
        while self.buf.size >= N_FFT:
            frame = self.buf[:N_FFT] * HANN
            power = np.abs(np.fft.rfft(frame)) ** 2
            mel = np.log1p(FILTERBANK @ power)
            frames.append((mel / (np.linalg.norm(mel) + 1e-8)).astype(np.float32))
            self.buf = self.buf[HOP:]
        return frames


class Ring:
    def __init__(self, seconds: float = 90.0, sr: int = SR) -> None:
        self.n = int(seconds * sr)
        self.buf = np.zeros(self.n, dtype=np.float32)
        self.pos = 0
        self.filled = 0
        self.lock = threading.Lock()

    def write(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float32).reshape(-1)
        n = int(x.size)
        if n <= 0:
            return
        with self.lock:
            if n >= self.n:
                self.buf[:] = x[-self.n :]
                self.pos = 0
                self.filled = self.n
                return
            end = self.pos + n
            if end <= self.n:
                self.buf[self.pos : end] = x
            else:
                k = self.n - self.pos
                self.buf[self.pos :] = x[:k]
                self.buf[: n - k] = x[k:]
            self.pos = (self.pos + n) % self.n
            self.filled = min(self.n, self.filled + n)

    def last(self, seconds: float, sr: int = SR) -> np.ndarray:
        want = int(seconds * sr)
        with self.lock:
            n = min(want, self.filled)
            if n <= 0:
                return np.zeros(0, dtype=np.float32)
            start = (self.pos - n) % self.n
            if start < self.pos:
                return self.buf[start : self.pos].copy()
            return np.concatenate([self.buf[start:], self.buf[: self.pos]])


def frame_stats(x: np.ndarray) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return 0.0, 1.0, 0.0
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    peak = float(np.max(np.abs(x)))
    crest = peak / (rms + 1e-9)
    signs = x >= 0
    zcr = float(np.mean(signs[1:] != signs[:-1])) if x.size > 1 else 0.0
    return rms, crest, zcr


def clip_after_last_gap(x: np.ndarray, sr: int = SR, gap: float = 0.35) -> np.ndarray:
    """Keep the audio after the last real silence gap.

    Saving "the last 30s" would otherwise glue the preceding play onto the
    commercial, and the fingerprint would later match the game itself.
    """
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    win = max(1, int(0.05 * sr))
    if x.size < win * 10:
        return trim_silence(x)
    n = x.size // win
    rms = np.empty(n, dtype=np.float32)
    for i in range(n):
        chunk = x[i * win : (i + 1) * win]
        rms[i] = np.sqrt(np.mean(chunk * chunk) + 1e-12)
    peak = float(np.percentile(rms, 90))
    thr = max(peak * 0.18, 1e-4)
    silent = rms < thr
    need = max(2, int(round(gap / 0.05)))
    i = n - 1
    while i > 0 and silent[i]:
        i -= 1
    end = i + 1
    while i > 0 and not silent[i]:
        i -= 1
    gap_end = i + 1
    gap_len = 0
    while i >= 0 and silent[i]:
        gap_len += 1
        i -= 1
    start = 0 if gap_len < need else gap_end
    return trim_silence(x[start * win : end * win])


def trim_silence(x: np.ndarray, sr: int = SR, ratio: float = 0.14) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    win = max(1, int(0.05 * sr))
    if x.size < win * 4:
        return x
    n = x.size // win
    rms = np.empty(n, dtype=np.float32)
    for i in range(n):
        chunk = x[i * win : (i + 1) * win]
        rms[i] = np.sqrt(np.mean(chunk * chunk) + 1e-12)
    peak = float(np.percentile(rms, 90))
    thr = max(peak * ratio, 1e-4)
    hot = np.flatnonzero(rms > thr)
    if hot.size == 0:
        return np.zeros(0, dtype=np.float32)
    pad = 3
    a = max(0, int(hot[0]) - pad)
    b = min(n, int(hot[-1]) + 1 + pad)
    return x[a * win : b * win].copy()


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    return s or "ad"


def write_wav(path: Path, x: np.ndarray, sr: int = SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(x, -1, 1)
    ints = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(ints.tobytes())


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    ints = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        ints = ints.reshape(-1, ch).mean(axis=1)
    if sr != SR and ints.size:
        # Linear resample. Ads are short; quality only has to survive fingerprinting.
        dur = ints.size / sr
        n = max(1, int(dur * SR))
        src_x = np.linspace(0, 1, ints.size, endpoint=False)
        dst_x = np.linspace(0, 1, n, endpoint=False)
        ints = np.interp(dst_x, src_x, ints).astype(np.float32)
    return ints


class Library:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.ads_dir = root / "ads"
        self.ads_dir.mkdir(parents=True, exist_ok=True)
        self.ads: list[dict] = []
        self.lock = threading.Lock()
        self.reload()

    def reload(self) -> None:
        found: list[dict] = []
        for meta_path in sorted(self.ads_dir.glob("*.json")):
            wav_path = meta_path.with_suffix(".wav")
            if not wav_path.exists():
                continue
            try:
                meta = json.loads(meta_path.read_text())
                pcm = read_wav(wav_path)
                mels = pcm_to_mels(pcm)
            except (OSError, json.JSONDecodeError, wave.Error):
                continue
            frames = np.zeros((0, 256), dtype=np.uint8)
            frames_path = self.ads_dir / f"{meta_path.stem}.frames.npy"
            if frames_path.exists():
                try:
                    loaded = np.load(frames_path)
                    if isinstance(loaded, np.ndarray) and loaded.ndim == 2 and loaded.shape[1] == 256:
                        frames = loaded.astype(np.uint8)
                except (OSError, ValueError):
                    frames = np.zeros((0, 256), dtype=np.uint8)
            found.append(
                {
                    "slug": meta_path.stem,
                    "name": meta.get("name") or meta_path.stem,
                    "seconds": round(pcm.size / SR, 2),
                    "mels": mels,
                    "frames": frames,
                    "wav": wav_path,
                }
            )
        with self.lock:
            self.ads = found

    def list_public(self) -> list[dict]:
        with self.lock:
            return [{"slug": a["slug"], "name": a["name"], "seconds": a["seconds"]} for a in self.ads]

    def snapshot(self) -> list[dict]:
        with self.lock:
            return list(self.ads)

    def add(self, name: str, pcm: np.ndarray, frames: list[np.ndarray] | None = None) -> dict:
        pcm = trim_silence(np.asarray(pcm, dtype=np.float32))
        if pcm.size < int(1.5 * SR):
            raise ValueError("That clip is under 1.5s after trimming silence. Let the spot play, then save again.")
        slug = slugify(name)
        base = slug
        n = 2
        while (self.ads_dir / f"{slug}.wav").exists():
            slug = f"{base}-{n}"
            n += 1
        write_wav(self.ads_dir / f"{slug}.wav", pcm)
        usable: list[np.ndarray] = []
        for frame in frames or []:
            arr = np.asarray(frame, dtype=np.uint8).ravel()
            if arr.size != 256:
                continue
            ones = int(arr.sum())
            if ones < 28 or ones > 228:
                continue
            if usable and int(np.count_nonzero(usable[-1] != arr)) < 10:
                continue
            usable.append(arr)
        if usable:
            np.save(self.ads_dir / f"{slug}.frames.npy", np.stack(usable).astype(np.uint8))
        meta = {
            "name": name.strip() or slug,
            "seconds": round(pcm.size / SR, 2),
            "frames": len(usable),
            "created": time.time(),
        }
        (self.ads_dir / f"{slug}.json").write_text(json.dumps(meta, indent=2) + "\n")
        self.reload()
        return meta | {"slug": slug}

    def forget(self, slug: str) -> bool:
        slug = slugify(slug)
        ok = False
        for name in (f"{slug}.wav", f"{slug}.json", f"{slug}.frames.npy"):
            p = self.ads_dir / name
            if p.exists():
                p.unlink()
                ok = True
        if ok:
            self.reload()
        return ok

    def match_visual(self, digest: np.ndarray, threshold: int) -> tuple[int, str | None]:
        digest = np.asarray(digest, dtype=np.uint8).ravel()
        best = 256
        name = None
        if digest.size != 256:
            return best, None
        with self.lock:
            ads = list(self.ads)
        for ad in ads:
            frames = ad.get("frames")
            if frames is None or len(frames) == 0:
                continue
            dist = int(np.count_nonzero(frames != digest, axis=1).min())
            if dist < best:
                best = dist
                name = ad["name"]
        if best > int(threshold):
            return best, None
        return best, name

    def wav_path(self, slug: str) -> Path | None:
        slug = slugify(slug)
        p = self.ads_dir / f"{slug}.wav"
        return p if p.exists() else None


def game_like(rms: float, crest: float, zcr: float, rms_std: float, silence_rms: float) -> bool:
    """Crowd and commentary, as opposed to a limited commercial bed or silence.

    Music beds sit under ~2.9 crest with a low zero-crossing rate. A flat loud
    level (voiceover locked to a compressor, or a jingle) also fails: hockey
    audio wanders because the crowd does. rms_std is the stdev of log10(rms)
    over the last few chunks.
    """
    if rms < silence_rms * 1.7:
        return False
    if crest <= 2.9 and zcr <= 0.18:
        return False
    if rms_std < 0.045 and crest < 4.2:
        return False
    return True


def commercial_clip(x: np.ndarray, sr: int = SR, drop_tail: float = 2.6) -> np.ndarray:
    """The loud body of a break, without the game that leaked back in at the end."""
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    tail = int(drop_tail * sr)
    if x.size > tail + int(3 * sr):
        x = x[:-tail]
    x = trim_silence(x, sr)
    cap = int(48 * sr)
    if x.size > cap:
        x = x[:cap]
    return x


def spot_worth_learning(
    pcm: np.ndarray,
    ads: list[dict],
    threshold: float,
    silence_rms: float = 0.006,
    drop_tail: float = 2.6,
) -> np.ndarray | None:
    """A spot we have not already saved. Crowd noise and dead air return None."""
    clip = commercial_clip(pcm, drop_tail=drop_tail)
    if clip.size < int(3.5 * SR):
        return None
    rms, crest, zcr = frame_stats(clip)
    win = int(0.25 * SR)
    n = clip.size // win
    if n < 4:
        return None
    levels = np.empty(n, dtype=np.float32)
    for i in range(n):
        chunk = clip[i * win : (i + 1) * win]
        levels[i] = np.sqrt(np.mean(chunk * chunk) + 1e-12)
    rms_std = float(np.std(np.log10(levels + 1e-6)))
    if game_like(float(rms), crest, zcr, rms_std, silence_rms):
        return None
    if float(np.percentile(levels, 80)) < silence_rms * 3:
        return None
    _score, name = match_library(pcm_to_mels(clip), ads, threshold * 0.92)
    if name is not None:
        return None
    return clip


def downsample_gray(gray: np.ndarray, width: int = 180, aspect: float | None = None) -> np.ndarray:
    gray = np.asarray(gray)
    if gray.ndim != 2 or gray.size == 0:
        return np.zeros((8, width), dtype=np.uint8)
    h, w = gray.shape
    if w < 2 or h < 2:
        return np.zeros((8, width), dtype=np.uint8)
    tw = max(16, min(width, w))
    if aspect and aspect > 0:
        th = max(8, int(round(tw * aspect)))
    else:
        th = max(8, int(round(h * (tw / w))))
    ys = np.linspace(0, h, th, endpoint=False).astype(int)
    xs = np.linspace(0, w, tw, endpoint=False).astype(int)
    return np.ascontiguousarray(gray[ys][:, xs])


def _mask_shift(mask: int) -> int:
    mask = int(mask)
    if mask <= 0:
        return 0
    return (mask & -mask).bit_length() - 1


def packed_to_gray(
    raw: bytes | np.ndarray,
    w: int,
    h: int,
    bpl: int,
    red: int,
    green: int,
    blue: int,
    bpp: int,
) -> np.ndarray:
    """XImage bytes → uint8 grayscale. Little-endian 24/32-bit pixels."""
    arr = np.frombuffer(raw, dtype=np.uint8)
    need = bpl * h
    if arr.size < need or w < 1 or h < 1:
        return np.zeros((max(h, 1), max(w, 1)), dtype=np.uint8)
    arr = arr[:need].reshape(h, bpl)
    if bpp >= 32 and bpl >= w * 4 and red and green and blue:
        pix = arr[:, : w * 4].reshape(h, w, 4)
        ri, gi, bi = _mask_shift(red) // 8, _mask_shift(green) // 8, _mask_shift(blue) // 8
        if max(ri, gi, bi) <= 3:
            r = pix[:, :, ri].astype(np.float32)
            g = pix[:, :, gi].astype(np.float32)
            b = pix[:, :, bi].astype(np.float32)
            return np.clip(0.299 * r + 0.587 * g + 0.114 * b, 0, 255).astype(np.uint8)
    if bpp >= 32 and bpl >= w * 4:
        pix = arr[:, : w * 4].reshape(h, w, 4)
        b = pix[:, :, 0].astype(np.float32)
        g = pix[:, :, 1].astype(np.float32)
        r = pix[:, :, 2].astype(np.float32)
        return np.clip(0.299 * r + 0.587 * g + 0.114 * b, 0, 255).astype(np.uint8)
    if bpp == 24 and bpl >= w * 3:
        pix = arr[:, : w * 3].reshape(h, w, 3)
        return np.clip(
            0.114 * pix[:, :, 0] + 0.587 * pix[:, :, 1] + 0.299 * pix[:, :, 2],
            0,
            255,
        ).astype(np.uint8)
    return arr[:, :w].copy()


def learn_bug(frames: list[np.ndarray], stable_std: float = 7.0) -> tuple[np.ndarray, np.ndarray]:
    """Build a scorebug template from a few frames while the clock is ticking.

    Pixels that move (clock, score) are ignored. The bar, logos, and labels stay.
    """
    if len(frames) < 4:
        raise ValueError("Need a couple of seconds with the scoreboard on screen.")
    stack = np.stack([np.asarray(f, dtype=np.float32) for f in frames], axis=0)
    if stack.ndim != 3:
        raise ValueError("Bad frame shape.")
    std = stack.std(axis=0)
    mean = stack.mean(axis=0)
    mask = std <= stable_std
    # Ignore a flat black surround if the box is a little loose.
    mask &= mean > 8
    kept = int(mask.sum())
    if kept < 180 or float(mask.mean()) < 0.08:
        raise ValueError(
            "That spot is mostly moving picture, not a scoreboard."
        )
    if float(mean[mask].std()) < 6:
        raise ValueError("That spot is almost one flat color.")
    return mean.astype(np.float32), mask


def bug_similarity(frame: np.ndarray, template: np.ndarray, mask: np.ndarray) -> float:
    frame = np.asarray(frame)
    if frame.shape != template.shape or mask.shape != template.shape:
        return 0.0
    if int(mask.sum()) < 30:
        return 0.0
    a = frame.astype(np.float32)[mask]
    b = template.astype(np.float32)[mask]
    a = a - float(a.mean())
    b = b - float(b.mean())
    denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-6
    sim = float(np.dot(a, b) / denom)
    if sim < 0:
        return 0.0
    return sim


def to_square(gray: np.ndarray, n: int = 16) -> np.ndarray:
    gray = np.asarray(gray)
    if gray.ndim != 2 or gray.size == 0:
        return np.zeros((n, n), dtype=np.uint8)
    h, w = gray.shape
    ys = np.clip(np.linspace(0, h, n, endpoint=False).astype(np.int32), 0, max(h - 1, 0))
    xs = np.clip(np.linspace(0, w, n, endpoint=False).astype(np.int32), 0, max(w - 1, 0))
    return np.ascontiguousarray(gray[ys][:, xs])


def ahash(gray: np.ndarray) -> np.ndarray:
    """16×16 average hash, 256 bits. Stable when the same frame is resized."""
    img = to_square(gray, 16).astype(np.float32)
    return (img >= float(img.mean())).astype(np.uint8).ravel()


def clamp_region(region: dict) -> dict:
    def num(key: str, default: float, lo: float, hi: float) -> float:
        try:
            val = float(region.get(key, default))
        except (TypeError, ValueError):
            val = default
        return max(lo, min(hi, val))

    x = num("x", 0.33, 0.0, 0.95)
    y = num("y", 0.012, 0.0, 0.95)
    w = num("w", 0.34, 0.08, 1.0)
    h = num("h", 0.105, 0.04, 0.6)
    if x + w > 1:
        w = 1 - x
    if y + h > 1:
        h = 1 - y
    return {"x": round(x, 4), "y": round(y, 4), "w": round(w, 4), "h": round(h, 4)}


BUG_PRESETS = {
    "top-center": {"x": 0.33, "y": 0.012, "w": 0.34, "h": 0.105},
    "top-left": {"x": 0.015, "y": 0.015, "w": 0.30, "h": 0.11},
    "bottom-bar": {"x": 0.0, "y": 0.86, "w": 1.0, "h": 0.14},
}

# Search grabs are shrunk to this. A 5800-class desktop can afford a dense
# pass over the top and bottom bands; the GPU stays on the video decode.
FIND_W = 960


def _runs(flags: np.ndarray, max_gap: int) -> list[tuple[int, int]]:
    """Inclusive-start, exclusive-end runs. Gaps up to max_gap pixels are bridged."""
    idx = np.flatnonzero(np.asarray(flags, dtype=bool))
    if idx.size == 0:
        return []
    groups: list[tuple[int, int]] = []
    start = prev = int(idx[0])
    limit = max(0, int(max_gap)) + 1
    for raw in idx[1:]:
        i = int(raw)
        if i - prev <= limit:
            prev = i
            continue
        groups.append((start, prev + 1))
        start = prev = i
    groups.append((start, prev + 1))
    return groups


def _median_block_std(img: np.ndarray, block: int = 4) -> float:
    """Low when the graphic is flat color and type, high when it's a photograph."""
    img = np.asarray(img, dtype=np.float32)
    h, w = img.shape
    if h < block or w < block:
        return 99.0
    hh, ww = h // block, w // block
    cells = img[: hh * block, : ww * block].reshape(hh, block, ww, block)
    return float(np.median(cells.std(axis=(1, 3))))


def looks_like_scoreboard(gray: np.ndarray) -> bool:
    """The crop is still a scoreboard graphic, even if the score or clock changed.

    Template similarity dips every time the score changes. A commercial replaces
    this bar with a photograph or with the picture underneath it.
    """
    img = np.asarray(gray, dtype=np.float32)
    if img.ndim != 2 or img.size < 80:
        return False
    h, w = img.shape
    if h < 6 or w / float(h) < 2.2:
        return False
    contrast = float(img.std())
    if contrast < 18.0:
        return False
    bright = float((img >= 160).mean())
    dark = float((img <= 85).mean())
    if bright < 0.03 or dark < 0.08:
        return False
    # A photo or a piece of the ice is noisy inside every little block.
    if _median_block_std(img) > 16.0:
        return False
    return True


def _local_ink(gray: np.ndarray, rad: int = 4, delta: float = 14.0, floor: float = 70.0) -> np.ndarray:
    """Pixels brighter than the area around them. The Blue Note mark is an outline."""
    g = np.asarray(gray, dtype=np.float32)
    if g.ndim != 2 or g.size == 0:
        return np.zeros((1, 1), np.float32)
    height, width = g.shape
    integ = np.pad(g, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    yy = np.arange(height)[:, None]
    xx = np.arange(width)[None, :]
    y0 = np.maximum(yy - rad, 0)
    x0 = np.maximum(xx - rad, 0)
    y1 = np.minimum(yy + rad, height - 1) + 1
    x1 = np.minimum(xx + rad, width - 1) + 1
    area = (y1 - y0) * (x1 - x0)
    total = integ[y1, x1] - integ[y0, x1] - integ[y1, x0] + integ[y0, x0]
    mean = total / np.maximum(area, 1)
    return ((g > mean + delta) & (g > floor)).astype(np.float32)


def _ncc_max(img: np.ndarray, templ: np.ndarray, stride: int = 2) -> float:
    th, tw = templ.shape
    ih, iw = img.shape
    if ih < th or iw < tw or float(templ.sum()) < 8:
        return 0.0
    shape = (ih - th + 1, iw - tw + 1, th, tw)
    strides = img.strides + img.strides
    windows = np.lib.stride_tricks.as_strided(img, shape=shape, strides=strides)
    windows = np.ascontiguousarray(windows[::stride, ::stride])
    flat = windows.reshape(-1, th * tw)
    weights = templ.astype(np.float32).ravel()
    weights = weights - weights.mean()
    norm = float(np.linalg.norm(weights)) + 1e-6
    flat = flat - flat.mean(axis=1, keepdims=True)
    patch_norm = np.linalg.norm(flat, axis=1) + 1e-6
    return float(((flat @ weights) / (patch_norm * norm)).max())


_NOTE_LOGO: np.ndarray | None = None


def _note_logo_template() -> np.ndarray | None:
    global _NOTE_LOGO
    if _NOTE_LOGO is not None:
        return _NOTE_LOGO
    path = Path(__file__).with_name("note-logo.npz")
    if not path.exists():
        return None
    _NOTE_LOGO = np.load(path)["ink"].astype(np.float32)
    return _NOTE_LOGO


def note_logo_score(gray: np.ndarray) -> float:
    """How strongly the top-right crop matches the Blue Note+ mark. 0 if it is missing.

    The mark is checked at a few sizes. On some nights it is a little smaller
    than the one it was learned from.
    """
    templ = _note_logo_template()
    if templ is None or gray is None or np.asarray(gray).size < 80:
        return 0.0
    best = 0.0
    for width in (300, 315, 345, 380):
        small = downsample_gray(gray, width)
        ink = _local_ink(small)[::2, ::2]
        if ink.shape[0] < templ.shape[0] or ink.shape[1] < templ.shape[1]:
            continue
        best = max(best, _ncc_max(ink, templ, stride=2))
    return best


def has_ticking_clock(frames: list[np.ndarray]) -> bool:
    """True when a scoreboard bar has a small clock ticking in it.

    The bar can sit inside a taller picture. A still ad banner has no clock.
    """
    if len(frames) < 6:
        return False
    stack = np.stack([np.asarray(f, dtype=np.float32) for f in frames[-8:]], axis=0)
    if stack.ndim != 3 or min(stack.shape[1], stack.shape[2]) < 12:
        return False
    std = stack.std(axis=0)
    mean = stack.mean(axis=0)
    h, w = std.shape
    contrast = mean.std(axis=1)
    stable = (std <= 14.0).mean(axis=1)
    rows = (contrast >= 10.0) & (stable >= 0.45)
    best: tuple[int, int] | None = None
    start: int | None = None
    for i, on in enumerate(rows.tolist()):
        if on and start is None:
            start = i
        if (not on or i == h - 1) and start is not None:
            end = i if not on else i + 1
            if end - start >= 4 and (best is None or end - start > best[1] - best[0]):
                best = (start, end)
            start = None
    if best is None:
        return False
    y0, y1 = best
    band_std = std[y0:y1]
    band_mean = mean[y0:y1]
    bh, bw = band_std.shape
    if bw / float(bh) < 2.0:
        return False
    if float((band_std <= 14.0).mean()) < 0.55:
        return False
    tick = (band_std >= 10.0) & (band_mean > 15.0) & (band_mean < 250.0)
    x0, x1 = int(bw * 0.28), int(bw * 0.72)
    if x1 - x0 < 6:
        return False
    mid = tick[:, x0:x1]
    count = int(np.count_nonzero(mid))
    if count < 6:
        return False
    ys, xs = np.nonzero(mid)
    th = int(ys.max() - ys.min() + 1)
    tw = int(xs.max() - xs.min() + 1)
    if th < max(3, int(bh * 0.18)) or tw < 3:
        return False
    if tw > bw * 0.38 or tw > th * 2.8:
        return False
    if count / float(th * tw) < 0.15:
        return False
    return True


def _clock_compact(tick: np.ndarray) -> bool:
    """True when the changing pixels are one tight block (a clock), not speckle."""
    count = int(np.count_nonzero(tick))
    if count < 8:
        return False
    ys, xs = np.nonzero(tick)
    bh = int(ys.max() - ys.min() + 1)
    bw = int(xs.max() - xs.min() + 1)
    if bh < 2 or bw < 2:
        return False
    if count / float(bh * bw) < 0.28:
        return False
    if bw > max(12, int(tick.shape[1] * 0.45)):
        return False
    return True


def crop_fraction(gray: np.ndarray, region: dict) -> np.ndarray:
    region = clamp_region(region)
    h, w = gray.shape[:2]
    x = int(region["x"] * w)
    y = int(region["y"] * h)
    bw = max(2, int(round(region["w"] * w)))
    bh = max(2, int(round(region["h"] * h)))
    x = max(0, min(x, max(0, w - 2)))
    y = max(0, min(y, max(0, h - 2)))
    bw = max(2, min(bw, w - x))
    bh = max(2, min(bh, h - y))
    return np.ascontiguousarray(gray[y : y + bh, x : x + bw])


def _edge_bar(gray: np.ndarray) -> bool:
    """True when the top or bottom strip is a real graphic, not a black video plane."""
    gray = np.asarray(gray)
    if gray.ndim != 2 or gray.size == 0:
        return False
    h = gray.shape[0]
    strips = (gray[: max(8, int(h * 0.2))], gray[int(h * 0.8) :])
    for sl in strips:
        if sl.size == 0:
            continue
        if float(sl.mean()) >= 14.0 and float(sl.std()) >= 10.0:
            return True
    return False


def describe_scoreboard(region: dict) -> str:
    region = clamp_region(region)
    cy = region["y"] + region["h"] / 2
    if cy < 0.28:
        where = "at the top"
    elif cy > 0.68:
        where = "along the bottom"
    else:
        where = "on screen"
    return (
        f"Scoreboard locked {where}. When that bar leaves, Spotify takes over."
    )


def region_iou(a: dict, b: dict) -> float:
    ax0, ay0 = float(a["x"]), float(a["y"])
    ax1, ay1 = ax0 + float(a["w"]), ay0 + float(a["h"])
    bx0, by0 = float(b["x"]), float(b["y"])
    bx1, by1 = bx0 + float(b["w"]), by0 + float(b["h"])
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = float(a["w"]) * float(a["h"]) + float(b["w"]) * float(b["h"]) - inter
    if union <= 0:
        return 0.0
    return inter / union


def _score_bug_window(
    mean: np.ndarray,
    tick: np.ndarray,
    stable: np.ndarray,
    y0: int,
    x0: int,
    y1: int,
    x1: int,
    h: int,
    w: int,
) -> tuple[float, dict] | None:
    bh = y1 - y0
    bw = x1 - x0
    if bh < 4 or bw < 8:
        return None
    height_frac = bh / float(h)
    width_frac = bw / float(w)
    if width_frac < 0.18 or height_frac < 0.06 or height_frac > 0.18:
        return None
    if bw / float(bh) < 2.3:
        return None
    if float(stable[y0:y1, x0:x1].mean()) < 0.5:
        return None
    crop_mean = mean[y0:y1, x0:x1]
    contrast = float(crop_mean.std())
    if contrast < 16.0:
        return None
    flat = _median_block_std(crop_mean)
    if flat > 22.0:
        return None
    bright = float((crop_mean >= 165).mean())
    dark = float((crop_mean <= 80).mean())
    has_clock = _clock_compact(tick[y0:y1, x0:x1])
    if bright < 0.025 or dark < 0.08:
        if not (has_clock and contrast >= 26.0 and flat < 10.0):
            return None
    edge = min(y0, h - y1) / float(h)
    if edge > (0.16 if has_clock else 0.06):
        return None
    score = (min(contrast, 56.0) / 40.0) * (1.45 if has_clock else 0.7)
    score *= 0.55 + 0.45 * min(width_frac, 0.9)
    score *= max(0.15, 1.0 - flat / 20.0)
    cx = ((x0 + x1) / 2.0) / float(w)
    cy = ((y0 + y1) / 2.0) / float(h)
    # Blue Note+ is the dark bar across the top middle, clock in a circle.
    if cy < 0.18 and 0.30 <= cx <= 0.70:
        score *= 1.4
    if dark >= 0.2 and bright >= 0.04:
        score *= 1.12
    if score < 0.35:
        return None
    pad_x = max(1, int(round(w * 0.008)))
    pad_y = max(1, int(round(h * 0.006)))
    x0 = max(0, x0 - pad_x)
    x1 = min(w, x1 + pad_x)
    y0 = max(0, y0 - pad_y)
    y1 = min(h, y1 + pad_y)
    region = clamp_region(
        {
            "x": x0 / float(w),
            "y": y0 / float(h),
            "w": (x1 - x0) / float(w),
            "h": (y1 - y0) / float(h),
        }
    )
    return score, region


def _consider(
    best: tuple[float, dict] | None,
    scored: tuple[float, dict] | None,
) -> tuple[float, dict] | None:
    if scored is None:
        return best
    score, region = scored
    if best is None or score > best[0]:
        return score, region
    return best


def _scan_edges(
    mean: np.ndarray,
    tick: np.ndarray,
    stable: np.ndarray,
    h: int,
    w: int,
) -> tuple[float, dict] | None:
    """Slide a few bar shapes along the top and the bottom.

    The row-run pass misses a bar that only covers the middle of a busy row.
    This is the pass that locks the Blue Note+ graphic without a box from you.
    """
    best: tuple[float, dict] | None = None
    widths = (0.26, 0.36, 0.46, 0.62, 0.84)
    heights = (0.07, 0.09, 0.11, 0.14)
    bands = ((0.0, 0.16), (0.82, 0.98))
    for y_lo, y_hi in bands:
        y_a = int(h * y_lo)
        y_b = max(y_a + 4, int(h * y_hi))
        for hf in heights:
            bh = max(6, int(round(h * hf)))
            if y_a + bh > h:
                continue
            step_y = max(2, bh // 3)
            for y0 in range(y_a, max(y_a + 1, y_b - bh + 1), step_y):
                for wf in widths:
                    bw = max(12, int(round(w * wf)))
                    if bw >= w:
                        xs = (0,)
                    elif wf >= 0.6:
                        xs = (0, max(0, (w - bw) // 2), max(0, w - bw))
                    else:
                        cx = (w - bw) // 2
                        xs = tuple(
                            sorted(
                                {
                                    max(0, min(w - bw, cx + int(w * off)))
                                    for off in (-0.22, -0.08, 0.0, 0.08, 0.18)
                                }
                            )
                        )
                    for x0 in xs:
                        best = _consider(
                            best,
                            _score_bug_window(mean, tick, stable, y0, x0, y0 + bh, x0 + bw, h, w),
                        )
    return best


def find_scorebug(frames: list[np.ndarray]) -> tuple[dict, float] | None:
    """Find the scoreboard in a few frames of the whole picture.

    Returns the box as fractions of the frame, plus a confidence score.
    Nothing is returned for a frozen picture, a corner logo, or a photo banner.
    """
    if len(frames) < 6:
        return None
    stack = np.stack([np.asarray(f, dtype=np.float32) for f in frames], axis=0)
    if stack.ndim != 3:
        return None
    _n, h, w = stack.shape
    if h < 48 or w < 96:
        return None
    std = stack.std(axis=0)
    mean = stack.mean(axis=0)
    mid = max(1, stack.shape[0] // 2)
    held = np.abs(stack[:mid].mean(axis=0) - stack[mid:].mean(axis=0)) <= 28.0
    cy0, cy1 = int(h * 0.30), max(int(h * 0.70), int(h * 0.30) + 1)
    cx0, cx1 = int(w * 0.18), max(int(w * 0.82), int(w * 0.18) + 1)
    center = std[cy0:cy1, cx0:cx1]
    if center.size == 0:
        return None
    moving = float((center > 8.0).mean())
    center_black = float(np.median(center)) < 3.0 and moving < 0.08
    stable_cut = float(np.clip(float(np.median(center)) * 0.38, 5.0, 16.0))
    stable = (std <= stable_cut) & held & (mean > 12.0) & (mean < 248.0)
    tick = (std >= stable_cut * 2.2) & (std <= 95.0) & (mean > 14.0) & (mean < 250.0)
    row_flag = stable.mean(axis=1) >= 0.08
    best: tuple[float, dict] | None = None
    for y0, y1 in _runs(row_flag, 2):
        if y1 - y0 < max(6, int(h * 0.03)) or y1 - y0 > int(h * 0.20):
            continue
        cy = (y0 + y1) / 2.0
        if h * 0.28 < cy < h * 0.72:
            continue
        col_flag = stable[y0:y1].mean(axis=0) >= 0.42
        for x0, x1 in _runs(col_flag, max(8, int(w * 0.08))):
            best = _consider(best, _score_bug_window(mean, tick, stable, y0, x0, y1, x1, h, w))
    best = _consider(best, _scan_edges(mean, tick, stable, h, w))
    if best is None:
        return None
    ry0 = int(best[1]["y"] * h)
    rx0 = int(best[1]["x"] * w)
    ry1 = min(h, int((best[1]["y"] + best[1]["h"]) * h))
    rx1 = min(w, int((best[1]["x"] + best[1]["w"]) * w))
    # Ice that isn't in the grab (hardware video) is a flat black center.
    # Keep the bar when its clock is ticking. A frozen picture has no clock.
    if center_black and not _clock_compact(tick[ry0:ry1, rx0:rx1]):
        return None
    cy = float(best[1]["y"]) + float(best[1]["h"]) / 2.0
    if cy > 0.22:
        return None
    return best[1], best[0]


class X11Grabber:
    """Grab a screen rectangle via libX11. Mint's Cinnamon session is X11."""

    def __init__(self) -> None:
        self.error = ""
        self.dpy = None
        self.root = 0
        self.sw = 0
        self.sh = 0
        self.lib = None

    def open(self) -> bool:
        if os.environ.get("WAYLAND_DISPLAY") and not os.environ.get("DISPLAY"):
            self.error = "This is a Wayland session. Log into Cinnamon on X11 so the scoreboard can be seen."
            return False
        try:
            lib = ctypes.cdll.LoadLibrary("libX11.so.6")
        except OSError:
            self.error = "libX11 is missing, so the scoreboard can't be watched. Audio detection still runs."
            return False
        lib.XInitThreads.restype = ctypes.c_int
        lib.XInitThreads()
        lib.XOpenDisplay.restype = ctypes.c_void_p
        lib.XOpenDisplay.argtypes = [ctypes.c_char_p]
        display = os.environ.get("DISPLAY", ":0").encode()
        dpy = lib.XOpenDisplay(display)
        if not dpy:
            self.error = f"Couldn't open X display {display.decode()}."
            return False
        lib.XDefaultRootWindow.restype = ctypes.c_ulong
        lib.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
        lib.XDisplayWidth.restype = ctypes.c_int
        lib.XDisplayWidth.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.XDisplayHeight.restype = ctypes.c_int
        lib.XDisplayHeight.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.XGetImage.restype = ctypes.c_void_p
        lib.XGetImage.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_ulong,
            ctypes.c_int,
        ]
        lib.XAllPlanes.restype = ctypes.c_ulong
        lib.XFree.argtypes = [ctypes.c_void_p]
        lib.XFree.restype = ctypes.c_int
        self.lib = lib
        self.dpy = dpy
        self.root = lib.XDefaultRootWindow(dpy)
        self.sw = int(lib.XDisplayWidth(dpy, 0))
        self.sh = int(lib.XDisplayHeight(dpy, 0))
        return True

    def grab(self, x: int, y: int, w: int, h: int) -> np.ndarray | None:
        if not self.lib or not self.dpy:
            return None
        x = max(0, min(int(x), max(0, self.sw - 2)))
        y = max(0, min(int(y), max(0, self.sh - 2)))
        w = max(2, min(int(w), self.sw - x))
        h = max(2, min(int(h), self.sh - y))
        planes = self.lib.XAllPlanes()
        ptr = self.lib.XGetImage(self.dpy, self.root, x, y, w, h, planes, 2)
        if not ptr:
            return None
        img = ctypes.cast(ptr, ctypes.POINTER(_XImage)).contents
        try:
            nbytes = int(img.bytes_per_line) * int(img.height)
            if not img.data or nbytes <= 0:
                return None
            raw = ctypes.string_at(img.data, nbytes)
            gray = packed_to_gray(
                raw,
                int(img.width),
                int(img.height),
                int(img.bytes_per_line),
                int(img.red_mask),
                int(img.green_mask),
                int(img.blue_mask),
                int(img.bits_per_pixel),
            )
        finally:
            data = img.data
            if data:
                self.lib.XFree(data)
            self.lib.XFree(ptr)
        return gray


class _XImage(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_int),
        ("height", ctypes.c_int),
        ("xoffset", ctypes.c_int),
        ("format", ctypes.c_int),
        ("data", ctypes.c_void_p),
        ("byte_order", ctypes.c_int),
        ("bitmap_unit", ctypes.c_int),
        ("bitmap_bit_order", ctypes.c_int),
        ("bitmap_pad", ctypes.c_int),
        ("depth", ctypes.c_int),
        ("bytes_per_line", ctypes.c_int),
        ("bits_per_pixel", ctypes.c_int),
        ("red_mask", ctypes.c_ulong),
        ("green_mask", ctypes.c_ulong),
        ("blue_mask", ctypes.c_ulong),
        ("obdata", ctypes.c_void_p),
    ]


def brave_window_rect() -> tuple[int, int, int, int] | None:
    if not shutil.which("xdotool"):
        return None
    found: list[str] = []
    for query in (
        ["xdotool", "search", "--onlyvisible", "--class", "brave"],
        ["xdotool", "search", "--onlyvisible", "--class", "Brave-browser"],
    ):
        proc = subprocess.run(query, text=True, capture_output=True)
        if proc.returncode == 0:
            found.extend(line.strip() for line in proc.stdout.splitlines() if line.strip())
    best: tuple[int, int, int, int] | None = None
    best_area = 0
    seen: set[str] = set()
    for wid in found:
        if wid in seen:
            continue
        seen.add(wid)
        geo = subprocess.run(
            ["xdotool", "getwindowgeometry", "--shell", wid],
            text=True,
            capture_output=True,
        )
        if geo.returncode != 0:
            continue
        vals: dict[str, int] = {}
        for line in geo.stdout.splitlines():
            if "=" in line:
                key, val = line.split("=", 1)
                try:
                    vals[key] = int(val)
                except ValueError:
                    pass
        width = vals.get("WIDTH", 0)
        height = vals.get("HEIGHT", 0)
        area = width * height
        if area > best_area and width > 200 and height > 200:
            best_area = area
            best = (vals.get("X", 0), vals.get("Y", 0), width, height)
    return best


class ScorebugEye:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.lock = threading.Lock()
        self.template: np.ndarray | None = None
        self.mask: np.ndarray | None = None
        self.score: float | None = None
        self.preview: np.ndarray | None = None
        self.auto = bool(cfg.get("bug_auto", True))
        self.message = (
            "Looking for the scoreboard. Full-screen the game."
            if self.auto
            else "Picture ignored. Audio only, until you search again."
        )
        self.error = ""
        self.library: Library | None = None
        self.hashes: deque[tuple[float, np.ndarray]] = deque(maxlen=100)
        self.visual_name: str | None = None
        self.visual_dist: int | None = None
        self.visual_hot_flag = False
        self.capture_black = False
        self._visual_hits = 0
        self._black_hits = 0
        self._cal_event = threading.Event()
        self._muddle_since: float | None = None
        self._next_relock = 0.0
        self._next_refine = 0.0
        self._announced = False
        self._top_frames: deque[np.ndarray] = deque(maxlen=8)
        self._path = data_dir() / "scorebug.npz"
        self._load()
        self._announced = self.template is not None

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            blob = np.load(self._path)
            template = blob["template"].astype(np.float32)
            mask = blob["mask"].astype(bool)
            saved = {
                "x": float(blob["x"]),
                "y": float(blob["y"]),
                "w": float(blob["w"]),
                "h": float(blob["h"]),
            }
        except (OSError, KeyError, ValueError):
            return
        region = clamp_region(self.cfg.get("bug_region") or {})
        if saved["h"] < 0.06 or any(abs(region[k] - saved[k]) > 0.02 for k in ("x", "y", "w", "h")):
            # A box that short is only the top edge of the graphic, not the scoreboard.
            try:
                self._path.unlink()
            except OSError:
                pass
            return
        with self.lock:
            self.template = template
            self.mask = mask
            self.message = describe_scoreboard(saved)

    def _save(self, template: np.ndarray, mask: np.ndarray) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        region = clamp_region(self.cfg.get("bug_region") or {})
        np.savez(
            self._path,
            template=template,
            mask=mask.astype(np.uint8),
            x=region["x"],
            y=region["y"],
            w=region["w"],
            h=region["h"],
        )

    def request_calibrate(self) -> None:
        self._cal_event.set()

    def request_search(self) -> None:
        """Drop the lock and find the scoreboard again, wherever it sits."""
        self._cal_event.clear()
        self.auto = True
        self.cfg["bug_auto"] = True
        save_config(self.cfg)
        with self.lock:
            self.template = None
            self.mask = None
            self.score = None
            self.message = "Looking for the scoreboard. Full-screen the game."
        if self._path.exists():
            try:
                self._path.unlink()
            except OSError:
                pass

    def clear(self) -> None:
        self.auto = False
        self.cfg["bug_auto"] = False
        save_config(self.cfg)
        self._cal_event.clear()
        with self.lock:
            self.template = None
            self.mask = None
            self.score = None
            self.message = "Ignoring the picture. Audio only, until you hit Search again."
        if self._path.exists():
            try:
                self._path.unlink()
            except OSError:
                pass

    def current_score(self) -> float | None:
        with self.lock:
            if self.template is None or self.score is None:
                return None
            # One dark frame used to hide the bar and let a bad spot match win.
            # Keep the last reading until the picture has been black for a bit.
            if self.capture_black and self._black_hits >= 16:
                return None
            return self.score

    def snapshot_bits(self) -> dict:
        with self.lock:
            preview = None
            if self.preview is not None:
                preview = {
                    "w": int(self.preview.shape[1]),
                    "h": int(self.preview.shape[0]),
                    "gray": base64.b64encode(self.preview.tobytes()).decode(),
                }
            return {
                "bug_ready": self.template is not None,
                "bug_message": self.message,
                "bug_error": self.error,
                "bug_region": clamp_region(self.cfg.get("bug_region") or {}),
                "bug_auto": self.auto,
                "visual_name": self.visual_name,
                "visual_dist": self.visual_dist,
                "visual_hot": self.visual_hot_flag,
                "capture_black": self.capture_black,
                "preview": preview,
            }

    def visual_hot(self) -> tuple[bool, str | None]:
        with self.lock:
            return self.visual_hot_flag, self.visual_name

    def recent_hashes(self, seconds: float) -> list[np.ndarray]:
        cutoff = time.monotonic() - seconds
        with self.lock:
            return [h.copy() for t, h in self.hashes if t >= cutoff]

    def set_region(self, region: dict) -> None:
        self.cfg["bug_region"] = clamp_region(region)
        save_config(self.cfg)
        with self.lock:
            self.template = None
            self.mask = None
            self.score = None
            self.message = "Locking the scoreboard in that part of the picture."
        if self._path.exists():
            try:
                self._path.unlink()
            except OSError:
                pass
        self._cal_event.set()

    def _window_rect(self, grabber: X11Grabber) -> tuple[int, int, int, int]:
        window = brave_window_rect()
        if window:
            return window
        return 0, 0, grabber.sw, grabber.sh

    def _bug_crop(self, full: np.ndarray) -> np.ndarray:
        region = clamp_region(self.cfg.get("bug_region") or {})
        h, w = full.shape
        x = int(region["x"] * w)
        y = int(region["y"] * h)
        bw = max(8, int(region["w"] * w))
        bh = max(8, int(region["h"] * h))
        x = max(0, min(x, w - 2))
        y = max(0, min(y, h - 2))
        bw = max(2, min(bw, w - x))
        bh = max(2, min(bh, h - y))
        aspect = region["h"] / max(region["w"], 0.01)
        small = downsample_gray(full[y : y + bh, x : x + bw], 180, aspect)
        with self.lock:
            template = self.template
        if template is not None and small.shape != template.shape:
            th, tw = template.shape
            ys = np.clip(np.linspace(0, small.shape[0], th, endpoint=False).astype(np.int32), 0, small.shape[0] - 1)
            xs = np.clip(np.linspace(0, small.shape[1], tw, endpoint=False).astype(np.int32), 0, small.shape[1] - 1)
            small = np.ascontiguousarray(small[ys][:, xs])
        return small

    def _observe(self, small: np.ndarray | None) -> None:
        if small is None:
            return
        with self.lock:
            self.preview = small
            if self.template is not None and self.mask is not None and small.shape == self.template.shape:
                self.score = bug_similarity(small, self.template, self.mask)
            elif self.template is not None:
                self.score = 0.0

    def _observe_hash(self, digest: np.ndarray) -> None:
        now = time.monotonic()
        dist: int | None = None
        name: str | None = None
        library = self.library
        if library is not None:
            dist, name = library.match_visual(digest, int(self.cfg.get("visual_max_distance", 36)))
        need = max(2, int(round(float(self.cfg.get("visual_seconds", 1.1)) / 0.45)))
        with self.lock:
            self.hashes.append((now, digest.copy()))
            self.visual_dist = dist
            if name:
                self._visual_hits += 1
                self.visual_name = name
            else:
                self._visual_hits = 0
            self.visual_hot_flag = self._visual_hits >= need

    def _rect(self, grabber: X11Grabber) -> tuple[int, int, int, int]:
        window = brave_window_rect()
        if window:
            ox, oy, ww, wh = window
        else:
            ox, oy, ww, wh = 0, 0, grabber.sw, grabber.sh
        region = clamp_region(self.cfg.get("bug_region") or {})
        x = int(ox + region["x"] * ww)
        y = int(oy + region["y"] * wh)
        w = max(8, int(region["w"] * ww))
        h = max(8, int(region["h"] * wh))
        return x, y, w, h

    def _grab_window(self, grabber: X11Grabber) -> np.ndarray | None:
        ox, oy, ww, wh = self._window_rect(grabber)
        gray = grabber.grab(ox, oy, ww, wh)
        if gray is None:
            return None
        return downsample_gray(gray, FIND_W)

    def _grab_small(self, grabber: X11Grabber) -> np.ndarray | None:
        x, y, w, h = self._rect(grabber)
        gray = grabber.grab(x, y, w, h)
        if gray is None:
            return None
        return downsample_gray(gray)


    def _grab_top(self, grabber: X11Grabber) -> np.ndarray | None:
        """The top of the picture, where the game clock sits even if the saved box is stale."""
        ox, oy, ww, wh = self._window_rect(grabber)
        th = max(24, int(wh * 0.42))
        gray = grabber.grab(ox, oy, ww, th)
        if gray is None:
            return None
        return downsample_gray(gray, 320)

    def _grab_logo(self, grabber: X11Grabber) -> np.ndarray | None:
        """Top-right corner, where the Blue Note+ mark sits during the game."""
        ox, oy, ww, wh = self._window_rect(grabber)
        x = ox + int(ww * 0.80)
        w = max(24, int(ww * 0.19))
        h = max(24, int(wh * 0.28))
        gray = grabber.grab(x, oy, w, h)
        if gray is None or float(gray.mean()) < 4.0:
            return None
        return gray

    def _logo_on(self, grabber: X11Grabber) -> bool:
        try:
            crop = self._grab_logo(grabber)
        except Exception:  # noqa: BLE001
            return False
        if crop is None:
            return False
        return note_logo_score(crop) >= 0.46

    def _for_template(self, small: np.ndarray) -> np.ndarray:
        """Match grabs against the learned graphic even if the window was resized."""
        with self.lock:
            template = self.template
        if template is None or small.shape == template.shape:
            return small
        th, tw = template.shape
        if th < 2 or tw < 2 or small.shape[0] < 2 or small.shape[1] < 2:
            return small
        ys = np.clip(np.linspace(0, small.shape[0], th, endpoint=False).astype(np.int32), 0, small.shape[0] - 1)
        xs = np.clip(np.linspace(0, small.shape[1], tw, endpoint=False).astype(np.int32), 0, small.shape[1] - 1)
        return np.ascontiguousarray(small[ys][:, xs])

    def _program_hash(self, grabber: X11Grabber) -> np.ndarray | None:
        """Hash the middle of the picture, where a spot replaces the ice.

        Hardware overlays come back black. Those frames are ignored so a black
        grab is never mistaken for the scorebug leaving or for a saved ad.
        """
        window = brave_window_rect()
        if window:
            ox, oy, ww, wh = window
        else:
            ox, oy, ww, wh = 0, 0, grabber.sw, grabber.sh
        mx = int(ww * 0.18)
        my = int(wh * 0.16)
        mw = max(32, int(ww * 0.64))
        mh = max(32, int(wh * 0.62))
        gray = grabber.grab(ox + mx, oy + my, mw, mh)
        if gray is None or float(gray.mean()) < 8.0:
            return None
        return ahash(gray)

    def _note_black(self, black: bool) -> None:
        with self.lock:
            if black:
                self._black_hits += 1
                self.capture_black = self._black_hits >= 8
                if self._black_hits == 12:
                    self.message = (
                        "The grab is black, so the scoreboard can't be seen. "
                        "Turn off hardware acceleration in Brave. Audio still works without the picture."
                    )
            else:
                self._black_hits = 0
                self.capture_black = False
                if str(self.message).startswith("The grab is black"):
                    self.message = "Scoreboard is on screen."

    def loop(self, stop: threading.Event) -> None:
        grabber = X11Grabber()
        if not grabber.open():
            self.error = grabber.error
            self.message = grabber.error
            return
        self.error = ""
        if not shutil.which("xdotool"):
            self.message = (self.message + " Install xdotool so the box follows the Brave window.").strip()
        while not stop.is_set():
            if self._cal_event.is_set():
                self._cal_event.clear()
                self._calibrate(grabber)
                continue
            with self.lock:
                has_template = self.template is not None
                auto = self.auto
            logo_on = self._logo_on(grabber)
            if not has_template and auto:
                if logo_on:
                    with self.lock:
                        self.score = 0.9
                        self.message = "Blue Note logo is on screen."
                    time.sleep(0.35)
                    continue
                self._search(grabber, stop)
                continue
            try:
                small = self._grab_small(grabber)
            except Exception as exc:  # noqa: BLE001 — keep the audio path alive
                self.error = str(exc)
                time.sleep(0.8)
                continue
            if small is None and not logo_on:
                time.sleep(0.4)
                continue
            if small is None:
                with self.lock:
                    self.score = 0.9
                    self.message = "Blue Note logo is on screen."
                time.sleep(0.35)
                continue
            black = float(small.mean()) < 8.0
            self._note_black(black)
            if black and logo_on:
                with self.lock:
                    self.score = 0.9
                    self.message = "Blue Note logo is on screen."
                time.sleep(0.35)
                continue
            if black:
                time.sleep(0.4)
                continue
            fitted = self._for_template(small)
            top = None
            try:
                top = self._grab_top(grabber)
            except Exception:  # noqa: BLE001
                top = None
            if top is not None:
                self._top_frames.append(top)
            clock = has_ticking_clock(list(self._top_frames))
            with self.lock:
                self.preview = fitted
                raw = 0.0
                if self.template is not None and self.mask is not None and fitted.shape == self.template.shape:
                    raw = bug_similarity(fitted, self.template, self.mask)
                self.score = raw
                if clock or logo_on:
                    self.score = max(self.score, 0.9 if logo_on else 0.8)
                    if logo_on:
                        self.message = "Blue Note logo is on screen."
            try:
                digest = self._program_hash(grabber)
            except Exception:  # noqa: BLE001
                digest = None
            if digest is not None:
                self._observe_hash(digest)
            now = time.monotonic()
            with self.lock:
                score = self.score
            if auto and raw >= 0.9 and now >= self._next_refine:
                self._refine(fitted)
                self._next_refine = now + 6.0
                self._muddle_since = None
            elif auto and 0.28 <= raw < 0.62 and not logo_on:
                # The box is on something, but it isn't the graphic we learned.
                # Look again. A commercial drops the score near zero and is left alone.
                if self._muddle_since is None:
                    self._muddle_since = now
                elif now - self._muddle_since > 7.0 and now >= self._next_relock:
                    self._next_relock = now + 20.0
                    self._muddle_since = None
                    self._search(grabber, stop, keep_on_fail=True)
            else:
                self._muddle_since = None
            time.sleep(0.35)

    def _search(self, grabber: X11Grabber, stop: threading.Event, keep_on_fail: bool = False) -> None:
        first = self._collect_window(grabber, stop)
        if first is None:
            return
        found = find_scorebug(first)
        if not found:
            if not keep_on_fail:
                self.message = "Still looking for the scoreboard. Leave the game full screen."
            return
        region, score = found
        # A second look, so a lower-third that flashes up for one shot doesn't stick.
        second = self._collect_window(grabber, stop)
        if second is None:
            return
        again = find_scorebug(second)
        if again is None or region_iou(region, again[0]) < 0.4:
            if not keep_on_fail:
                self.message = "Still looking for the scoreboard. Leave the game full screen."
            return
        region2, score2 = again
        if not self.auto or self._cal_event.is_set():
            return
        chosen = region2 if score2 >= score else region
        old = clamp_region(self.cfg.get("bug_region") or {})
        with self.lock:
            had = self.template is not None
        if had and region_iou(old, chosen) < 0.25:
            cy = float(chosen["y"]) + float(chosen["h"]) / 2.0
            if not (cy < 0.2 or cy > 0.75) or max(score, score2) < 0.55:
                return
        self.cfg["bug_region"] = clamp_region(chosen)
        if not self._calibrate(grabber, quiet=True):
            self.cfg["bug_region"] = old
            if not keep_on_fail:
                self.message = "Still looking for the scoreboard. The graphic isn't steady yet."
            return
        save_config(self.cfg)
        if not had:
            self._announced = True
            notify(
                "Scoreboard found",
                "When it leaves, Spotify can take the receiver.",
                bool(self.cfg.get("notify", True)),
            )

    def _refine(self, frame: np.ndarray) -> None:
        """Nudge the learned graphic toward the live one. The clock stays masked out."""
        with self.lock:
            if self.template is None or self.mask is None or frame.shape != self.template.shape:
                return
            live = frame.astype(np.float32)
            upd = self.mask & (np.abs(live - self.template) < 26.0)
            if int(upd.sum()) < 80:
                return
            self.template = self.template.copy()
            self.template[upd] = 0.88 * self.template[upd] + 0.12 * live[upd]

    def _collect_window(self, grabber: X11Grabber, stop: threading.Event) -> list[np.ndarray] | None:
        frames: list[np.ndarray] = []
        tries = 0
        while len(frames) < 8 and tries < 14 and not stop.is_set():
            if self._cal_event.is_set() or not self.auto:
                return None
            tries += 1
            try:
                gray = self._grab_window(grabber)
            except Exception as exc:  # noqa: BLE001
                self.error = str(exc)
                time.sleep(0.5)
                continue
            if gray is None:
                time.sleep(0.3)
                continue
            black = float(gray.mean()) < 8.0 and not _edge_bar(gray)
            self._note_black(black)
            if black:
                time.sleep(0.35)
                continue
            frames.append(gray)
            with self.lock:
                self.preview = downsample_gray(gray, 180)
            try:
                digest = self._program_hash(grabber)
            except Exception:  # noqa: BLE001
                digest = None
            if digest is not None:
                self._observe_hash(digest)
            time.sleep(0.28)
        if self._cal_event.is_set() or not self.auto or len(frames) < 6:
            return None
        return frames

    def _calibrate(self, grabber: X11Grabber, quiet: bool = False) -> bool:
        frames: list[np.ndarray] = []
        for _ in range(8):
            if self._cal_event.is_set() and quiet:
                return False
            small = self._grab_small(grabber)
            if small is not None and float(small.mean()) >= 8.0:
                frames.append(small)
                with self.lock:
                    self.preview = small
            time.sleep(0.22)
        try:
            template, mask = learn_bug(frames, stable_std=11.0)
        except ValueError as exc:
            if not quiet:
                self.message = str(exc)
            return False
        if quiet and (not self.auto or self._cal_event.is_set()):
            return False
        with self.lock:
            self.template = template
            self.mask = mask
            self.score = 1.0
            self.message = describe_scoreboard(clamp_region(self.cfg.get("bug_region") or {}))
        self._save(template, mask)
        return True


class Spotter:
    """Switch on the top scoreboard, not on audio.

    Once the bar has been seen, the game keeps the receiver while it is up.
    After it has been missing for a few seconds, mode becomes ``break``.
    Saved-spot fingerprints, silence, and ``catch_intermission`` are ignored.
    """

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.mode = "game"
        self.reason = "warmup"
        self.mode_since = time.monotonic()
        self.ad_hits = 0
        self.silent_for = 0.0
        self.game_for = 0.0
        self.break_for = 0.0
        self.bug_gone = 0.0
        self.bug_back = 0.0
        self.hockey_for = 0.0
        self.matched_for = 0.0
        self._bar_up = False
        self._bar_seen = 0.0
        self._bar_miss = 0.0
        self._ever_seen = False
        self.drop_slug: str | None = None
        self.skip_learn = False
        self.bug_score: float | None = None
        self.top_score = 0.0
        self.top_name: str | None = None
        self.rms = 0.0
        self.crest = 1.0
        self.forced: str | None = None
        self._recent_rms: deque[float] = deque(maxlen=12)
        self._hop_sec = HOP / SR

    def set_forced(self, mode: str | None) -> None:
        self.forced = mode
        if mode in ("game", "break"):
            self._enter(mode, "manual")

    def _enter(self, mode: str, reason: str) -> bool:
        if self.mode == mode and self.reason == reason:
            return False
        changed = self.mode != mode
        self.mode = mode
        self.reason = reason
        self.mode_since = time.monotonic()
        self.game_for = 0.0
        self.break_for = 0.0
        self.ad_hits = 0
        self.bug_gone = 0.0
        self.bug_back = 0.0
        self.hockey_for = 0.0
        self.matched_for = 0.0
        if mode == "break":
            self.skip_learn = False
        if mode == "game":
            self.silent_for = 0.0
        return changed

    def step(
        self,
        rms: float,
        crest: float,
        zcr: float,
        live_mels: np.ndarray,
        ads: list[dict],
        dt: float | None = None,
        bug: float | None = None,
        visual: bool = False,
        visual_name: str | None = None,
    ) -> bool:
        """Game when the top scoreboard is on screen. Spotify when it is not."""
        del crest, zcr, live_mels, ads, visual, visual_name
        dt = self._hop_sec if dt is None else dt
        self.rms = rms
        self.bug_score = None if bug is None else float(bug)
        hold_thr = float(self.cfg.get("bug_hold_threshold", 0.62))
        shown = bug is not None and float(bug) >= hold_thr
        if shown:
            self._bar_seen += dt
            self._bar_miss = 0.0
            if self._bar_seen >= 0.4:
                self._bar_up = True
                self._ever_seen = True
        else:
            self._bar_seen = 0.0
            self._bar_miss += dt
            if self._bar_up and self._bar_miss >= 2.5:
                self._bar_up = False
        bar_up = self._bar_up

        if self.forced in ("game", "break"):
            return False

        # Don't switch until the top bar has locked once.
        if not self._ever_seen:
            if self.reason == "warmup":
                return False
            self.reason = "game"
            return False

        if bar_up:
            if self.mode != "game":
                return self._enter("game", "game")
            self.reason = "game"
            return False

        if self.mode != "break":
            return self._enter("break", "no-bug")
        self.reason = "no-bug"
        return False

    def status(self) -> dict:
        return {
            "mode": self.mode,
            "reason": self.reason,
            "seconds": round(time.monotonic() - self.mode_since, 1),
            "score": round(self.top_score, 3),
            "match": self.top_name,
            "rms": round(self.rms, 5),
            "crest": round(self.crest, 2),
            "forced": self.forced,
            "bug": None if self.bug_score is None else round(self.bug_score, 3),
        }


def sh(args: list[str], check: bool = True, timeout: float = 8.0) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(args, text=True, capture_output=True, timeout=timeout)
    if check and proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"{' '.join(args)} failed: {msg}")
    return proc


def have_pactl() -> bool:
    return shutil.which("pactl") is not None


def list_sinks() -> list[dict]:
    proc = sh(["pactl", "list", "short", "sinks"], check=False)
    sinks = []
    for line in proc.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            sinks.append({"id": parts[0], "name": parts[1], "desc": parts[-1] if parts else ""})
    return sinks


def choose_spdif(cfg: dict) -> str:
    sinks = list_sinks()
    wanted = cfg.get("spdif_sink") or "auto"
    names = [s["name"] for s in sinks]
    if wanted and wanted != "auto":
        if wanted not in names:
            raise RuntimeError(
                f"Configured SPDIF sink {wanted!r} is not present.\n"
                + "\n".join(f"  {n}" for n in names)
            )
        return wanted
    for token in ("iec958", "spdif", "digital"):
        for name in names:
            if token in name.lower() and SINK_NAME not in name:
                return name
    others = [n for n in names if SINK_NAME not in n and "hdmi" not in n.lower()]
    if len(others) == 1:
        return others[0]
    raise RuntimeError(
        "Couldn't tell which sink is SPDIF. Plug the receiver in, then set spdif_sink in\n"
        f"{config_path()}\n"
        "Available sinks:\n" + "\n".join(f"  {n}" for n in names)
    )


def parse_sink_inputs(text: str) -> list[dict]:
    items: list[dict] = []
    cur: dict | None = None
    for line in text.splitlines():
        if line.startswith("Sink Input #"):
            if cur:
                items.append(cur)
            cur = {"index": line.split("#", 1)[1].strip(), "props": {}, "attrs": {}}
            continue
        if cur is None:
            continue
        if line.startswith("\t\t") and " = " in line:
            k, v = line.strip().split(" = ", 1)
            cur["props"][k] = v.strip().strip('"')
        elif line.startswith("\t") and ": " in line and not line.startswith("\t\t"):
            k, v = line.strip().split(": ", 1)
            cur["attrs"][k] = v.strip()
    if cur:
        items.append(cur)
    return items


def list_sink_inputs() -> list[dict]:
    proc = sh(["pactl", "list", "sink-inputs"], check=False)
    return parse_sink_inputs(proc.stdout)


class Router:
    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.spdif = ""
        self.null_mod: str | None = None
        self.loop_mod: str | None = None
        self.muted = False
        self.ready = False
        self.error = ""

    def start(self) -> None:
        if not have_pactl():
            raise RuntimeError("pactl is missing. Install it with: sudo apt install pulseaudio-utils")
        self.spdif = choose_spdif(self.cfg)
        self.cfg["spdif_sink"] = self.spdif
        save_config(self.cfg)
        self._ensure_modules()
        self.sweep()
        self.ready = True

    def _ensure_modules(self) -> None:
        sinks = {s["name"]: s for s in list_sinks()}
        mods = sh(["pactl", "list", "short", "modules"], check=False).stdout.splitlines()
        if SINK_NAME not in sinks:
            proc = sh(
                [
                    "pactl",
                    "load-module",
                    "module-null-sink",
                    f"sink_name={SINK_NAME}",
                    "sink_properties=device.description=BlueLineGame",
                    "rate=48000",
                    "channels=2",
                ]
            )
            self.null_mod = proc.stdout.strip()
        loop_arg = f"source={SINK_NAME}.monitor"
        existing = [line for line in mods if "module-loopback" in line and loop_arg in line and self.spdif in line]
        if existing:
            self.loop_mod = existing[0].split("\t", 1)[0]
        else:
            # Drop a stale loopback that points this tap at the wrong device.
            for line in mods:
                if "module-loopback" in line and loop_arg in line:
                    stale = line.split("\t", 1)[0]
                    sh(["pactl", "unload-module", stale], check=False)
            proc = sh(
                [
                    "pactl",
                    "load-module",
                    "module-loopback",
                    loop_arg,
                    f"sink={self.spdif}",
                    f"latency_msec={int(self.cfg['latency_msec'])}",
                    "source_dont_move=true",
                    "sink_dont_move=true",
                    "channels=2",
                ]
            )
            self.loop_mod = proc.stdout.strip()

    def _loopback_input(self) -> dict | None:
        if not self.loop_mod:
            return None
        for item in list_sink_inputs():
            if item["attrs"].get("Owner Module") == str(self.loop_mod):
                return item
        return None

    def set_game_audible(self, audible: bool) -> None:
        item = self._loopback_input()
        if not item:
            return
        sh(["pactl", "set-sink-input-mute", item["index"], "0" if audible else "1"], check=False)
        self.muted = not audible

    def _is_target_app(self, item: dict) -> bool:
        blob = " ".join(
            [
                item["props"].get("application.name", ""),
                item["props"].get("application.process.binary", ""),
                item["props"].get("application.process.name", ""),
                item["props"].get("application.id", ""),
            ]
        ).lower()
        if "spotify" in blob:
            return False
        apps = self.cfg.get("apps") or ["brave"]
        return any(a.lower() in blob for a in apps)

    def sweep(self) -> int:
        moved = 0
        if not self.ready and not self.spdif:
            return 0
        for item in list_sink_inputs():
            if not self._is_target_app(item):
                continue
            sink = item["attrs"].get("Sink", "")
            # Sink line is sometimes "3 <blue_line_game>" or a name.
            if SINK_NAME in sink:
                continue
            sh(["pactl", "move-sink-input", item["index"], SINK_NAME], check=False)
            moved += 1
        self._park_spotify()
        return moved

    def _park_spotify(self) -> None:
        """Keep Spotify on the receiver. Never let it fall into the game tap.

        HDMI is the picture. If Spotify landed there, commercials would play
        through the TV instead of SPDIF.
        """
        if not self.spdif:
            return
        for item in list_sink_inputs():
            blob = " ".join(
                [
                    item["props"].get("application.name", ""),
                    item["props"].get("application.process.binary", ""),
                    item["props"].get("application.process.name", ""),
                ]
            ).lower()
            if "spotify" not in blob:
                continue
            sink = item["attrs"].get("Sink", "")
            low = sink.lower()
            if self.spdif in sink:
                continue
            if SINK_NAME in sink or "hdmi" in low:
                sh(["pactl", "move-sink-input", item["index"], self.spdif], check=False)

    def restore(self) -> None:
        if not have_pactl():
            return
        try:
            if not self.spdif:
                sinks = list_sinks()
                for s in sinks:
                    if "iec958" in s["name"] or "spdif" in s["name"].lower():
                        self.spdif = s["name"]
                        break
            self.set_game_audible(True)
            if self.spdif:
                for item in list_sink_inputs():
                    sink = item["attrs"].get("Sink", "")
                    if SINK_NAME in sink or (self._is_target_app(item) and SINK_NAME in sink):
                        sh(["pactl", "move-sink-input", item["index"], self.spdif], check=False)
            mods = sh(["pactl", "list", "short", "modules"], check=False).stdout.splitlines()
            ids = []
            for line in mods:
                if "module-loopback" in line and f"source={SINK_NAME}.monitor" in line:
                    ids.append(line.split("\t", 1)[0])
                elif "module-null-sink" in line and f"sink_name={SINK_NAME}" in line:
                    ids.append(line.split("\t", 1)[0])
            for mod in ids:
                sh(["pactl", "unload-module", mod], check=False)
        except (RuntimeError, subprocess.TimeoutExpired, OSError):
            pass
        self.ready = False


class Spotify:
    def __init__(self, player: str) -> None:
        self.player = player
        self.available: bool | None = None
        self.warned = False

    def _playerctl(self, action: str) -> bool:
        if not shutil.which("playerctl"):
            return False
        names = [self.player]
        listed = subprocess.run(["playerctl", "-l"], text=True, capture_output=True)
        if listed.returncode == 0:
            for line in listed.stdout.splitlines():
                if "spotify" in line.lower() and line not in names:
                    names.append(line.strip())
        for name in names:
            proc = subprocess.run(
                ["playerctl", "-p", name, action], text=True, capture_output=True
            )
            if proc.returncode == 0:
                self.player = name
                self.available = True
                return True
        return False

    def _dbus(self, method: str) -> bool:
        if not shutil.which("dbus-send"):
            return False
        proc = subprocess.run(
            [
                "dbus-send",
                "--print-reply",
                "--dest=org.mpris.MediaPlayer2.spotify",
                "/org/mpris/MediaPlayer2",
                f"org.mpris.MediaPlayer2.Player.{method}",
            ],
            text=True,
            capture_output=True,
        )
        if proc.returncode == 0:
            self.available = True
            return True
        return False

    def play(self) -> bool:
        ok = self._playerctl("play") or self._dbus("Play")
        self.available = ok
        return ok

    def pause(self) -> bool:
        ok = self._playerctl("pause") or self._dbus("Pause")
        if ok:
            self.available = True
        return ok


def notify(title: str, body: str, enabled: bool = True) -> None:
    # Cinnamon plays a sound for every toast. Switching was dinging over the game.
    return


class Engine:
    def __init__(
        self,
        cfg: dict,
        library: Library,
        router: Router,
        spotify: Spotify,
        eye: ScorebugEye | None = None,
    ) -> None:
        self.cfg = cfg
        self.library = library
        self.router = router
        self.spotify = spotify
        self.eye = eye
        self.spotter = Spotter(cfg)
        self.ring = Ring(90)
        self.stream = StreamMel()
        self.mels: deque[np.ndarray] = deque(maxlen=int(8 * SR / HOP))
        self.lock = threading.Lock()
        self.log: deque[str] = deque(maxlen=40)
        self.running = True
        self._carry_rms: deque[tuple[float, float, float]] = deque(maxlen=4)
        self._hop_budget = 0
        self._break_chunks: list[np.ndarray] = []
        self._break_n = 0
        self._break_reason = ""
        self._break_cap = int(75 * SR)

    def note(self, text: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        line = f"{stamp}  {text}"
        self.log.append(line)
        print(line, flush=True)

    def ingest(self, pcm: np.ndarray) -> None:
        pcm = np.asarray(pcm, dtype=np.float32).reshape(-1)
        if pcm.size == 0:
            return
        self.ring.write(pcm)
        if self.spotter.mode == "break":
            self._append_break(pcm)
        frames = self.stream.push(pcm)
        rms, crest, zcr = frame_stats(pcm)
        self._carry_rms.append((rms, crest, zcr))
        if not frames:
            return
        for mel in frames:
            self.mels.append(mel)
        # Decide a few times a second, not on every hop, so one lucky frame can't flip us.
        self._hop_budget += len(frames)
        if self._hop_budget < 4:
            return
        hops = self._hop_budget
        self._hop_budget = 0
        avg_rms = float(np.mean([c[0] for c in self._carry_rms]))
        avg_crest = float(np.mean([c[1] for c in self._carry_rms]))
        avg_zcr = float(np.mean([c[2] for c in self._carry_rms]))
        live = np.stack(list(self.mels)) if self.mels else np.zeros((0, N_MELS), np.float32)
        bug = None
        visual = False
        visual_name = None
        if self.eye is not None:
            bug = self.eye.current_score()
            visual, visual_name = self.eye.visual_hot()
        with self.lock:
            changed = self.spotter.step(
                avg_rms,
                avg_crest,
                avg_zcr,
                live,
                self.library.snapshot(),
                dt=hops * HOP / SR,
                bug=bug,
                visual=visual,
                visual_name=visual_name,
            )
            mode = self.spotter.mode
            reason = self.spotter.reason
            match = self.spotter.top_name
            score = self.spotter.top_score
            drop = self.spotter.drop_slug
            self.spotter.drop_slug = None
        if drop:
            if self.library.forget(drop):
                self.note(f"Forgot a saved spot ({drop}). It was matching the game while the scoreboard was up.")
        if mode == "break":
            if changed:
                self._break_chunks = []
                self._break_n = 0
                self._append_break(pcm)
            self._break_reason = reason
        elif changed:
            self._learn_break()
        if changed:
            self.apply(mode, reason, match, score)

    def _append_break(self, pcm: np.ndarray) -> None:
        if self._break_n >= self._break_cap or pcm.size == 0:
            return
        room = self._break_cap - self._break_n
        take = pcm if pcm.size <= room else pcm[:room]
        self._break_chunks.append(np.asarray(take, dtype=np.float32).copy())
        self._break_n += int(take.size)

    def _learn_break(self) -> None:
        chunks = self._break_chunks
        reason = self._break_reason
        self._break_chunks = []
        self._break_n = 0
        self._break_reason = ""
        skip = self.spotter.skip_learn
        self.spotter.skip_learn = False
        if skip or reason in ("intermission", "manual") or not chunks:
            return
        if len(self.library.list_public()) >= 30:
            return
        raw = np.concatenate(chunks)
        drop = float(self.cfg.get("return_seconds", 2.2)) + 0.8
        try:
            clip = spot_worth_learning(
                raw,
                self.library.snapshot(),
                float(self.cfg["match_threshold"]),
                float(self.cfg["silence_rms"]),
                drop,
            )
        except (ValueError, TypeError):
            return
        if clip is None:
            return
        frames = self.eye.recent_hashes(min(40.0, raw.size / float(SR))) if self.eye is not None else None
        try:
            meta = self.library.add(f"Spot {len(self.library.list_public()) + 1}", clip, frames)
        except (ValueError, OSError):
            return
        self.note(
            f"Saved “{meta['name']}” ({meta['seconds']}s). The automatic switch still follows the scoreboard."
        )

    def apply(self, mode: str, reason: str, match: str | None, score: float) -> None:
        if mode == "break":
            self.router.set_game_audible(False)
            ok = self.spotify.play()
            labels = {
                "dead-air": "Dead air",
                "no-bug": "Scoreboard left",
                "intermission": "Intermission",
                "manual": "Manual",
            }
            if reason == "commercial" and match:
                label = f"Spot matched: {match} ({score:.2f})"
            elif reason == "commercial":
                label = "Doesn't sound like the rink"
            else:
                label = labels.get(reason, reason)
            if ok:
                self.note(f"{label}. Spotify on, SPDIF game muted.")
                notify("Commercial", "Spotify's got the receiver.", self.cfg.get("notify", True))
            else:
                if not self.spotify.warned:
                    self.note(f"{label}. Game muted. Spotify isn't responding — is the app open?")
                    self.spotify.warned = True
                    notify("Commercial", "Game muted. Open Spotify so the music can take over.", True)
                else:
                    self.note(f"{label}. Game muted.")
        else:
            self.spotify.pause()
            self.router.set_game_audible(True)
            self.note("Game's back. Spotify paused, SPDIF on.")
            notify("Blues are back", "Spotify paused.", self.cfg.get("notify", True))

    def save_recent(self, seconds: float, name: str) -> dict:
        raw = self.ring.last(max(seconds, 8))
        if raw.size < SR:
            raise ValueError("Nothing recorded yet. Start the broadcast first.")
        pcm = clip_after_last_gap(raw)
        frames = None
        if self.eye is not None and pcm.size:
            frames = self.eye.recent_hashes(pcm.size / SR + 0.5)
        meta = self.library.add(name, pcm, frames)
        self.note(f"Saved “{meta['name']}” ({meta['seconds']}s). The automatic switch still follows the scoreboard.")
        return meta

    def force(self, mode: str | None) -> None:
        with self.lock:
            self.spotter.set_forced(mode)
            current = self.spotter.mode
            reason = self.spotter.reason
        if mode is None:
            self.note("Back on automatic.")
            return
        self.apply(current, reason, None, 0.0)

    def snapshot(self) -> dict:
        with self.lock:
            st = self.spotter.status()
        st["ads"] = self.library.list_public()
        st["log"] = list(self.log)
        st["spdif"] = self.router.spdif
        st["muted"] = self.router.muted
        st["spotify"] = self.spotify.available
        st["config"] = {
            "match_threshold": self.cfg["match_threshold"],
            "silence_seconds": self.cfg["silence_seconds"],
            "silence_rms": self.cfg["silence_rms"],
            "return_seconds": self.cfg["return_seconds"],
            "min_break_seconds": self.cfg["min_break_seconds"],
            "catch_intermission": bool(self.cfg.get("catch_intermission", False)),
        }
        if self.eye is not None:
            st.update(self.eye.snapshot_bits())
        else:
            st.update(
                {
                    "bug_ready": False,
                    "bug_message": "Scoreboard watcher isn't running.",
                    "bug_error": "",
                    "bug_region": clamp_region(self.cfg.get("bug_region") or {}),
                    "visual_name": None,
                    "visual_dist": None,
                    "visual_hot": False,
                    "capture_black": False,
                    "preview": None,
                }
            )
        return st


PANEL = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Blue Line</title>
<link rel="icon" type="image/svg+xml" href="/favicon.svg" />
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body {
    margin: 0; font: 16px/1.45 "Barlow", "Segoe UI", sans-serif;
    background: #071422; color: #e7eef6;
  }
  main { max-width: 760px; margin: 0 auto; padding: 28px 20px 48px; }
  h1 { font-family: "Barlow Condensed", "Arial Narrow", sans-serif; font-weight: 600;
       letter-spacing: 0.12em; font-size: 40px; margin: 0; }
  .sub { color: #93a8bf; margin: 4px 0 20px; }
  .card { background: #10243a; border-radius: 16px; padding: 18px; margin-bottom: 14px; }
  .mode { font-family: "Barlow Condensed", sans-serif; font-size: 56px; letter-spacing: 0.08em;
          line-height: 0.9; margin: 0; }
  .mode.break { color: #e3b341; }
  .row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
  button, input[type=text], input[type=number] {
    font: inherit; color: inherit; background: transparent;
    border: 1px solid rgba(231,238,246,0.2); border-radius: 999px;
    padding: 10px 16px; min-height: 44px;
  }
  button { cursor: pointer; }
  button.gold { background: #e3b341; color: #071422; border-color: #e3b341; font-weight: 600; }
  button:disabled { opacity: 0.45; cursor: default; }
  .meter { height: 10px; background: rgba(231,238,246,0.08); border-radius: 99px; overflow: hidden; margin-top: 12px; }
  .meter > div { height: 100%; background: #e3b341; width: 0%; }
  label { display: block; color: #93a8bf; font-size: 13px; margin-top: 10px; }
  ul { list-style: none; padding: 0; margin: 8px 0 0; }
  li { display: flex; justify-content: space-between; gap: 12px; padding: 8px 0;
       border-top: 1px solid rgba(231,238,246,0.08); align-items: center; }
  .log { font-variant-numeric: tabular-nums; color: #93a8bf; font-size: 14px; white-space: pre-wrap; }
  .err { color: #e3b341; min-height: 1.2em; }
  canvas { width: 100%; max-width: 360px; height: auto; background: #071422; border-radius: 8px; image-rendering: pixelated; }
  .bugline { color: #93a8bf; margin: 8px 0 0; }
</style>
</head>
<body>
<main>
  <h1>BLUE LINE</h1>
  <p class="sub" id="route">Watching Brave. The scoreboard locks itself. Spotify takes SPDIF when that graphic leaves.</p>
  <section class="card">
    <p class="mode" id="mode">—</p>
    <p id="why" class="sub"></p>
    <div class="meter" title="How sure we are this is a saved ad"><div id="bar"></div></div>
  </section>
  <section class="card">
    <div class="row">
      <input id="name" type="text" placeholder="Ad name, optional" style="flex:1; min-width: 180px" />
      <button class="gold" id="save">Save last 30s anyway</button>
    </div>
    <div class="row" style="margin-top:10px">
      <button id="force-break">Spotify now</button>
      <button id="force-game">Game now</button>
      <button id="auto">Automatic</button>
    </div>
    <p class="err" id="err"></p>
  </section>
  <section class="card">
    <strong>Scoreboard</strong>
    <p class="bugline" id="bugmsg">Locks on its own while the game is full screen. Nothing to box in.</p>
    <canvas id="bugview" width="180" height="48"></canvas>
    <div class="row" style="margin-top:10px">
      <label style="margin:0"><input id="intermission" type="checkbox" /> Also catch intermission</label>
    </div>
  </section>
  <section class="card">
    <strong>Learned spots</strong>
    <ul id="ads"></ul>
  </section>
  <section class="card">
    <div class="row">
      <label>Silence RMS
        <input id="silence" type="number" step="0.001" min="0.0005" max="0.1" style="width:120px" />
      </label>
      <button id="use-level">Set silence from the level right now</button>
    </div>
    <p class="sub" id="level"></p>
  </section>
  <section class="card">
    <div class="log" id="log"></div>
  </section>
</main>
<script>
const $ = (id) => document.getElementById(id);
async function api(path, body) {
  const res = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : undefined);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || "Request failed");
  return data;
}
function paint(s) {
  $("mode").textContent = s.mode === "break" ? "SPOTIFY" : "GAME";
  $("mode").className = "mode" + (s.mode === "break" ? " break" : "");
  const why = s.reason === "commercial" ? ("Matched " + (s.match || "a saved ad"))
    : s.reason === "dead-air" ? "Dead air"
    : s.reason === "no-bug" ? "Scoreboard left"
    : s.reason === "intermission" ? "Intermission"
    : s.reason === "manual" ? "You forced this"
    : s.reason === "warmup" ? "Listening…"
    : "Broadcast audio";
  const bug = s.bug == null ? "" : (" · bug " + Number(s.bug).toFixed(2));
  $("why").textContent = why + " · " + s.seconds + "s · score " + s.score.toFixed(2) + (s.match ? " (" + s.match + ")" : "") + bug;
  $("bar").style.width = Math.min(100, Math.round(s.score * 100)) + "%";
  $("route").textContent = s.spdif ? ("SPDIF · " + s.spdif + (s.muted ? " · game muted" : "")) : "Waiting for the audio device";
  $("level").textContent = "Level " + s.rms.toFixed(4) + " · crest " + s.crest.toFixed(1)
    + (s.spotify === false ? " · Spotify not seen yet" : "");
  $("silence").value = s.config.silence_rms;
  if (s.bug_message) $("bugmsg").textContent = s.bug_message;
  $("intermission").checked = !!(s.config && s.config.catch_intermission);
  drawBug(s.preview);
  $("ads").innerHTML = s.ads.length ? s.ads.map(a =>
    `<li><span>${a.name} <span style="color:#93a8bf">${a.seconds}s</span></span>
     <span><audio src="/ads/${a.slug}.wav" controls preload="none" style="height:32px"></audio>
     <button data-slug="${a.slug}" class="forget">Forget</button></span></li>`
  ).join("") : "<li>None yet. Saved clips stay here. The automatic switch follows the scoreboard.</li>";
  $("log").textContent = (s.log || []).slice(-8).join("\\n");
  document.querySelectorAll(".forget").forEach(btn => btn.onclick = async () => {
    await api("/forget", { slug: btn.dataset.slug });
  });
}
async function tick() {
  try { paint(await api("/status")); $("err").textContent = ""; }
  catch (e) { $("err").textContent = e.message; }
}
$("save").onclick = async () => {
  try { await api("/mark", { seconds: 30, name: $("name").value || ("Spot " + new Date().toLocaleTimeString()) }); $("name").value = ""; }
  catch (e) { $("err").textContent = e.message; }
};
$("force-break").onclick = () => api("/force", { mode: "break" });
$("force-game").onclick = () => api("/force", { mode: "game" });
$("auto").onclick = () => api("/force", { mode: null });
$("use-level").onclick = async () => {
  const s = await api("/status");
  const rms = Math.max(0.001, s.rms * 1.8);
  await api("/config", { silence_rms: Math.round(rms * 1000) / 1000 });
};
$("silence").onchange = () => api("/config", { silence_rms: Number($("silence").value) });
$("intermission").onchange = () => api("/config", { catch_intermission: $("intermission").checked });
function drawBug(p) {
  const c = $("bugview");
  if (!c || !p || !p.gray) return;
  c.width = p.w; c.height = p.h;
  const ctx = c.getContext("2d");
  const img = ctx.createImageData(p.w, p.h);
  const raw = Uint8Array.from(atob(p.gray), ch => ch.charCodeAt(0));
  for (let i = 0; i < raw.length; i++) {
    const o = i * 4;
    img.data[o] = raw[i]; img.data[o + 1] = raw[i]; img.data[o + 2] = raw[i]; img.data[o + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}
tick();
setInterval(tick, 700);
</script>
</body>
</html>
"""


class PanelServer:
    def __init__(self, engine: Engine, port: int) -> None:
        self.engine = engine
        handler = self._handler()
        # 0.0.0.0 so a browser on another PC can open http://hometheater-ip:8770
        self.httpd = ThreadingHTTPServer(("0.0.0.0", port), handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        engine = self.engine

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:
                return

            def _json(self, code: int, payload: dict) -> None:
                body = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read(self) -> dict:
                n = int(self.headers.get("Content-Length") or 0)
                if n > 8000:
                    return {}
                raw = self.rfile.read(n) if n else b"{}"
                try:
                    data = json.loads(raw.decode() or "{}")
                except json.JSONDecodeError:
                    return {}
                return data if isinstance(data, dict) else {}

            def do_GET(self) -> None:
                path = urlparse(self.path).path
                if path in ("/", "/index.html"):
                    body = PANEL.encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if path in ("/favicon.svg", "/favicon.ico"):
                    icon = Path(__file__).with_name("favicon.svg")
                    if not icon.exists():
                        self._json(404, {"error": "no icon"})
                        return
                    data = icon.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/svg+xml")
                    self.send_header("Cache-Control", "public, max-age=86400")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if path == "/status":
                    self._json(200, engine.snapshot())
                    return
                if path.startswith("/ads/") and path.endswith(".wav"):
                    slug = path[len("/ads/") : -4]
                    wav = engine.library.wav_path(slug)
                    if not wav:
                        self._json(404, {"error": "no such ad"})
                        return
                    data = wav.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "audio/wav")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self._json(404, {"error": "not found"})

            def do_POST(self) -> None:
                path = urlparse(self.path).path
                data = self._read()
                try:
                    if path == "/mark":
                        seconds = float(data.get("seconds") or 30)
                        seconds = max(3.0, min(80.0, seconds))
                        name = str(data.get("name") or time.strftime("Spot %H:%M:%S"))
                        meta = engine.save_recent(seconds, name[:80])
                        self._json(200, meta)
                        return
                    if path == "/forget":
                        ok = engine.library.forget(str(data.get("slug") or ""))
                        self._json(200 if ok else 404, {"ok": ok})
                        return
                    if path == "/force":
                        mode = data.get("mode")
                        if mode not in ("game", "break", None):
                            self._json(400, {"error": "mode must be game, break, or null"})
                            return
                        engine.force(mode)
                        self._json(200, {"ok": True})
                        return
                    if path == "/config":
                        for key in ("silence_rms", "silence_seconds", "match_threshold", "return_seconds"):
                            if key in data:
                                engine.cfg[key] = float(data[key])
                        if "catch_intermission" in data:
                            engine.cfg["catch_intermission"] = bool(data["catch_intermission"])
                        save_config(engine.cfg)
                        self._json(200, {"ok": True})
                        return
                    if path == "/bug/learn":
                        if engine.eye is None:
                            self._json(400, {"error": "Scoreboard watcher isn't running."})
                            return
                        engine.eye.request_search()
                        engine.note("Searching the picture for the scoreboard.")
                        self._json(200, {"ok": True})
                        return
                    if path == "/bug/clear":
                        if engine.eye is not None:
                            engine.eye.clear()
                        self._json(200, {"ok": True})
                        return
                    if path == "/bug/region":
                        if engine.eye is None:
                            self._json(400, {"error": "Scoreboard watcher isn't running."})
                            return
                        preset = str(data.get("preset") or "")
                        region = BUG_PRESETS.get(preset)
                        if region is None and all(k in data for k in ("x", "y", "w", "h")):
                            region = data
                        if region is None:
                            self._json(400, {"error": "unknown scoreboard preset"})
                            return
                        engine.eye.set_region(region)
                        engine.note("Locking the scoreboard in that part of the picture.")
                        self._json(200, {"ok": True})
                        return
                except (ValueError, TypeError, OSError) as exc:
                    self._json(400, {"error": str(exc)})
                    return
                self._json(404, {"error": "not found"})

        return Handler

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.httpd.shutdown()


def capture_loop(engine: Engine, stop: threading.Event) -> None:
    device = f"{SINK_NAME}.monitor"
    cmd = [
        "parec",
        f"--device={device}",
        f"--rate={SR}",
        "--channels=1",
        "--format=s16le",
        "--raw",
        "--latency-msec=40",
    ]
    if not shutil.which("parec"):
        engine.note("parec is missing. Install pulseaudio-utils.")
        return
    while not stop.is_set() and engine.running:
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        except OSError as exc:
            engine.note(f"Couldn't listen to the tap: {exc}")
            time.sleep(1)
            continue
        assert proc.stdout is not None
        chunk = HOP * 2
        try:
            while not stop.is_set() and engine.running:
                raw = proc.stdout.read(chunk * 4)
                if not raw:
                    break
                usable = raw[: len(raw) - (len(raw) % 2)]
                pcm = np.frombuffer(usable, dtype=np.int16).astype(np.float32) / 32768.0
                engine.ingest(pcm)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                proc.kill()
        if not stop.is_set():
            time.sleep(0.4)


def panel_urls(port: int) -> list[str]:
    urls = [f"http://127.0.0.1:{port}"]
    try:
        proc = subprocess.run(["hostname", "-I"], text=True, capture_output=True, timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        return urls
    for token in (proc.stdout or "").split():
        if ":" in token or token.startswith("127."):
            continue
        urls.append(f"http://{token}:{port}")
    return urls


def install_desktop() -> None:
    script = Path(__file__).resolve()
    desktop = Path.home() / ".local" / "share" / "applications" / "blue-line.desktop"
    desktop.parent.mkdir(parents=True, exist_ok=True)
    desktop.write_text(
        "\n".join(
            [
                "[Desktop Entry]",
                "Type=Application",
                "Name=Blue Line",
                "Comment=Mute Blues commercials and play Spotify",
                f"Exec=python3 {script} run",
                "Terminal=false",
                "Categories=AudioVideo;",
                "",
            ]
        )
    )


def cmd_run(cfg: dict) -> int:
    data_dir().mkdir(parents=True, exist_ok=True)
    library = Library(data_dir())
    router = Router(cfg)
    spotify = Spotify(str(cfg["spotify_player"]))
    eye = ScorebugEye(cfg)
    eye.library = library
    engine = Engine(cfg, library, router, spotify, eye)
    stop = threading.Event()

    def shutdown(*_args: object) -> None:
        engine.note("Stopping. Putting Brave back on SPDIF.")
        engine.running = False
        stop.set()

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    try:
        router.start()
    except (RuntimeError, subprocess.TimeoutExpired, OSError) as exc:
        sys.stderr.write(str(exc) + "\n")
        return 1
    engine.note(f"SPDIF sink: {router.spdif}")
    engine.note(f"{len(library.list_public())} saved spots loaded.")
    port = int(cfg["panel_port"])
    panel = PanelServer(engine, port)
    try:
        panel.start()
    except OSError as exc:
        engine.note(f"Panel didn't start ({exc}). The listener will still run.")
        panel = None  # type: ignore[assignment]
    else:
        engine.note(f"Panel: {', '.join(panel_urls(port))}")
    cap = threading.Thread(target=capture_loop, args=(engine, stop), daemon=True)
    cap.start()
    eye_thread = threading.Thread(target=eye.loop, args=(stop,), daemon=True)
    eye_thread.start()
    try:
        while engine.running:
            try:
                router.sweep()
            except (RuntimeError, subprocess.TimeoutExpired, OSError):
                pass
            time.sleep(1.0)
    finally:
        stop.set()
        cap.join(timeout=2)
        if panel:
            panel.stop()
        router.restore()
    return 0


def cmd_stop(cfg: dict) -> int:
    router = Router(cfg)
    try:
        router.spdif = choose_spdif(cfg)
    except RuntimeError:
        router.spdif = ""
    router.restore()
    print("Restored. Brave should be back on the SPDIF device, tap removed.")
    return 0


def cmd_setup(cfg: dict) -> int:
    if not have_pactl():
        sys.stderr.write("pactl is missing. sudo apt install pulseaudio-utils\n")
        return 1
    print("Sinks:")
    for s in list_sinks():
        print(f"  {s['name']}")
    try:
        chosen = choose_spdif(cfg)
    except RuntimeError as exc:
        sys.stderr.write(str(exc) + "\n")
        return 1
    cfg["spdif_sink"] = chosen
    save_config(cfg)
    install_desktop()
    print(f"Using SPDIF sink: {chosen}")
    print(f"Config: {config_path()}")
    print("Start it before puck drop: python3 blue-line.py run")
    print("Full-screen the game. The scoreboard locks on its own, and spots are remembered the first time they air.")
    return 0


def cmd_test() -> int:
    # Imported by the unit test; this path is a hardware-free self-check.
    jingle = _synth_jingle()
    crowd = _synth_crowd(SR * 6, seed=2)
    ads = [{"name": "Demo", "mels": pcm_to_mels(jingle)}]
    live = pcm_to_mels(jingle[int(0.4 * SR) : int(2.2 * SR)] * 0.35)
    score, name = match_library(live, ads, 0.88)
    crowd_score, crowd_name = match_library(pcm_to_mels(crowd), ads, 0.88)
    ok = name == "Demo" and score >= 0.88 and crowd_name is None
    print(f"jingle score {score:.3f} ({name}), crowd score {crowd_score:.3f} ({crowd_name})")
    print("self-test passed" if ok else "self-test FAILED")
    return 0 if ok else 1


def _synth_jingle(seed_notes: list[float] | None = None) -> np.ndarray:
    notes = seed_notes or [523.25, 659.25, 783.99, 659.25, 880.0, 783.99, 659.25, 523.25, 392.0, 523.25]
    parts = []
    note = 0.28
    for f in notes:
        t = np.arange(int(SR * note)) / SR
        env = np.clip(np.minimum(t * 30, (note - t) * 18), 0, 1)
        parts.append(0.45 * np.sin(2 * np.pi * f * t) * env)
    return np.concatenate(parts).astype(np.float32)


def _synth_crowd(n: int, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.normal(0, 1, n).astype(np.float32)
    ker = np.ones(24, dtype=np.float32) / 24
    x = np.convolve(x, ker, mode="same")
    x *= 0.08
    # Commentary-like bursts: short, loud, spiky.
    i = SR
    while i < n - SR:
        span = int(0.09 * SR)
        burst = rng.normal(0, 1, span).astype(np.float32)
        burst *= np.hanning(span).astype(np.float32) * 0.55
        x[i : i + span] += burst
        i += int(rng.uniform(0.35, 0.8) * SR)
    return x.astype(np.float32)


def cmd_mark_remote(seconds: float, name: str, port: int) -> int:
    import urllib.request

    body = json.dumps({"seconds": seconds, "name": name}).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/mark",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=3) as res:
            print(res.read().decode())
    except Exception as exc:  # noqa: BLE001 — surface a single actionable line
        sys.stderr.write(f"Couldn't reach the panel ({exc}). Is `blue-line.py run` up?\n")
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="blue-line", description="Mute Blues commercials and play Spotify on SPDIF.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run", help="Listen, mute spots, control Spotify")
    sub.add_parser("setup", help="Pick the SPDIF sink and write a config")
    sub.add_parser("stop", help="Unmute, move Brave back, remove the audio tap")
    sub.add_parser("test", help="Fingerprint self-test, no audio hardware")
    sub.add_parser("ads", help="List saved commercials")
    m = sub.add_parser("mark", help="Ask a running Blue Line to save the last N seconds")
    m.add_argument("--seconds", type=float, default=30)
    m.add_argument("--name", default="")
    f = sub.add_parser("forget", help="Delete a saved commercial by slug")
    f.add_argument("slug")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config()
    if args.cmd == "run":
        return cmd_run(cfg)
    if args.cmd == "setup":
        return cmd_setup(cfg)
    if args.cmd == "stop":
        return cmd_stop(cfg)
    if args.cmd == "test":
        return cmd_test()
    if args.cmd == "ads":
        for ad in Library(data_dir()).list_public():
            print(f"{ad['slug']}\t{ad['seconds']}s\t{ad['name']}")
        return 0
    if args.cmd == "mark":
        name = args.name or time.strftime("Spot %H:%M:%S")
        return cmd_mark_remote(args.seconds, name, int(cfg["panel_port"]))
    if args.cmd == "forget":
        ok = Library(data_dir()).forget(args.slug)
        print("removed" if ok else "not found")
        return 0 if ok else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
