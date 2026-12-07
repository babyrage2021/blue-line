"""Hardware-free tests for the Blue Line fingerprint and break state machine."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

SPEC = importlib.util.spec_from_file_location("blue_line", Path(__file__).resolve().parents[1] / "public" / "blue-line.py")
assert SPEC and SPEC.loader
bl = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bl)


def degraded(x: np.ndarray, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = np.array(x, dtype=np.float32, copy=True)
    for i in range(1, y.size):
        y[i] = 0.82 * y[i - 1] + 0.18 * y[i]
    y = y + rng.normal(0, 0.012, y.size).astype(np.float32)
    return (y * 0.28).astype(np.float32)


class FingerprintTests(unittest.TestCase):
    def test_same_spot_matches_under_gain_eq_and_noise(self) -> None:
        jingle = bl._synth_jingle()
        ads = [{"name": "Enterprise", "mels": bl.pcm_to_mels(jingle)}]
        clip = degraded(jingle)[int(0.5 * bl.SR) : int(2.4 * bl.SR)]
        score, name = bl.match_library(bl.pcm_to_mels(clip), ads, 0.88)
        self.assertEqual(name, "Enterprise")
        self.assertGreaterEqual(score, 0.88)

    def test_crowd_and_other_jingle_do_not_match(self) -> None:
        jingle = bl._synth_jingle()
        other = bl._synth_jingle([196, 247, 294, 247, 330, 294, 220, 196])
        ads = [{"name": "Enterprise", "mels": bl.pcm_to_mels(jingle)}]
        crowd_score, crowd_name = bl.match_library(bl.pcm_to_mels(bl._synth_crowd(bl.SR * 5)), ads, 0.88)
        other_score, other_name = bl.match_library(bl.pcm_to_mels(other), ads, 0.88)
        self.assertIsNone(crowd_name)
        self.assertIsNone(other_name)
        self.assertLess(crowd_score, 0.8)
        self.assertLess(other_score, 0.8)

    def test_offset_inside_a_long_spot_still_hits(self) -> None:
        jingle = np.tile(bl._synth_jingle(), 3)
        ads = [{"name": "Pod", "mels": bl.pcm_to_mels(jingle)}]
        start = int(3.2 * bl.SR)
        window = jingle[start : start + int(1.6 * bl.SR)]
        score, name = bl.match_library(bl.pcm_to_mels(window), ads, 0.88)
        self.assertEqual(name, "Pod")
        self.assertGreaterEqual(score, 0.9)


class StateTests(unittest.TestCase):
    def cfg(self) -> dict:
        return dict(bl.DEFAULTS)

    def feed(self, spotter: bl.Spotter, pcm: np.ndarray, ads: list[dict]) -> list[str]:
        modes = []
        stream = bl.StreamMel()
        mels: list[np.ndarray] = []
        hop = bl.HOP
        group: list[np.ndarray] = []
        for off in range(0, pcm.size - hop, hop):
            chunk = pcm[off : off + hop]
            frames = stream.push(chunk)
            mels.extend(frames)
            group.append(chunk)
            if len(group) < 4:
                continue
            window = np.concatenate(group)
            group = []
            rms, crest, zcr = bl.frame_stats(window)
            live = np.stack(mels[-int(8 * bl.SR / hop) :])
            changed = spotter.step(rms, crest, zcr, live, ads, dt=4 * hop / bl.SR)
            if changed:
                modes.append(spotter.mode + ":" + spotter.reason)
        return modes

    def test_known_spot_does_not_switch_without_the_scoreboard(self) -> None:
        jingle = bl._synth_jingle()
        ads = [{"name": "Enterprise", "mels": bl.pcm_to_mels(jingle)}]
        spotter = bl.Spotter(self.cfg())
        switches = self.feed(spotter, np.concatenate([bl._synth_crowd(bl.SR, seed=5), jingle]), ads)
        self.assertEqual(switches, [])
        self.assertEqual(spotter.mode, "game")

    def test_silence_alone_does_not_switch(self) -> None:
        spotter = bl.Spotter(self.cfg())
        switches = self.feed(spotter, np.zeros(int(3 * bl.SR), dtype=np.float32), [])
        self.assertEqual(switches, [])
        self.assertEqual(spotter.mode, "game")


class LibraryTests(unittest.TestCase):
    def test_trim_and_roundtrip(self) -> None:
        jingle = bl._synth_jingle()
        padded = np.concatenate(
            [np.zeros(bl.SR, np.float32), jingle, np.zeros(bl.SR, np.float32)]
        )
        trimmed = bl.trim_silence(padded)
        self.assertLess(trimmed.size, padded.size - bl.SR)
        self.assertGreater(trimmed.size, bl.SR)
        with tempfile.TemporaryDirectory() as tmp:
            lib = bl.Library(Path(tmp))
            meta = lib.add("Jack Daniel's", padded)
            self.assertGreaterEqual(meta["seconds"], 1.5)
            again = bl.Library(Path(tmp))
            score, name = bl.match_library(bl.pcm_to_mels(jingle[bl.SR // 2 :]), again.snapshot(), 0.88)
            self.assertEqual(name, "Jack Daniel's")
            self.assertGreaterEqual(score, 0.88)
            self.assertTrue(again.forget(meta["slug"]))

    def test_clip_keeps_only_the_spot_after_the_gap(self) -> None:
        crowd = bl._synth_crowd(bl.SR * 3, seed=2)
        gap = np.zeros(bl.SR, np.float32)
        jingle = bl._synth_jingle()
        clip = bl.clip_after_last_gap(np.concatenate([crowd, gap, jingle]))
        self.assertLess(clip.size, jingle.size + bl.SR)
        self.assertGreater(clip.size, int(1.2 * bl.SR))
        ads = [{"name": "Pod", "mels": bl.pcm_to_mels(jingle)}]
        score, name = bl.match_library(bl.pcm_to_mels(clip), ads, 0.88)
        self.assertEqual(name, "Pod")
        self.assertGreaterEqual(score, 0.88)
        # The saved spot must not claim the crowd that played before the gap.
        crowd_score, crowd_name = bl.match_library(bl.pcm_to_mels(crowd), [{"name": "Pod", "mels": bl.pcm_to_mels(clip)}], 0.88)
        self.assertIsNone(crowd_name)
        self.assertLess(crowd_score, 0.88)


class ScorebugPolicyTests(unittest.TestCase):
    def step_for(self, pcm: np.ndarray, seconds: float, bug: float, catch: bool = False) -> bl.Spotter:
        cfg = dict(bl.DEFAULTS)
        cfg["catch_intermission"] = catch
        spotter = bl.Spotter(cfg)
        rms, crest, zcr = bl.frame_stats(pcm)
        mels = bl.pcm_to_mels(pcm if pcm.size >= bl.SR else np.tile(pcm, int(bl.SR / max(pcm.size, 1)) + 1))
        dt = 0.25
        n = int(seconds / dt)
        for _ in range(n):
            spotter.step(rms, crest, zcr, mels, [], dt=dt, bug=bug)
        return spotter

    def test_hockey_without_the_bug_stays_on_the_game(self) -> None:
        crowd = bl._synth_crowd(bl.SR * 2, seed=11)
        spotter = self.step_for(crowd, 8, bug=0.1)
        self.assertEqual(spotter.mode, "game", spotter.status())

    def test_top_bar_on_is_the_game_and_off_is_spotify(self) -> None:
        spotter = bl.Spotter(dict(bl.DEFAULTS))
        mels = bl.pcm_to_mels(bl._synth_crowd(bl.SR, seed=3))
        rms, crest, zcr = 0.05, 4.0, 0.2
        for _ in range(4):
            spotter.step(rms, crest, zcr, mels, [], dt=0.25, bug=0.9)
        self.assertEqual(spotter.mode, "game")
        for _ in range(12):
            spotter.step(rms, crest, zcr, mels, [], dt=0.25, bug=0.05)
        self.assertEqual(spotter.mode, "break")
        self.assertEqual(spotter.reason, "no-bug")
        for _ in range(4):
            spotter.step(rms, crest, zcr, mels, [], dt=0.25, bug=0.9)
        self.assertEqual(spotter.mode, "game")

    def test_scoreboard_back_stops_the_music(self) -> None:
        t = np.arange(bl.SR * 2) / bl.SR
        music = np.tanh(
            (0.3 * np.sin(2 * np.pi * 220 * t) + 0.22 * np.sin(2 * np.pi * 277 * t)) * 1.4
        ).astype(np.float32)
        spotter = bl.Spotter(dict(bl.DEFAULTS))
        spotter._enter("break", "no-bug")
        rms, crest, zcr = bl.frame_stats(music)
        mels = bl.pcm_to_mels(music)
        for _ in range(4):
            spotter.step(rms, crest, zcr, mels, [], dt=0.25, bug=0.7)
        self.assertEqual(spotter.mode, "game", spotter.status())

    def test_silence_does_not_override_the_scoreboard(self) -> None:
        spotter = bl.Spotter(dict(bl.DEFAULTS))
        mels = bl.pcm_to_mels(np.zeros(bl.SR, np.float32))
        for _ in range(int(13.0 / 0.25)):
            spotter.step(0.0, 1.0, 0.0, mels, [], dt=0.25, bug=0.95)
        self.assertEqual(spotter.mode, "game", spotter.status())

    def test_saved_spot_does_not_cut_the_game(self) -> None:
        jingle = np.tile(bl._synth_jingle(), 4)
        ads = [{"name": "Spot 8:56:40 PM", "slug": "spot-856", "mels": bl.pcm_to_mels(jingle)}]
        spotter = bl.Spotter(dict(bl.DEFAULTS))
        mels = bl.pcm_to_mels(jingle)
        rms, crest, zcr = bl.frame_stats(jingle)
        for _ in range(int(10.0 / 0.25)):
            spotter.step(rms, crest, zcr, mels, ads, dt=0.25, bug=0.81)
        self.assertEqual(spotter.mode, "game", spotter.status())
        self.assertIsNone(spotter.drop_slug)

    def test_bug_back_returns_faster_than_audio_alone(self) -> None:
        cfg = dict(bl.DEFAULTS)
        cfg["min_break_seconds"] = 0.4
        spotter = bl.Spotter(cfg)
        spotter._enter("break", "dead-air")
        crowd = bl._synth_crowd(bl.SR * 3, seed=12)
        mels = bl.pcm_to_mels(crowd)
        dt = 0.25
        hop = int(dt * bl.SR)
        for i in range(8):
            chunk = crowd[i * hop : (i + 1) * hop]
            rms, crest, zcr = bl.frame_stats(chunk)
            spotter.step(rms, crest, zcr, mels, [], dt=dt, bug=0.95)
        self.assertEqual(spotter.mode, "game", spotter.status())


def _paint_bug(img: np.ndarray, y: int, x: int, bh: int, bw: int, i: int, clock: bool) -> None:
    h, w = img.shape
    bw = min(bw, w - x)
    bh = min(bh, h - y)
    if bh < 8 or bw < 8:
        return
    bar = np.full((bh, bw), 26, np.uint8)
    bar[:, 8:50] = 230
    bar[4 : bh - 4, 60:100] = 250
    bar[:, 120:170] = 48
    bar[6 : bh - 6, 190:230] = 240
    if clock:
        mid = bw // 2
        bar[:, mid - 8 : mid + 8] = 200 if i % 2 == 0 else 30
    img[y : y + bh, x : x + bw] = bar[:, :bw]


def _broadcast(
    kind: str | None = "top",
    n: int = 8,
    motion: bool = True,
    texture_banner: bool = False,
    ticker: bool = False,
    logo: bool = True,
    clock: bool = True,
) -> list[np.ndarray]:
    rng = np.random.default_rng(1)
    h, w = 360, 640
    texture = rng.integers(0, 255, size=(32, w), dtype=np.uint8) if texture_banner else None
    frames: list[np.ndarray] = []
    for i in range(n):
        if motion:
            img = rng.integers(30, 200, size=(h, w), dtype=np.uint8)
        else:
            img = np.full((h, w), 100, np.uint8)
        if kind == "top":
            _paint_bug(img, 4, 180, 34, 300, i, clock)
        elif kind == "bottom":
            _paint_bug(img, 318, 20, 36, 600, i, clock)
        elif kind == "middle":
            _paint_bug(img, 150, 160, 36, 320, i, clock)
        if texture is not None:
            img[0:32, :] = texture
        if ticker:
            _paint_bug(img, 332, 0, 26, 640, i, False)
        if logo:
            img[6:34, 8:46] = 245
            img[10:28, 14:36] = 25
        frames.append(img)
    return frames


def _iou(a: dict, b: dict) -> float:
    ax0, ay0, ax1, ay1 = a["x"], a["y"], a["x"] + a["w"], a["y"] + a["h"]
    bx0, by0, bx1, by1 = b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = a["w"] * a["h"] + b["w"] * b["h"] - inter
    return inter / union if union else 0.0


class ScoreboardFindTests(unittest.TestCase):
    TOP = {"x": 180 / 640, "y": 4 / 360, "w": 300 / 640, "h": 34 / 360}
    BOTTOM = {"x": 20 / 640, "y": 318 / 360, "w": 600 / 640, "h": 36 / 360}

    def test_finds_the_top_scoreboard_and_ignores_the_corner_logo(self) -> None:
        found = bl.find_scorebug(_broadcast("top"))
        self.assertIsNotNone(found)
        assert found is not None
        region, score = found
        self.assertGreater(score, 0.35)
        self.assertLess(region["y"] + region["h"] / 2, 0.25)
        self.assertGreater(_iou(region, self.TOP), 0.5)
        crops = [bl.crop_fraction(frame, region) for frame in _broadcast("top")]
        template, mask = bl.learn_bug(crops, stable_std=11.0)
        self.assertGreater(bl.bug_similarity(crops[-1], template, mask), 0.9)
        rng = np.random.default_rng(9)
        noise = rng.integers(0, 255, size=crops[-1].shape, dtype=np.uint8)
        self.assertLess(bl.bug_similarity(noise, template, mask), 0.55)

    def test_ignores_a_bottom_scoreboard(self) -> None:
        self.assertIsNone(bl.find_scorebug(_broadcast("bottom", logo=False)))

    def test_clock_wins_over_a_static_ticker(self) -> None:
        found = bl.find_scorebug(_broadcast("top", ticker=True))
        self.assertIsNotNone(found)
        assert found is not None
        region, _score = found
        self.assertLess(region["y"] + region["h"] / 2, 0.3)

    def test_stopped_clock_still_locks(self) -> None:
        found = bl.find_scorebug(_broadcast("top", clock=False, logo=False))
        self.assertIsNotNone(found)
        assert found is not None
        region, _score = found
        self.assertLess(region["y"], 0.2)

    def test_noisy_grab_still_finds_it(self) -> None:
        rng = np.random.default_rng(3)
        noisy = []
        for frame in _broadcast("top", logo=False):
            jitter = frame.astype(np.int16) + rng.integers(-6, 7, size=frame.shape)
            noisy.append(np.clip(jitter, 0, 255).astype(np.uint8))
        found = bl.find_scorebug(noisy)
        self.assertIsNotNone(found)
        assert found is not None
        region, _score = found
        self.assertGreater(_iou(region, self.TOP), 0.45)

    def test_ignores_logo_photo_banner_middle_graphic_and_a_frozen_picture(self) -> None:
        self.assertIsNone(bl.find_scorebug(_broadcast(None, logo=True)))
        self.assertIsNone(bl.find_scorebug(_broadcast(None, texture_banner=True, logo=False)))
        self.assertIsNone(bl.find_scorebug(_broadcast("middle", logo=False)))
        self.assertIsNone(bl.find_scorebug(_broadcast("top", motion=False, clock=False)))
        found = bl.find_scorebug(_broadcast("top", motion=False, clock=True))
        self.assertIsNotNone(found)


class LearnSpotTests(unittest.TestCase):
    def test_a_jingle_is_worth_learning_and_the_crowd_is_not(self) -> None:
        jingle = np.tile(bl._synth_jingle(), 6)
        clip = bl.spot_worth_learning(jingle, [], 0.88)
        self.assertIsNotNone(clip)
        assert clip is not None
        ads = [{"name": "Spot 1", "mels": bl.pcm_to_mels(clip)}]
        self.assertIsNone(bl.spot_worth_learning(jingle, ads, 0.88))
        crowd = bl._synth_crowd(bl.SR * 12, seed=4)
        self.assertIsNone(bl.spot_worth_learning(crowd, [], 0.88))

    def test_top_bar_beats_a_bright_dasher(self) -> None:
        frames = _broadcast("top", logo=False)
        for img in frames:
            img[70:102, :] = 214
            img[80:94, 30:220] = 30
        found = bl.find_scorebug(frames)
        self.assertIsNotNone(found)
        assert found is not None
        region, _score = found
        self.assertLess(region["y"] + region["h"] / 2, 0.2)

    def test_a_scoreboard_graphic_still_counts_when_the_score_changes(self) -> None:
        bar = np.full((36, 280), 28, np.uint8)
        bar[:, 8:48] = 230
        bar[6:30, 70:120] = 245
        bar[:, 150:210] = 40
        bar[8:28, 230:260] = 210
        self.assertTrue(bl.looks_like_scoreboard(bar))
        photo = np.random.default_rng(2).integers(0, 255, size=(36, 280), dtype=np.uint8)
        self.assertFalse(bl.looks_like_scoreboard(photo))

    def test_a_ticking_clock_is_the_game_and_a_banner_is_not(self) -> None:
        frames = []
        for i in range(8):
            img = np.full((40, 200), 28, np.uint8)
            img[:, 8:40] = 230
            img[:, 155:190] = 46
            img[6:34, 88:122] = 18
            img[12:28, 96:114] = 240 if i % 2 == 0 else 50
            frames.append(img)
        self.assertTrue(bl.has_ticking_clock(frames))
        tall = []
        for i in range(8):
            img = np.full((120, 320), 10, np.uint8)
            img[24:56, 20:300] = 32
            img[24:56, 28:70] = 220
            img[24:56, 230:280] = 48
            img[30:52, 140:178] = 16
            img[34:48, 150:166] = 235 if i % 2 == 0 else 45
            tall.append(img)
        self.assertTrue(bl.has_ticking_clock(tall))
        banner = []
        for _ in range(8):
            img = np.full((40, 200), 190, np.uint8)
            img[8:32, 30:170] = 8
            img[12:28, 40:160] = 245
            banner.append(img)
        self.assertFalse(bl.has_ticking_clock(banner))

    def test_blue_note_logo_matches_its_mark_and_not_a_banner(self) -> None:
        templ = bl._note_logo_template()
        self.assertIsNotNone(templ)
        assert templ is not None
        canvas = np.zeros((80, 110), np.float32)
        canvas[8 : 8 + templ.shape[0], 10 : 10 + templ.shape[1]] = templ
        self.assertGreaterEqual(bl._ncc_max(canvas, templ), 0.9)
        banner = np.zeros((80, 110), np.float32)
        banner[20:44, :] = 1
        self.assertLess(bl._ncc_max(banner, templ), 0.45)
        flat = np.full((205, 315), 40, np.uint8)
        flat[40:90, :] = 200
        flat[55:78, 30:250] = 12
        self.assertLess(bl.note_logo_score(flat), 0.4)


if __name__ == "__main__":
    unittest.main()
