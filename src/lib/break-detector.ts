// Preview model of game / commercial / dead air.
// The listener that actually runs on Linux Mint is public/blue-line.py
// (saved-spot fingerprints, silence, and the scorebug). Keep thresholds
// here only for the in-browser demo.

export type Frame = {
  rms: number;
  crest: number;
  flatness: number;
  zcr: number;
};

export type Mode = "game" | "break";
export type Reason = "warmup" | "game" | "dead-air" | "commercial";

export type DetectorConfig = {
  silenceRatio: number;
  silenceFloor: number;
  deadAirSec: number;
  loudRatio: number;
  adCrestMax: number;
  adFlatnessMax: number;
  adZcrMax: number;
  adDbStdMax: number;
  adLoudFrac: number;
  adConfirmSec: number;
  returnSec: number;
  minBreakSec: number;
  warmupSec: number;
  frameSec: number;
  levelPrior: number;
};

export const DEFAULT_CONFIG: DetectorConfig = {
  silenceRatio: 0.12,
  silenceFloor: 0.004,
  deadAirSec: 1.2,
  loudRatio: 0.45,
  adCrestMax: 3.4,
  adFlatnessMax: 0.34,
  adZcrMax: 0.12,
  adDbStdMax: 8,
  adLoudFrac: 0.8,
  adConfirmSec: 2.4,
  returnSec: 0.55,
  minBreakSec: 1.8,
  warmupSec: 2,
  frameSec: 0.05,
  levelPrior: 0.1,
};

export type DetectorState = {
  mode: Mode;
  reason: Reason;
  modeSec: number;
  heardSec: number;
  gameLevel: number;
  deadHold: number;
  adHold: number;
  returnHold: number;
};

export type DetectorReading = {
  state: DetectorState;
  silenceLine: number;
  loudLine: number;
  db: number;
  deadProgress: number;
  adProgress: number;
  frameAd: boolean;
  frameDead: boolean;
};

export function initialState(cfg: DetectorConfig): DetectorState {
  return {
    mode: "game",
    reason: "warmup",
    modeSec: 0,
    heardSec: 0,
    gameLevel: cfg.levelPrior,
    deadHold: 0,
    adHold: 0,
    returnHold: 0,
  };
}

export function dbOf(rms: number): number {
  return rms > 1e-8 ? 20 * Math.log10(rms) : -90;
}

function stdev(xs: number[]): number {
  if (xs.length < 2) return 0;
  const mean = xs.reduce((a, b) => a + b, 0) / xs.length;
  const v = xs.reduce((a, b) => a + (b - mean) ** 2, 0) / xs.length;
  return Math.sqrt(v);
}

export function stepDetector(
  history: Frame[],
  prev: DetectorState,
  cfg: DetectorConfig,
): DetectorReading {
  const frame = history[history.length - 1] ?? {
    rms: 0,
    crest: 1,
    flatness: 1,
    zcr: 0,
  };
  const dt = cfg.frameSec;
  const heardSec = prev.heardSec + dt;
  const silenceLine = Math.max(cfg.silenceFloor, prev.gameLevel * cfg.silenceRatio);
  const loudLine = Math.max(silenceLine * 2.5, prev.gameLevel * cfg.loudRatio);

  const frameDead = frame.rms < silenceLine;
  const frameAd =
    frame.rms >= loudLine &&
    frame.crest <= cfg.adCrestMax &&
    frame.flatness <= cfg.adFlatnessMax &&
    frame.zcr <= cfg.adZcrMax;

  let gameLevel = prev.gameLevel;
  const warming = heardSec < cfg.warmupSec;
  if ((prev.mode === "game" || warming) && frame.rms > silenceLine * 1.8 && !frameAd) {
    gameLevel = prev.gameLevel * 0.996 + frame.rms * 0.004;
  }

  const deadHold = frameDead ? prev.deadHold + dt : 0;
  let adHold = frameAd ? prev.adHold + dt : 0;

  const needAd = Math.max(2, Math.round(cfg.adConfirmSec / dt));
  const adSlice = history.slice(-needAd);
  const dbStd = stdev(adSlice.map((f) => dbOf(f.rms)));
  const loudFrac =
    adSlice.filter((f) => f.rms >= loudLine).length / Math.max(1, adSlice.length);
  const adReady =
    adHold >= cfg.adConfirmSec &&
    adSlice.length >= needAd * 0.9 &&
    dbStd <= cfg.adDbStdMax &&
    loudFrac >= cfg.adLoudFrac;
  const deadReady = deadHold >= cfg.deadAirSec;

  let mode = prev.mode;
  let reason: Reason = prev.mode === "break" ? prev.reason : warming ? "warmup" : "game";
  let modeSec = prev.modeSec + dt;
  let returnHold = prev.returnHold;

  if (!adReady && adHold >= cfg.adConfirmSec && dbStd > cfg.adDbStdMax) {
    // Loud and compressed, but the level is thrashing — not a spot.
    adHold = cfg.adConfirmSec * 0.5;
  }

  if (warming) {
    mode = "game";
    reason = "warmup";
    returnHold = 0;
  } else if (mode === "game") {
    if (deadReady) {
      mode = "break";
      reason = "dead-air";
      modeSec = 0;
      returnHold = 0;
    } else if (adReady) {
      mode = "break";
      reason = "commercial";
      modeSec = 0;
      returnHold = 0;
    } else {
      reason = "game";
      returnHold = 0;
    }
  } else {
    const retN = Math.max(1, Math.round(cfg.returnSec / dt));
    const retSlice = history.slice(-retN);
    const retRms = retSlice.reduce((a, f) => a + f.rms, 0) / Math.max(1, retSlice.length);
    const quietNow = retRms < silenceLine;
    const stillAd = adHold >= Math.min(0.7, cfg.adConfirmSec);
    const audible = retRms > silenceLine * 2.2;
    const canReturn = audible && !quietNow && !stillAd;
    returnHold = canReturn ? prev.returnHold + dt : 0;
    if (modeSec >= cfg.minBreakSec && returnHold >= cfg.returnSec) {
      mode = "game";
      reason = "game";
      modeSec = 0;
      adHold = 0;
      returnHold = 0;
    } else if (adHold >= 0.7) {
      reason = "commercial";
    } else if (frameDead || prev.reason === "dead-air") {
      reason = "dead-air";
    }
  }

  const state: DetectorState = {
    mode,
    reason,
    modeSec,
    heardSec,
    gameLevel,
    deadHold: mode === "game" && reason === "game" ? deadHold : mode === "break" ? deadHold : deadHold,
    adHold,
    returnHold,
  };

  return {
    state,
    silenceLine,
    loudLine,
    db: dbOf(frame.rms),
    deadProgress: Math.max(0, Math.min(1, deadHold / cfg.deadAirSec)),
    adProgress: Math.max(0, Math.min(1, adHold / cfg.adConfirmSec)),
    frameAd,
    frameDead,
  };
}

export function featuresFromBuffers(time: Float32Array, freqDb: Float32Array | null): Frame {
  let sum = 0;
  let peak = 0;
  let zc = 0;
  const n = time.length || 1;
  for (let i = 0; i < time.length; i++) {
    const x = time[i] ?? 0;
    sum += x * x;
    const ax = Math.abs(x);
    if (ax > peak) peak = ax;
    if (i > 0 && (time[i - 1] ?? 0) >= 0 !== x >= 0) zc++;
  }
  const rms = Math.sqrt(sum / n);
  const crest = rms > 1e-8 ? peak / rms : 1;
  const zcr = zc / n;
  let flatness = rms < 1e-6 ? 1 : 0.5;
  if (freqDb && freqDb.length > 8 && rms >= 1e-6) {
    let logSum = 0;
    let aSum = 0;
    let count = 0;
    for (let i = 1; i < freqDb.length; i++) {
      const db = freqDb[i] ?? -200;
      if (!Number.isFinite(db) || db < -88) continue;
      const mag = 10 ** (db / 20);
      logSum += Math.log(mag + 1e-12);
      aSum += mag;
      count++;
    }
    if (count > 8) {
      const geo = Math.exp(logSum / count);
      const ari = aSum / count;
      flatness = ari > 0 ? geo / ari : 0;
    }
  }
  return { rms, crest, flatness, zcr };
}

export function runFrames(frames: Frame[], cfg: DetectorConfig = DEFAULT_CONFIG): DetectorReading {
  let state = initialState(cfg);
  let reading = stepDetector([frames[0] ?? { rms: 0, crest: 1, flatness: 1, zcr: 0 }], state, cfg);
  const hist: Frame[] = [];
  for (const frame of frames) {
    hist.push(frame);
    const cap = Math.ceil(Math.max(cfg.deadAirSec, cfg.adConfirmSec, cfg.returnSec) / cfg.frameSec) + 4;
    if (hist.length > cap) hist.shift();
    reading = stepDetector(hist, state, cfg);
    state = reading.state;
  }
  return reading;
}
