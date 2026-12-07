import {
  DEFAULT_CONFIG,
  type DetectorConfig,
  type Frame,
  type Mode,
  type Reason,
  initialState,
  stepDetector,
} from "./break-detector.ts";

export type Feed = "game" | "dead" | "spot";

export type BoothSnap = {
  feed: Feed;
  mode: Mode;
  reason: Reason;
  db: number;
  running: boolean;
  mutedGame: boolean;
  music: boolean;
};

export const DEMO_CONFIG: DetectorConfig = {
  ...DEFAULT_CONFIG,
  deadAirSec: 0.85,
  adConfirmSec: 1.35,
  returnSec: 0.55,
  minBreakSec: 1.05,
  warmupSec: 0.45,
  silenceRatio: 0.2,
  silenceFloor: 0.008,
  adFlatnessMax: 0.72,
  adZcrMax: 0.14,
};

const SR = 16000;

function mulberry(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

export function renderFeed(feed: Feed, n: number, t0 = 0): Float32Array {
  const out = new Float32Array(n);
  if (feed === "dead") return out;
  if (feed === "spot") {
    for (let i = 0; i < n; i++) {
      const t = (t0 + i) / SR;
      const bed =
        Math.sin(2 * Math.PI * 440 * t) * 0.55 +
        Math.sin(2 * Math.PI * 554.37 * t) * 0.35 +
        Math.sin(2 * Math.PI * 659.25 * t) * 0.22;
      const trem = 0.85 + 0.15 * Math.sin(2 * Math.PI * 4 * t);
      out[i] = Math.tanh(bed * 1.3) * trem;
    }
    return out;
  }
  const rand = mulberry(1000 + (t0 % 997));
  let prev = 0;
  for (let i = 0; i < n; i++) {
    const white = rand() * 2 - 1;
    prev = prev * 0.85 + white * 0.15;
    out[i] = prev * 0.22;
  }
  const span = Math.floor(0.07 * SR);
  for (let at = 0; at < n; at += Math.floor(0.42 * SR)) {
    for (let k = 0; k < span && at + k < n; k++) {
      const w = Math.sin((Math.PI * k) / span);
      out[at + k] += (rand() * 2 - 1) * 0.55 * w;
    }
  }
  return out;
}

export function featuresOf(samples: Float32Array): Frame {
  const n = samples.length || 1;
  let sum = 0;
  let peak = 0;
  let zc = 0;
  for (let i = 0; i < samples.length; i++) {
    const x = samples[i] ?? 0;
    sum += x * x;
    const ax = Math.abs(x);
    if (ax > peak) peak = ax;
    if (i > 0 && (samples[i - 1] ?? 0) >= 0 !== x >= 0) zc++;
  }
  const rms = Math.sqrt(sum / n);
  const crest = rms > 1e-8 ? peak / rms : 1;
  const zcr = zc / n;
  const bins = 64;
  const step = Math.max(1, Math.floor(samples.length / bins));
  let logSum = 0;
  let aSum = 0;
  let count = 0;
  for (let b = 1; b < bins; b++) {
    let re = 0;
    let im = 0;
    for (let i = 0; i < bins; i++) {
      const x = samples[i * step] ?? 0;
      const ang = (-2 * Math.PI * b * i) / bins;
      re += x * Math.cos(ang);
      im += x * Math.sin(ang);
    }
    const mag = Math.sqrt(re * re + im * im) + 1e-12;
    logSum += Math.log(mag);
    aSum += mag;
    count++;
  }
  const geo = Math.exp(logSum / Math.max(1, count));
  const ari = aSum / Math.max(1, count);
  const flatness = rms < 1e-6 ? 1 : ari > 0 ? geo / ari : 1;
  return { rms, crest, flatness, zcr };
}

export function runFeed(
  feed: Feed,
  seconds: number,
  prev?: ReturnType<typeof initialState>,
  cfg: DetectorConfig = DEMO_CONFIG,
) {
  let state = prev ?? initialState(cfg);
  const hop = Math.floor(cfg.frameSec * SR);
  const frames = Math.max(1, Math.round(seconds / cfg.frameSec));
  const hist: Frame[] = [];
  let reading = stepDetector([{ rms: 0, crest: 1, flatness: 1, zcr: 0 }], state, cfg);
  for (let i = 0; i < frames; i++) {
    const frame = featuresOf(renderFeed(feed, hop, i * hop));
    hist.push(frame);
    const cap = Math.ceil(Math.max(cfg.deadAirSec, cfg.adConfirmSec, cfg.returnSec) / cfg.frameSec) + 4;
    if (hist.length > cap) hist.shift();
    reading = stepDetector(hist, state, cfg);
    state = reading.state;
  }
  return reading;
}

export type BoothListener = (snap: BoothSnap) => void;

export class Booth {
  private feed: Feed = "game";
  private running = false;
  private state = initialState(DEMO_CONFIG);
  private hist: Frame[] = [];
  private sampleAt = 0;
  private timer = 0;
  private ctx: AudioContext | null = null;
  private preGain: GainNode | null = null;
  private speakerGain: GainNode | null = null;
  private musicGain: GainNode | null = null;
  private source: AudioBufferSourceNode | null = null;
  private music: AudioBufferSourceNode | null = null;
  private seq = 0;
  private readonly listener: BoothListener;

  constructor(listener: BoothListener) {
    this.listener = listener;
  }

  snap(): BoothSnap {
    const onBreak = this.running && this.state.mode === "break";
    return {
      feed: this.feed,
      mode: this.running ? this.state.mode : "game",
      reason: this.running ? this.state.reason : "warmup",
      db: -60,
      running: this.running,
      mutedGame: onBreak,
      music: onBreak,
    };
  }

  start(): void {
    if (this.running) return;
    this.running = true;
    this.state = initialState(DEMO_CONFIG);
    this.hist = [];
    this.sampleAt = 0;
    this.timer = window.setInterval(() => this.tick(), DEMO_CONFIG.frameSec * 1000);
    this.emit(-40);
    void this.ensureAudio()
      .then(() => this.applyFeed())
      .catch(() => undefined);
  }

  setFeed(feed: Feed): void {
    this.feed = feed;
    if (!this.running) this.start();
    else this.applyFeed();
    this.emit(-30);
  }

  poke(feed: Feed): void {
    this.seq += 1;
    this.setFeed(feed);
  }

  async playSlice(): Promise<void> {
    const token = ++this.seq;
    this.setFeed("game");
    await this.wait(2.2, token);
    if (token !== this.seq) return;
    this.setFeed("dead");
    await this.wait(2.4, token);
    if (token !== this.seq) return;
    this.setFeed("spot");
    await this.wait(4.2, token);
    if (token !== this.seq) return;
    this.setFeed("game");
  }

  dispose(): void {
    this.stop();
    void this.ctx?.close();
    this.ctx = null;
  }

  private wait(seconds: number, token: number): Promise<void> {
    return new Promise((resolve) => {
      window.setTimeout(() => resolve(), seconds * 1000);
      if (token !== this.seq) resolve();
    });
  }

  private tick(): void {
    if (!this.running) return;
    const hop = Math.floor(DEMO_CONFIG.frameSec * SR);
    const frame = featuresOf(renderFeed(this.feed, hop, this.sampleAt));
    this.sampleAt += hop;
    this.hist.push(frame);
    const cap =
      Math.ceil(Math.max(DEMO_CONFIG.deadAirSec, DEMO_CONFIG.adConfirmSec, DEMO_CONFIG.returnSec) / DEMO_CONFIG.frameSec) +
      4;
    if (this.hist.length > cap) this.hist.shift();
    const prev = this.state.mode;
    const reading = stepDetector(this.hist, this.state, DEMO_CONFIG);
    this.state = reading.state;
    if (this.state.mode !== prev) this.routeOutputs();
    this.emit(reading.db);
  }

  private emit(db: number): void {
    const snap = this.snap();
    snap.db = db;
    this.listener(snap);
  }

  private async ensureAudio(): Promise<void> {
    if (this.ctx) {
      if (this.ctx.state === "suspended") await this.ctx.resume();
      return;
    }
    const ctx = new AudioContext();
    const pre = ctx.createGain();
    const speaker = ctx.createGain();
    const musicGain = ctx.createGain();
    pre.gain.value = 1;
    speaker.gain.value = 0.7;
    musicGain.gain.value = 0;
    pre.connect(speaker);
    speaker.connect(ctx.destination);
    musicGain.connect(ctx.destination);
    this.ctx = ctx;
    this.preGain = pre;
    this.speakerGain = speaker;
    this.musicGain = musicGain;
    this.music = this.loop("music");
    if (ctx.state === "suspended") await ctx.resume();
  }

  private loop(kind: "game" | "spot" | "music"): AudioBufferSourceNode | null {
    const ctx = this.ctx;
    if (!ctx) return null;
    const sr = ctx.sampleRate;
    const seconds = 2;
    const buffer = ctx.createBuffer(1, Math.floor(sr * seconds), sr);
    const data = buffer.getChannelData(0);
    if (kind === "music") {
      for (let i = 0; i < data.length; i++) {
        const t = i / sr;
        data[i] =
          (Math.sin(2 * Math.PI * 196 * t) * 0.35 + Math.sin(2 * Math.PI * 247 * t) * 0.22) *
          (0.65 + 0.35 * Math.sin(2 * Math.PI * 2 * t));
      }
    } else {
      const mono = renderFeed(kind, Math.floor(16000 * seconds));
      for (let i = 0; i < data.length; i++) {
        const src = Math.floor((i * 16000) / sr);
        data[i] = mono[Math.min(src, mono.length - 1)] ?? 0;
      }
    }
    const node = ctx.createBufferSource();
    node.buffer = buffer;
    node.loop = true;
    node.connect(kind === "music" ? this.musicGain! : this.preGain!);
    node.start();
    return node;
  }

  private applyFeed(): void {
    this.source?.stop();
    this.source = null;
    if (!this.ctx || !this.preGain) return;
    if (this.feed === "dead") {
      this.preGain.gain.setTargetAtTime(0.0001, this.ctx.currentTime, 0.03);
      return;
    }
    this.preGain.gain.setTargetAtTime(1, this.ctx.currentTime, 0.02);
    this.source = this.loop(this.feed);
    this.routeOutputs();
  }

  private routeOutputs(): void {
    const ctx = this.ctx;
    if (!ctx || !this.speakerGain || !this.musicGain) return;
    const onBreak = this.running && this.state.mode === "break";
    const now = ctx.currentTime;
    this.speakerGain.gain.setTargetAtTime(onBreak ? 0.0001 : 0.75, now, 0.05);
    this.musicGain.gain.setTargetAtTime(onBreak ? 0.45 : 0.0001, now, 0.08);
  }

  stop(): void {
    this.running = false;
    window.clearInterval(this.timer);
    this.silenceOutputs();
    this.emit(-60);
  }

  private silenceOutputs(): void {
    const ctx = this.ctx;
    if (!ctx || !this.speakerGain || !this.musicGain) return;
    const now = ctx.currentTime;
    this.speakerGain.gain.setTargetAtTime(0.0001, now, 0.03);
    this.musicGain.gain.setTargetAtTime(0.0001, now, 0.03);
  }
}
