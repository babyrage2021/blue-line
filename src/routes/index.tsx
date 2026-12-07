import { createFileRoute } from "@tanstack/react-router";
import { Download, Pause, Play } from "lucide-react";
import { useEffect, useRef, useState, type RefObject } from "react";
import { Booth, type BoothSnap, type Feed } from "@/lib/booth";

export const Route = createFileRoute("/")({ component: Home });

const IDLE: BoothSnap = {
  feed: "game",
  mode: "game",
  reason: "warmup",
  db: -60,
  running: false,
  mutedGame: false,
  music: false,
};

function clockLabel(total: number): string {
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${m}:${s.toString().padStart(2, "0")}`;
}

function reasonCopy(snap: BoothSnap): string {
  if (!snap.running) return "Start it and the model listens the way the Mint script does.";
  if (snap.reason === "dead-air") return "Dead air. The game tap is muted and music takes the speakers.";
  if (snap.reason === "commercial") return "Compressed spot. Same handoff a saved commercial gets.";
  if (snap.reason === "warmup") return "Learning how loud the rink is.";
  return "Crowd and the puck. Spotify is paused, the game has the speakers.";
}

function Home() {
  const boothRef = useRef<Booth | null>(null);
  const [snap, setSnap] = useState<BoothSnap>(IDLE);
  const [clock, setClock] = useState(12 * 60 + 8);
  const onBreak = snap.running && snap.mode === "break";

  useEffect(() => {
    const booth = new Booth(setSnap);
    boothRef.current = booth;
    return () => booth.dispose();
  }, []);

  useEffect(() => {
    if (!snap.running || onBreak) return;
    const id = window.setInterval(() => {
      setClock((value) => (value > 0 ? value - 1 : 12 * 60));
    }, 1000);
    return () => window.clearInterval(id);
  }, [snap.running, onBreak]);

  const meter = Math.max(6, Math.min(100, ((snap.db + 48) / 40) * 100));

  return (
    <main className="mx-auto flex w-full max-w-5xl flex-col gap-6 px-4 py-6 sm:px-6 sm:py-10">
      <header className="flex flex-col gap-2">
        <p className="display text-sm text-gold">Blue Note+ · Brave · SPDIF</p>
        <h1 className="display text-5xl text-ink sm:text-6xl">Blue Line</h1>
        <p className="max-w-xl text-lg text-muted">
          When the scoreboard leaves, Spotify takes the receiver. The picture stays on HDMI.
        </p>
      </header>

      <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1.4fr)_minmax(16rem,0.8fr)]">
        <section className="flex flex-col gap-3">
          <div className="overflow-hidden rounded-2xl border border-line bg-panel p-3 sm:p-4">
            <div className="relative aspect-video overflow-hidden rounded-xl bg-ice">
              <div className="absolute inset-y-0 left-[28%] w-1.5 bg-royal" />
              <div className="absolute inset-y-0 right-[28%] w-1.5 bg-royal" />
              <div className="absolute inset-y-0 left-1/2 w-1 -translate-x-1/2 bg-navy" />
              <div className="absolute top-1/2 left-1/2 size-24 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-navy sm:size-32" />
              <div className="absolute top-1/2 left-[8%] size-16 -translate-y-1/2 rounded-full border-2 border-royal sm:size-20" />
              <div className="absolute top-1/2 right-[8%] size-16 -translate-y-1/2 rounded-full border-2 border-royal sm:size-20" />

              {onBreak ? (
                <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 bg-navy/80">
                  <p className="display text-4xl text-gold sm:text-5xl">
                    {snap.reason === "dead-air" ? "Dead air" : "Spot"}
                  </p>
                  <p className="text-sm text-ink">Picture stays up. Music has the receiver.</p>
                </div>
              ) : (
                <div className="absolute top-2 left-1/2 flex -translate-x-1/2 items-center gap-2 rounded-lg bg-navy px-2 py-1.5 sm:top-3 sm:px-3">
                  <span className="display text-lg text-gold">STL</span>
                  <span className="display text-lg text-ink">0</span>
                  <span className="px-1 text-center text-xs text-muted">
                    2ND
                    <br />
                    {clockLabel(clock)}
                  </span>
                  <span className="display text-lg text-ink">0</span>
                  <span className="display text-lg text-gold">VGK</span>
                </div>
              )}

              {!snap.running && (
                <p className="absolute right-3 bottom-3 left-3 text-sm text-navy">
                  Preview model of the switch. The download is what watches Brave.
                </p>
              )}
            </div>
          </div>

          <div className="flex flex-wrap gap-2">
            <button type="button" className="btn btn-gold" onClick={() => void boothRef.current?.playSlice()}>
              Play a break
            </button>
            <FeedButton label="Game" feed="game" boothRef={boothRef} />
            <FeedButton label="Dead air" feed="dead" boothRef={boothRef} />
            <FeedButton label="Commercial" feed="spot" boothRef={boothRef} />
            <button type="button" className="btn" onClick={() => boothRef.current?.stop()}>
              Stop
            </button>
          </div>
          <p className="sr-only" aria-live="polite">
            {onBreak ? "Spotify has the audio" : "Game audio"}
          </p>
        </section>

        <aside className="flex flex-col gap-3">
          <section className="rounded-2xl border border-line bg-panel p-4">
            <p className={`display text-5xl ${onBreak ? "text-gold" : "text-ink"}`}>{onBreak ? "Spotify" : "Game"}</p>
            <p className="mt-2 text-sm text-muted">{reasonCopy(snap)}</p>
            <div className="mt-4 h-2 overflow-hidden rounded-full bg-navy">
              <div className="h-full bg-gold" style={{ width: `${meter}%` }} />
            </div>
          </section>

          <section className="flex items-center gap-3 rounded-2xl border border-line bg-panel p-4">
            <span className="flex size-12 items-center justify-center rounded-lg bg-gold text-ink-gold">
              {snap.music ? <Play className="size-6" /> : <Pause className="size-6" />}
            </span>
            <div>
              <p className="font-semibold text-ink">Break mix</p>
              <p className="text-sm text-muted">{snap.music ? "Playing through the break" : "Paused for the game"}</p>
            </div>
          </section>

          <section className="rounded-2xl border border-line bg-panel p-4 text-sm text-muted">
            <p className="font-semibold text-ink">What trips it</p>
            <ul className="mt-2 flex flex-col gap-2">
              <li>The top scoreboard, a ticking clock in that bar, or the Blue Note mark. While any of those is on screen, the game keeps the receiver.</li>
              <li>That graphic leaving for a few seconds. Brave is muted and Spotify plays. The picture stays on HDMI.</li>
              <li>These buttons are a browser model of game noise, silence, and a compressed spot. The Linux app does not switch from that model.</li>
            </ul>
          </section>
        </aside>
      </div>

      <section className="rounded-2xl border border-line bg-panel p-4 sm:p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="display text-2xl text-ink">On the Mint box</h2>
            <p className="mt-1 max-w-xl text-sm text-muted">
              Spotify stays open. Brave is full screen. The scoreboard locks itself at the top of the picture. Video never moves. Only Brave’s audio is tapped, so muting a spot does not mute the music.
            </p>
          </div>
          <a className="btn btn-gold inline-flex items-center gap-2" href="/blue-line.py" download="blue-line.py">
            <Download className="size-4" />
            Download Blue Line
          </a>
        </div>
        <ol className="mt-4 flex list-decimal flex-col gap-2 pl-5 text-sm text-ink">
          <li>
            Install the pieces it needs:{" "}
            <code className="text-gold">sudo apt install python3-numpy pulseaudio-utils playerctl xdotool</code>
          </li>
          <li>
            Point it at the receiver, then leave it running:{" "}
            <code className="text-gold">python3 blue-line.py setup</code> and{" "}
            <code className="text-gold">python3 blue-line.py run</code>
          </li>
          <li>Leave the game full screen. The scoreboard locks by itself. Spotify starts when it leaves. If the little preview in the panel is black, turn off hardware acceleration in Brave. Audio still works without the picture.</li>
        </ol>
        <p className="mt-3 text-sm text-muted">
          If audio gets stuck, <code className="text-gold">python3 blue-line.py stop</code> puts Brave back on SPDIF. The panel opens on its own while it’s running.
        </p>
      </section>
    </main>
  );
}

function FeedButton({
  label,
  feed,
  boothRef,
}: {
  label: string;
  feed: Feed;
  boothRef: RefObject<Booth | null>;
}) {
  return (
    <button type="button" className="btn" onClick={() => void boothRef.current?.poke(feed)}>
      {label}
    </button>
  );
}
