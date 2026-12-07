# Blue Line

Blue Line watches a hockey broadcast in Brave and, when the on-screen scoreboard leaves, mutes that audio and hands the SPDIF receiver to the Spotify desktop app. The picture stays on HDMI. Game audio is a low-latency PulseAudio tap, so lip sync stays intact while the game is on.

Spotify is controlled with the desktop app (`playerctl` / MPRIS), not the Spotify Web API. There is no Spotify client id or client secret in this project.

The Linux program is `public/blue-line.py`. This repo also has a Vite preview that plays a synthetic game / silence / commercial model in the browser. That model is a demo. It is not the decision the Linux program makes.

![Blue Line preview during a simulated break](screenshots/break.png)

## How scoreboard detection works

The watcher needs an X11 session (Cinnamon on Linux Mint is the setup it was built for). It finds the Brave window with `xdotool` and grabs pixels with libX11.

On a few frames of that window it looks for a stable bar along the top: a graphic that holds still, with a small region that keeps changing (the clock). It ignores the middle of the picture, a bar at the bottom, a frozen frame, and a still photo or logo banner. The box it locks is saved as fractions of the frame. Later frames are compared to that template. Pixels that stay put count; the clock is masked out so a ticking time does not look like the graphic left.

Two other marks count as the game even before that template is solid:

- a ticking clock inside the top band
- the Blue Note corner mark, matched against the small ink template in `public/note-logo.npz`

`Spotter` waits until one of those has been seen. While the score stays above the hold threshold, the receiver stays on the game, including when the sound is music. After the score has been low for about 2.5 seconds, Brave's tap is muted and Spotify plays. When the graphic comes back, Spotify pauses and the game tap is unmuted.

Saved commercials and silence do not make that decision. The panel can still store a clip, and a break can leave a fingerprint in the local library, but `Spotter.step` does not read them. The silence and intermission controls in the panel are stored in the config and are not consulted by the switch.

## Features

- Finds the top scoreboard without a hand-drawn box
- Keeps video on HDMI and game audio on SPDIF through a PulseAudio null sink and loopback
- Mutes only that loopback during a break, so Spotify can use the receiver at the same time
- Parks Spotify on the SPDIF sink if it lands on HDMI or on the game tap
- Pauses and resumes Spotify with `playerctl`, falling back to MPRIS over D-Bus
- LAN control panel on port 8770 (force game, force Spotify, save or forget a clip, see the locked crop)
- Starts at login via a desktop autostart entry, and a second start is ignored
- Browser preview of a break, with a download link for `blue-line.py`

## Requirements

- Linux with PulseAudio (`pactl`, `parec`) and an X11 session. Wayland cannot supply the picture grab. A missing `libX11.so.6` leaves audio capture running without the scoreboard.
- The Spotify desktop app already open
- The game stream full screen in Brave (the default watched app; others can be listed in config)
- An SPDIF / IEC958 sink for the receiver. `setup` picks a sink whose name contains `iec958`, `spdif`, or `digital`. If it cannot tell, set `spdif_sink` yourself.

```bash
sudo apt install python3-numpy pulseaudio-utils playerctl xdotool
```

`python3-numpy` is required. `pulseaudio-utils` provides `pactl` and `parec`. `playerctl` drives Spotify. `xdotool` finds the Brave window. `dbus-send` is used only if `playerctl` cannot reach Spotify.

The browser preview needs Node.js 22 and the packages in `package.json`. It does not need the audio hardware.

## Install and usage

From the repo root, on the machine that plays the game:

```bash
python3 public/blue-line.py setup
python3 public/blue-line.py run
```

`setup` writes the chosen sink into the config and adds a desktop entry. `run` moves Brave onto a tap named `blue_line_game`, loops that tap to SPDIF at 20 ms, and listens.

Or:

```bash
bash start-blue-line.sh
```

That script does nothing if `blue-line.py run` is already running. It is what login autostart calls:

```bash
bash install-autostart.sh
```

The desktop entry waits about 20 seconds after login.

If audio gets stuck:

```bash
python3 public/blue-line.py stop
```

That unmutes the tap, moves Brave back to SPDIF, and unloads the null sink and loopback.

Other commands:

```bash
python3 public/blue-line.py test    # fingerprint self-check, no audio hardware
python3 public/blue-line.py ads     # list clips saved on this machine
python3 public/blue-line.py mark --seconds 30 --name "Spot"
python3 public/blue-line.py forget <slug>
```

`mark` talks to a panel that is already running on this machine. Clips live under `$XDG_DATA_HOME/blue-line` (default `~/.local/share/blue-line`) and are not in this repo.

If the crop in the panel is black, turn off hardware acceleration in Brave. The scoreboard cannot be seen in a black grab. Audio still runs.

### Panel

While `run` is up, the panel listens on `0.0.0.0:8770` with no authentication. On this PC, or from another computer on a trusted home network, open `http://THIS-PC:8770`. Anyone who can reach that port can mute the game, start Spotify, and save a clip of the broadcast audio. Do not forward the port to the internet.

### Preview

```bash
npm install
npm run dev
```

The dev server listens on port 8080. `npm test` runs the Node script tests. The switcher tests are `python3 -m unittest tools/test_blue_line.py` (numpy required).

### Optional SSH helper

`enable-putty-ssh.sh` installs OpenSSH, allows password login, and opens the SSH service on the firewall if one is active. It is a home-lab convenience for PuTTY. Do not run it on a machine exposed to the internet.

## Configuration

Runtime config is `~/.config/blue-line/config.json` (`$XDG_CONFIG_HOME/blue-line/config.json`). It is not checked in. `config.example.json` is the default set `setup` starts from. Keys the switch actually uses:

| Key | Role |
| --- | --- |
| `spdif_sink` | PulseAudio sink name, or `auto` |
| `latency_msec` | Loopback latency. Default 20 |
| `panel_port` | Panel port. Default 8770 |
| `apps` | Process name substrings to move onto the game tap. Default `["brave"]` |
| `spotify_player` | `playerctl` player name. Default `spotify` |
| `bug_hold_threshold` | Score at or above this counts as the scoreboard. Default 0.62 |
| `bug_auto` | Search for the bar instead of keeping only the saved region |

`match_threshold`, `silence_rms`, `silence_seconds`, `catch_intermission`, and the visual-match keys are stored and shown in the panel. The current `Spotter` does not use them to change mode.

Copy the example, edit it, and leave it in the config directory:

```bash
mkdir -p ~/.config/blue-line
cp config.example.json ~/.config/blue-line/config.json
```

The preview's auth flag is `.grok/app-env.json` (`VITE_AUTH_ENABLED` is `false`). Broker credentials, if you ever turn auth on, come from the environment. See `.env.example`. Do not commit a filled-in `.env`.

## Architecture

```
Brave window (X11)
    xdotool + libX11 grab
        ScorebugEye
            find a top bar, ticking clock, or Blue Note mark
            lock a template
        Spotter
            bar present -> game
            bar gone ~2.5s -> break
        Router (PulseAudio)
            move Brave to null sink blue_line_game
            loop that monitor to the SPDIF sink
            mute the loopback on a break
            keep Spotify on SPDIF
        Spotify
            playerctl play / pause, else MPRIS
        PanelServer
            HTTP :8770, status, force, save clip

Browser preview (Vite, TanStack Start)
    src/lib/break-detector.ts   synthetic audio model
    src/lib/booth.ts            demo playback
    src/routes/index.tsx        the page
```

`public/blue-line.py` is one file so the panel can offer it as a download. Tests are `tools/test_blue_line.py`. They do not need a display or a sound card.

## What this repo does not include

Broadcast frames and team artwork used while the detector was being built are not part of the tree. The only team-mark data that ships is `public/note-logo.npz`, a 48×58 ink mask the corner-mark check correlates against. The share image `public/og.jpg` and `public/favicon.svg` are original title art for this project.

Local learned commercials, the live config, and any Spotify account stay on the machine that runs Blue Line.
