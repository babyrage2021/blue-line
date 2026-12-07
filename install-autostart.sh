#!/usr/bin/env bash
# Run once. Blue Line then starts when you log in to the desktop.
# A second start does nothing if one is already running.

root="$(dirname "$(readlink -f "$0")")"
chmod +x "$root/start-blue-line.sh"

dest="${XDG_CONFIG_HOME:-$HOME/.config}/autostart"
mkdir -p "$dest"
cat > "$dest/blue-line.desktop" << EOF
[Desktop Entry]
Type=Application
Name=Blue Line
Comment=Mute Blues commercials and play Spotify
Exec=$root/start-blue-line.sh
X-GNOME-Autostart-enabled=true
X-GNOME-Autostart-Delay=20
Terminal=false
EOF

echo "Autostart installed: $dest/blue-line.desktop"
echo "It starts about 20 seconds after you log in."
echo "If Blue Line is already running, another start is stopped."
