#!/usr/bin/env bash
# Optional home-lab helper. Turns on OpenSSH and allows password login so PuTTY
# can reach this Linux Mint / Ubuntu / Jetson box.
# Do not run this on a machine that is reachable from the internet.
# Usage:  bash enable-putty-ssh.sh
# Re-running it is safe.

set -euo pipefail

if [[ "${EUID}" -ne 0 ]]; then
  exec sudo --preserve-env=DEBIAN_FRONTEND bash "$0" "$@"
fi

if ! command -v apt-get >/dev/null 2>&1; then
  echo "This script is for Debian, Ubuntu, Linux Mint, and Jetson." >&2
  exit 1
fi

export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y openssh-server

SSHD_CONFIG=/etc/ssh/sshd_config
DROP_DIR=/etc/ssh/sshd_config.d
DROP_FILE="${DROP_DIR}/00-putty.conf"

write_auth_lines() {
  cat << 'EOF'
# PuTTY can sign in with this account's password. Key login still works.
# Root login stays off.
PasswordAuthentication yes
PubkeyAuthentication yes
PermitRootLogin no
EOF
}

set_opt() {
  local key="$1" val="$2" file="$3"
  if grep -qE "^[[:space:]]*${key}[[:space:]]+" "$file"; then
    sed -i -E "s/^[[:space:]]*${key}[[:space:]]+.*/${key} ${val}/" "$file"
  elif grep -qE "^[[:space:]]*#[[:space:]]*${key}[[:space:]]+" "$file"; then
    sed -i -E "0,/^[[:space:]]*#[[:space:]]*${key}[[:space:]]+.*/s//${key} ${val}/" "$file"
  else
    printf '%s %s\n' "$key" "$val" >> "$file"
  fi
}

if grep -qE '^[[:space:]]*Include[[:space:]]+/etc/ssh/sshd_config\.d/\*\.conf' "$SSHD_CONFIG"; then
  mkdir -p "$DROP_DIR"
  write_auth_lines > "$DROP_FILE"
else
  set_opt PasswordAuthentication yes "$SSHD_CONFIG"
  set_opt PubkeyAuthentication yes "$SSHD_CONFIG"
  set_opt PermitRootLogin no "$SSHD_CONFIG"
fi

if ! sshd -t; then
  echo "SSH config check failed. Nothing was restarted." >&2
  exit 1
fi

svc=ssh
if ! systemctl cat ssh.service >/dev/null 2>&1; then
  svc=sshd
fi
systemctl enable "$svc"
systemctl restart "$svc"

if command -v ufw >/dev/null 2>&1 && ufw status 2>/dev/null | grep -q "Status: active"; then
  ufw allow OpenSSH
  echo "Firewall: allowed OpenSSH (port 22)."
elif command -v firewall-cmd >/dev/null 2>&1 && systemctl is-active --quiet firewalld; then
  firewall-cmd --permanent --add-service=ssh
  firewall-cmd --reload
  echo "Firewall: allowed the ssh service."
else
  echo "No active firewall. Port 22 is already reachable on this machine."
fi

login_name="${SUDO_USER:-}"
if [[ -z "$login_name" || "$login_name" == "root" ]]; then
  login_name="$(logname 2>/dev/null || true)"
fi
if [[ -z "$login_name" || "$login_name" == "root" ]]; then
  login_name="$(getent passwd 1000 | cut -d: -f1 || true)"
fi

echo
echo "SSH is on. In PuTTY:"
echo "  Port:   22"
echo "  Login:  ${login_name:-your Linux username}"
echo "  Host Name (use any of these):"
hostname -I | tr ' ' '\n' | sed '/^$/d' | sed 's/^/    /'
echo
echo "Connection type: SSH. Enter the account password when PuTTY asks."
