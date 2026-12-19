#!/usr/bin/env bash
# One-time setup of a fresh Ubuntu VM (tested target: Oracle Cloud Ampere A1, Ubuntu 24.04).
# Usage:  bash setup.sh            (re-running is safe; it updates and redeploys)
set -euo pipefail

REPO=https://github.com/nithinemmadi012-arch/ragforge.git
APP_DIR=$HOME/ragforge
OLLAMA_MODEL=${OLLAMA_MODEL:-llama3.2:3b}

echo "==> Docker"
if ! command -v docker >/dev/null; then
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker "$USER"
fi

echo "==> Firewall: allow HTTP/HTTPS (Oracle's Ubuntu image blocks them in iptables)"
for port in 80 443; do
  sudo iptables -C INPUT -p tcp --dport "$port" -j ACCEPT 2>/dev/null \
    || sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport "$port" -j ACCEPT
done
sudo apt-get install -y -qq iptables-persistent >/dev/null 2>&1 || true
sudo netfilter-persistent save >/dev/null 2>&1 || true

echo "==> Code"
if [ -d "$APP_DIR/.git" ]; then git -C "$APP_DIR" pull --ff-only; else git clone "$REPO" "$APP_DIR"; fi

echo "==> Domain"
IP=$(curl -fsS https://api.ipify.org)
export RAGFORGE_DOMAIN=${RAGFORGE_DOMAIN:-${IP//./-}.sslip.io}
echo "RAGFORGE_DOMAIN=$RAGFORGE_DOMAIN" | sudo tee /etc/ragforge.env >/dev/null

echo "==> Build and start (first build takes ~10-15 min on ARM)"
cd "$APP_DIR/deploy/oracle"
sudo RAGFORGE_DOMAIN="$RAGFORGE_DOMAIN" docker compose up -d --build

echo "==> Local LLM: $OLLAMA_MODEL"
sudo docker compose exec -T ollama ollama pull "$OLLAMA_MODEL"

echo "==> Waiting for the API"
for _ in $(seq 1 60); do
  if curl -fsS "https://$RAGFORGE_DOMAIN/api/v1/health" >/dev/null 2>&1; then
    echo "Live: https://$RAGFORGE_DOMAIN/docs"
    exit 0
  fi
  sleep 5
done
echo "API not reachable over HTTPS yet. Check: sudo docker compose logs caddy api" >&2
exit 1
