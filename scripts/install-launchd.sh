#!/bin/zsh
# Install (or reinstall) launchd agents that keep the Agent Inbox server and the
# watch loop running: they start at login and restart if they exit.
# Usage: scripts/install-launchd.sh [--uninstall]
set -e
PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
UV="$(command -v uv)"
LOGS="$HOME/Library/Logs/relay"
AGENTS="$HOME/Library/LaunchAgents"
UID_="$(id -u)"
mkdir -p "$LOGS" "$AGENTS"

plist() {  # label, log name, args...
  local label="$1" log="$2"; shift 2
  local args=""; for a in "$@"; do args+="      <string>$a</string>\n"; done
  cat <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$label</string>
  <key>ProgramArguments</key><array>
      <string>$UV</string>
$(printf "$args")  </array>
  <key>WorkingDirectory</key><string>$PROJECT</string>
  <key>EnvironmentVariables</key><dict>
    <key>PATH</key><string>$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin</string>
    <key>HOME</key><string>$HOME</string>
  </dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>30</integer>
  <key>StandardOutPath</key><string>$LOGS/$log.log</string>
  <key>StandardErrorPath</key><string>$LOGS/$log.err.log</string>
</dict></plist>
PLIST
}

for label in ai.relay.server ai.relay.watch; do
  launchctl bootout "gui/$UID_/$label" 2>/dev/null || true
done
if [[ "$1" == "--uninstall" ]]; then
  rm -f "$AGENTS/ai.relay.server.plist" "$AGENTS/ai.relay.watch.plist"; echo "uninstalled"; exit 0
fi
plist ai.relay.server server run langgraph dev --no-browser --port 2024 > "$AGENTS/ai.relay.server.plist"
plist ai.relay.watch  watch  run relay watch loop --interval 1    > "$AGENTS/ai.relay.watch.plist"
launchctl bootstrap "gui/$UID_" "$AGENTS/ai.relay.server.plist"
launchctl bootstrap "gui/$UID_" "$AGENTS/ai.relay.watch.plist"
echo "installed; logs in $LOGS"
launchctl list | grep ai.relay
