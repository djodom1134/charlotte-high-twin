#!/bin/zsh
# Double-click to open the campus. Close this window to stop it.
cd "${0:A:h}"; port=8765
while nc -z 127.0.0.1 $port 2>/dev/null; do port=$((port+1)); done
(sleep 1; open "http://127.0.0.1:$port/") &
python3 -m http.server $port --bind 127.0.0.1
