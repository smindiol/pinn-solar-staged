#!/usr/bin/env bash
# Run on the workstation before launching E12: the copied E11 chain (lab/MANIFEST.sha256) must be byte-identical
# both here and in the workstation tree E11 ran from. Exit 0 only when every file matches in both.
set -euo pipefail
LAB=$(cd "$(dirname "$0")" && pwd)
WS_NIGHTLAB=${WS_NIGHTLAB:-$HOME/smindiola/nightlab}
# The paired-physics pilot directory has another name on the workstation.
WS_PILOT=${WS_PILOT:-VMP22_pareado_fisica150}

echo "== lab copy against its manifest"
(cd "$LAB" && sha256sum -c --quiet MANIFEST.sha256) && echo "lab: all files match"

echo "== workstation tree $WS_NIGHTLAB against the manifest"
fail=0
while read -r sum path; do
  ws_path=${path/#VMP22_fisica_pareada\//$WS_PILOT/}
  f="$WS_NIGHTLAB/$ws_path"
  if [ ! -f "$f" ]; then echo "MISSING $ws_path"; fail=1; continue; fi
  got=$(sha256sum "$f" | cut -d' ' -f1)
  [ "$got" = "$sum" ] || { echo "DIFFERS $ws_path"; fail=1; }
done < "$LAB/MANIFEST.sha256"
[ $fail -eq 0 ] && echo "workstation: all files match" || { echo "workstation: differences found"; exit 1; }
