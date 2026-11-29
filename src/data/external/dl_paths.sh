#!/bin/bash
# usage: dl_paths.sh <tsv: url \t relpath ...> <dest-root> <parallel> <fetchlog>   (keeps relpath layout)
set -u
LIST=$1; export DEST=$2; PAR=$3; export FETCHLOG=$4
cut -f1,2 "$LIST" | xargs -P "$PAR" -n 2 bash -c '
u="$0"; f="$DEST/$1"; mkdir -p "$(dirname "$f")"
for i in 1 2 3 4; do
  curl -sS -L --fail --retry 5 --retry-delay 5 --connect-timeout 30 -C - -o "$f" "$u" && break
  sleep 10
done
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $u $(stat -c %s "$f" 2>/dev/null)" >> "$FETCHLOG"
'
