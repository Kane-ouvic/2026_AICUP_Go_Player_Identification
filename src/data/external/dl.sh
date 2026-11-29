#!/bin/bash
# usage: dl.sh <url-list> <dest-dir> <parallel> <fetchlog>   (anonymous GETs, resume, retry; logs fetch time per file)
set -u
LIST=$1; DEST=$2; PAR=${3:-2}
mkdir -p "$DEST"
export DEST FETCHLOG=${4:?fetchlog}
xargs -P "$PAR" -n 1 bash -c '
u="$0"; f="$DEST/$(basename "$u")"
for i in 1 2 3; do
  curl -sS -L --fail --retry 5 --retry-delay 5 --connect-timeout 30 -C - -o "$f" "$u" && break
  sleep 5
done
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $u $(stat -c %s "$f" 2>/dev/null)" >> "$FETCHLOG"
' < "$LIST"
