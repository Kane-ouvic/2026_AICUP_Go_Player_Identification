#!/bin/bash
# usage: dl_range.sh <url> <out-file> <first-byte> <last-byte> <fetchlog>
# Downloads bytes [first,last] of <url> into <out-file> (resumable: appends from current size), anonymous GET.
set -u
U=$1; F=$2; A=$3; B=$4; LOG=$5
want=$((B - A + 1))
for i in $(seq 1 30); do
  have=$(stat -c %s "$F" 2>/dev/null || echo 0)
  [ "$have" -ge "$want" ] && break
  curl -sS -L --fail --connect-timeout 30 --speed-limit 20000 --speed-time 120 -r "$((A + have))-$B" "$U" >> "$F" || sleep 10
done
have=$(stat -c %s "$F" 2>/dev/null || echo 0)
echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $U bytes=$A-$B file=$(basename "$F") size=$have want=$want" >> "$LOG"
