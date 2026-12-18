#!/usr/bin/env bash
# run.sh [CORE] [PASSES]: build the harness against exactcover 0.3.0, 0.3.1 and this checkout,
# then time every workload, each version in its own process pinned to CPU CORE (Linux `taskset`),
# in PASSES passes that alternate the version order. Appends one JSON line per run to
# work/times.jsonl; score.py summarises them.
set -euo pipefail
CORE=${1:-0}; PASSES=${2:-6}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel)
WORK=$HERE/work
mkdir -p "$WORK"
HEAD_VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' "$REPO/Cargo.toml" | head -1)

build() { # LABEL SRC: the harness crate with its exactcover path pointing at SRC
  local dir=$WORK/bench-$1
  mkdir -p "$dir"
  sed "s#path = \"../../..\"#path = \"$2\"#" "$HERE/rust/Cargo.toml" > "$dir/Cargo.toml"
  ln -sfn "$HERE/rust/src" "$dir/src"
  cargo build --release --quiet --manifest-path "$dir/Cargo.toml" --target-dir "$WORK/target-$1"
}
for tag in v0.3.0 v0.3.1; do
  rm -rf "$WORK/src-$tag"; mkdir -p "$WORK/src-$tag"
  git -C "$REPO" archive "$tag" | tar -x -C "$WORK/src-$tag"
  build "${tag#v}" "$WORK/src-$tag"
done
build head "$REPO"
VERSIONS="0.3.0 0.3.1 head"
bin() { echo "$WORK/target-$1/release/exactcover-zonal-bench"; }
pin() { if command -v taskset > /dev/null; then taskset -c "$CORE" "$@"; else "$@"; fi; }

CELLS=""
for w in push_all zones64 zones4 strips4096 slices4096; do
  for d in f32temp u16refl f64wide f32edge f32full; do CELLS="$CELLS $w:$d"; done
done
CELLS="$CELLS batch:f32temp"
GUARDS="push_all:f32sentinel zones4:f32sentinel zones64:f32zonestart zones4:f32zonestart push_all:f64full zones4:f64full"

OUT=$WORK/times.jsonl
: > "$OUT"
cpu=$( (grep -m1 "model name" /proc/cpuinfo 2>/dev/null | cut -d: -f2 || sysctl -n machdep.cpu.brand_string) | sed 's/^ *//')
echo "{\"cpu\": \"$cpu\", \"core\": \"$CORE\", \"passes\": $PASSES, \"date\": \"$(date -u +%FT%TZ)\", \"commit\": \"$(git -C "$REPO" rev-parse --short HEAD)\"}" >> "$OUT"
for v in $VERSIONS; do
  label=$v; [ "$v" = head ] && label=$HEAD_VERSION
  echo "{\"sizeof\": $("$(bin "$v")" sizeof), \"version\": \"$v\", \"label\": \"$label\"}" >> "$OUT"
done
for cell in $CELLS $GUARDS; do
  w=${cell%%:*}; d=${cell##*:}; reps=41; [ "$w" = batch ] && reps=15
  for pass in $(seq 1 "$PASSES"); do
    if [ $((pass % 2)) = 1 ]; then order="0.3.0 0.3.1 head"; else order="head 0.3.1 0.3.0"; fi
    for v in $order; do
      line=$(pin "$(bin "$v")" time "$w" "$d" "$reps")
      echo "{\"version\": \"$v\", \"workload\": \"$w\", \"dataset\": \"$d\", \"pass\": $pass, ${line#\{}" >> "$OUT"
    done
  done
  echo "timed $w $d" >&2
done
