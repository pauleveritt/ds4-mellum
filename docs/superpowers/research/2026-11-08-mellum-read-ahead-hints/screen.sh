#!/bin/bash
# Read-ahead hint screen: SCREEN_HINT=0 / 8 / 4, phase C's workload, MXFP4 at 815 slots, page cache dropped before each run.
set -u
R=/Users/pauleveritt/projects/pauleveritt/ds4-mellum/.worktrees/read-ahead
E=$R/docs/superpowers/research/2026-11-08-mellum-read-ahead-hints
MX=/Users/pauleveritt/.cache/huggingface/hub/models--JetBrains--Mellum2.1-12B-A2.5B-Thinking-GGUF/snapshots/4159d684ffdb09ba89dc2a58feb3e75c54eef036/Mellum2.1-12B-A2.5B-Thinking-MXFP4_MOE.gguf
OUT=$E/runs
[ -e "$OUT" ] && { echo "$OUT exists"; exit 1; }
mkdir -p "$OUT"
cc -O2 -o "$OUT/drop_page_cache" "$E/drop_page_cache.c" || exit 1
git -C "$R" rev-parse HEAD > "$OUT/setup.txt"; pmset -g >> "$OUT/setup.txt"; shasum -a 256 "$R/tools/mellum_s4_measure" >> "$OUT/setup.txt"
run() { # name hint
    "$OUT/drop_page_cache" "$MX" > "$OUT/$1.drop"
    pmset -g therm > "$OUT/$1.therm"
    SCREEN_HINT=$2 "$R/tools/mellum_s4_measure" --model "$MX" --prompt "$E/workload-prompt.txt" --gen 512 --context 32768 \
        --stream-experts 815 --out "$OUT/$1.json" > "$OUT/$1.stdout" 2> "$OUT/$1.stderr"
    echo "$(date +%T) $1 rc $? $(cat "$OUT/$1.drop")"
    sleep 20
}
run warm-0 0
i=0
for h in 0 8 4 4 8 0 0 8 4; do i=$((i + 1)); run "$i-h$h" "$h"; done
echo DONE
