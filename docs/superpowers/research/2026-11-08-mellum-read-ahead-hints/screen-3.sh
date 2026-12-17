#!/bin/bash
# Third block, same as the second (0 against 8, ABBA x 3, n = 6 each), with the other work gone and a process snapshot before and after each run.
set -u
R=/Users/pauleveritt/projects/pauleveritt/ds4-mellum/.worktrees/read-ahead
E=$R/docs/superpowers/research/2026-11-08-mellum-read-ahead-hints
MX=/Users/pauleveritt/.cache/huggingface/hub/models--JetBrains--Mellum2.1-12B-A2.5B-Thinking-GGUF/snapshots/4159d684ffdb09ba89dc2a58feb3e75c54eef036/Mellum2.1-12B-A2.5B-Thinking-MXFP4_MOE.gguf
OUT=$E/runs-3
cd "$R" || exit 1
[ -e "$OUT" ] && { echo "$OUT exists"; exit 1; }
mkdir -p "$OUT"
cc -O2 -o "$OUT/drop_page_cache" "$E/drop_page_cache.c" || exit 1
git -C "$R" rev-parse HEAD > "$OUT/setup.txt"; pmset -g >> "$OUT/setup.txt"; shasum -a 256 "$R/tools/mellum_s4_measure" >> "$OUT/setup.txt"
run() { # name hint
    ps -Ao pcpu,pmem,etime,command -r | head -12 | cut -c1-150 > "$OUT/$1.ps-before"; uptime >> "$OUT/$1.ps-before"
    "$OUT/drop_page_cache" "$MX" > "$OUT/$1.drop"
    pmset -g therm > "$OUT/$1.therm"
    SCREEN_HINT=$2 "$R/tools/mellum_s4_measure" --model "$MX" --prompt "$E/workload-prompt.txt" --gen 512 --context 32768 \
        --stream-experts 815 --out "$OUT/$1.json" > "$OUT/$1.stdout" 2> "$OUT/$1.stderr"
    rc=$?
    ps -Ao pcpu,pmem,etime,command -r | head -12 | cut -c1-150 > "$OUT/$1.ps-after"; uptime >> "$OUT/$1.ps-after"
    echo "$(date +%T) $1 rc $rc $(cat "$OUT/$1.drop")"
    sleep 20
}
run warm-0 0
i=0
for h in 0 8 8 0 0 8 8 0 0 8 8 0; do i=$((i + 1)); run "$i-h$h" "$h"; done
echo DONE
