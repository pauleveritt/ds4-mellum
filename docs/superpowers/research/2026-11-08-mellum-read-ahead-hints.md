# Read-ahead hints for Mellum's next-layer experts: a screen, +11.8% on a quiet M5

**Honesty header.** Measured: decode speed of phase C's workload (2,686-token prompt, 512 tokens) on one M5 Max, MXFP4
streamed at 815 slots (2.5 GiB), page cache dropped before each run, hints off against the top 4 or top 8 predicted
experts. Three blocks: n = 3 per arm, n = 6 and n = 6. **Block 3, the only one on a nearly idle machine, shows top 8 at
44.55 t/s against 39.84 (+11.8%), with no overlap between the arms.** It was not preregistered. Conjecture: that the
other work on the machine caused block 2's spread. Not shown: any other prompt, cache size, GGUF or machine; the iMac
did not run this. The patch is a screen (`hint.patch`), not product code.

## What ran

After antirez's `kimi-k3` `0426d00`. At each stop at layer L, `mellum_screen_hint` runs L's `FFN_NORM` through layer
L+1's F32 router on the CPU, takes the top N, skips experts already in the expert cache, and asks macOS to read the
rest (`F_RDADVISE`, on a dispatch queue, one forecast outstanding). The exact router still picks the experts, so a
wrong hint costs only a wasted read.

```
docs/superpowers/research/2026-11-08-mellum-read-ahead-hints/screen.sh      # block 1: 0 8 4 4 8 0 0 8 4
docs/superpowers/research/2026-11-08-mellum-read-ahead-hints/screen-2.sh    # block 2: 0 8 8 0, three times
docs/superpowers/research/2026-11-08-mellum-read-ahead-hints/screen-3.sh    # block 3: block 2 again, same binary, with ps logs
python3 -I analyze.py; RUNS=runs-2 python3 -I analyze.py; RUNS=runs-3 python3 -I analyze.py; python3 -I pooled.py   # in that directory
DS4_TEST_MELLUM_MODEL=$MX SCREEN_HINT=8 ./ds4_test --mellum-stream-identity
```

`drop_page_cache.c` empties the file's page cache before each run (resident share 0.00% after, in every `.drop` file);
without it, wrongly hinted pages left by one run would speed up the next. Decode is (n - 1) / the summed ns of tokens
1-511. Each block's first run (`warm-0`) is dropped. `runs-2-failed-wrong-cwd/` is a first attempt at block 2 that ran
from the wrong directory and failed at startup; its runner's `rc` field did not show that.

## Results

| block | hints | n | decode t/s, median (range) |
|---|---|---|---|
| 1 | off | 3 | 38.61 (32.54-39.43) |
| 1 | top 4 | 3 | 42.07 (41.87-42.11) |
| 1 | top 8 | 3 | 43.37 (34.15-44.77) |
| 2 | off | 6 | 37.96 (31.48-39.61) |
| 2 | top 8 | 6 | 36.48 (34.61-41.05) |
| 1+2 | off | 9 | 38.05 (31.48-39.61) |
| 1+2 | top 8 | 9 | 36.80 (34.15-44.77) |
| 3 (quiet) | off | 6 | 39.84 (39.77-39.88) |
| 3 (quiet) | top 8 | 6 | 44.55 (42.98-44.82) |

- Same work in every run: 15.42 stops and 26.77 loads per token. Hints do not change either, as designed.
- Top 8 issued about 8,170 experts over 7,545 hinted stops; about 52,190 predictions were already cached. At most 4
  forecasts in a run were dropped as busy. A stop's hints cover about 1.08 cold experts.
- Exactness: generated ids equal in all 36 valid runs, within each block; `--mellum-stream-identity` with
  `SCREEN_HINT=8` found 0 of 8,650,752 logit words different at 6 GiB and at 64 slots.
- No thermal warning in any run.

## Findings

1. **On a quiet M5, top 8 is 11.8% faster** (44.55 / 39.84, n = 6 each, one workload). The off arm's whole range is
   0.11 t/s, and every hinted run (slowest 42.98) beats every unhinted run (fastest 39.88). Block 1 agrees (+12%).
2. **Hints are safe.** Output and logits did not change.
3. **Blocks 1 and 2 were noisy, and block 2 disagrees.** A separate `mellum-worker` session ran on this Mac during them,
   and first-token time wandered from 1.37 to 1.98 s in block 2. In block 3 that work was gone, first-token time stayed
   at 1.38-1.41 s, and an idle `llama-server` (0.1% CPU, 18.7 GB) was still up. That the work caused block 2's spread
   is the likely reading, not shown. Blocks 1 and 2 are kept, not pooled with block 3.
4. **Wasted reads were not measured.** Top 8 issues about 8,170 experts a run; how many the router then did not pick
   is not counted.

## What would falsify this

- On a quiet machine, ABBA at n >= 6 per arm with a spread of a few percent, hints at top 4 or top 8 faster or slower
  than off by more than that spread.
- `--mellum-stream-identity` differing with hints on.

## Risks

- The gain may not carry to the iMac: it spends more per read, but its GPU wait is 56% of decode and memory is short,
  so wasted reads could cost it more.
- The prediction uses scratch `FFN_NORM` at a stop, which is intact only because of the gated dispatch fix of 10-29.
- Only layers after a stop are hinted, and only one layer ahead.
