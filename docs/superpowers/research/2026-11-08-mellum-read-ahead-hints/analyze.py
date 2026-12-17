# Recomputes the screen's table: python3 -I analyze.py
import glob, json, os, re, statistics as st
rows = {}
ids = {}
for f in sorted(glob.glob(os.environ.get("RUNS", "runs") + "/*.json")):
    name = os.path.basename(f)[:-5]
    d = json.load(open(f))
    t = d["tokens"]
    tps = (len(t) - 1) / (sum(x["ns"] for x in t[1:]) / 1e9)
    e = open(f[:-5] + ".stderr").read()
    m = re.search(r"screen_hint stops (\d+) issued (\d+) cached (\d+) busy (\d+)", e)
    hint = int(name.split("h")[-1]) if "-h" in name else 0
    ids[name] = [x["id"] for x in t]
    print(f"{name:7s} decode {tps:6.2f} t/s  ttft {d['ttft_ns']/1e9:5.2f}s  stops/tok {d['stops']/len(t):6.2f}  loads/tok {d['loads']/len(t):6.2f}  hint {m.groups() if m else '-'}")
    if name != "warm-0":
        rows.setdefault(hint, []).append((tps, d["stops"] / len(t), d["loads"] / len(t)))
for h, r in sorted(rows.items()):
    print(f"hint {h}: n={len(r)} median decode {st.median(x[0] for x in r):.2f} ({min(x[0] for x in r):.2f}-{max(x[0] for x in r):.2f}) stops/tok {st.median(x[1] for x in r):.2f} loads/tok {st.median(x[2] for x in r):.2f}")
ref = ids["warm-0"]
print("generated ids equal to warm-0:", all(v == ref for k, v in ids.items()), "of", len(ids))
