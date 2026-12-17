# Both valid blocks together: python3 -I pooled.py (the first run of each block, warm-0, is dropped)
import glob, json, os, statistics as st
r = {}
for d in ("runs", "runs-2"):
    for f in glob.glob(d + "/*-h*.json"):
        t = json.load(open(f))["tokens"]
        h = int(os.path.basename(f)[:-5].split("h")[-1])
        r.setdefault((d, h), []).append((len(t) - 1) / (sum(x["ns"] for x in t[1:]) / 1e9))
for k, v in sorted(r.items()):
    print(k, "n", len(v), "median %.2f" % st.median(v), "range %.2f-%.2f" % (min(v), max(v)))
for h in (0, 8):
    v = r[("runs", h)] + r[("runs-2", h)]
    print("pooled hint", h, "n", len(v), "median %.2f" % st.median(v), "range %.2f-%.2f" % (min(v), max(v)))
