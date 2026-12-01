"""K39: salient-tier allocation stats from a --sal-rd dump manifest
(columns + width by sublayer type and depth; salient weight fraction)."""
import json, sys, re, collections
man = json.load(open(sys.argv[1] + "/manifest.json"))
tot_w = 0; sal_w = 0; wide_w = 0
by_sub = collections.defaultdict(lambda: [0, 0, 0, collections.Counter(), 0, 0])
by_depth = collections.defaultdict(lambda: [0, 0, 0])
labs = collections.Counter()
for L in man["layers"]:
    R, C = L["R"], L["C"]
    m = re.match(r"model\.layers\.(\d+)\.\w+\.(\w+)", L["layer_name"])
    d, sub = int(m.group(1)), m.group(2)
    blks = L["sr_blocks"]
    ns = sum(b[1] for b in blks); inc = sum(b[3] for b in blks)
    wide = sum(b[1] for b in blks if b[2] > 2)
    tot_w += R * C; sal_w += R * ns; wide_w += R * wide
    s = by_sub[sub]; s[0] += R * C; s[1] += R * ns; s[2] += R * wide
    for b in blks:
        labs[b[0]] += 1
        if b[1]:
            s[3][b[2]] += b[1] * R
    s[4] += len(blks); s[5] += sum(1 for b in blks if b[1] == 0)
    bd = by_depth[d // 6]; bd[0] += R * C; bd[1] += R * ns; bd[2] += R * inc
print(f"salient weight frac = {sal_w/tot_w:.4f}   (>2-bit salient frac = {wide_w/tot_w:.4f})")
print("block choice hist:", dict(labs))
print(f"{'sublayer':10s} salfrac  >2b  blocks-with-no-salient  width-mix(of salient weights)")
for k, s in by_sub.items():
    tw = sum(s[3].values()) or 1
    print(f"{k:10s} {s[1]/s[0]:.4f} {s[2]/s[0]:.4f} {s[5]}/{s[4]}  "
          + " ".join(f"{w}b:{n/tw:.2f}" for w, n in sorted(s[3].items())))
print("depth(6-layer bins) salfrac (incumbent DOML salfrac)")
for k in sorted(by_depth):
    b = by_depth[k]; print(f"  L{6*k:2d}-{6*k+5:2d}  {b[1]/b[0]:.4f}  ({b[2]/b[0]:.4f})")
