"""per-sample summary: views, unresolved conflicts, excluded annotations"""
import json, glob, os, sys
tot = dict(vec_views=0, vec_bad=0, ras_views=0, ras_bad=0)
rows = []
for f in sorted(glob.glob(sys.argv[1] + "/*.json")):
    r = json.load(open(f))
    if "pages" not in r:
        continue
    for pg in r["pages"]:
        n = len(pg["views"]); bad = sum(1 for v in pg["views"] if "main_bbox_unresolved_conflict" in v["flags"])
        exc = sum(1 for v in pg["views"] if v.get("excluded_annotations"))
        k = "vec" if pg["method"] == "vector" else "ras"
        tot[k + "_views"] += n; tot[k + "_bad"] += bad
        rows.append(f"{os.path.basename(f)[:-5]:34s} p{pg['page'] + 1:<2d} {pg['method']:7s} views={n} unresolved={bad} own_annotation_excluded={exc}")
print("\n".join(rows)); print(tot)
