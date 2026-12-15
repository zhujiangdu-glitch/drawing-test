import json, sys
r = json.load(open(sys.argv[1]))
for pg in r["pages"]:
    for v in pg["views"]:
        if v["conflicts"] or v["resolution_actions"]:
            print(f"p{pg['page']} V{v['id']} {v['label'][:25]!r} main={v['bbox_pt']}")
            for c in v["conflicts"]: print("   CONFLICT", c)
            for a in v["resolution_actions"]: print("   ACTION", a)
