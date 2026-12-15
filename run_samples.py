#!/usr/bin/env python3
"""Run the pipeline on all bundled sample PDFs (tests/sanity)."""
import json, os, sys, glob
from drawing_views.config import Config
from drawing_views.pipeline import process

SAMPLES = {
    "samples/l-bracket-drawing.pdf": None,
    "samples/flange-plate-drawing.pdf": None,
    "samples/flanged-bushing-drawing.pdf": None,
    "samples/stepped-shaft-keyway-drawing.pdf": None,
    "samples/electronics-enclosure-drawing.pdf": None,
    "samples/speccapture_bracket.pdf": None,
    "samples/berkeley_problem1.pdf": {0},
    "samples/uncc_bracket.pdf": None,
    "samples/ufl_shaft_clamp.pdf": {1},
    "samples/task-drawing-elbow-engine.pdf": None,
    "samples/scanned/MS35207F.pdf": {0},
    "samples/scanned/AN500G.pdf": {0},
}
if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "runs"
    only = sys.argv[2] if len(sys.argv) > 2 else None
    extra = sorted(glob.glob("samples/synthetic_scans/*.pdf"))
    items = list(SAMPLES.items()) + [(e, None) for e in extra]
    for f, pages in items:
        if only and only not in f:
            continue
        if not os.path.exists(f):
            continue
        res = process(f, Config(debug=True), pages=pages, viz_dir=os.path.join(out, "viz"))
        stem = os.path.splitext(os.path.basename(f))[0]
        json.dump(res, open(os.path.join(out, stem + ".json"), "w"), ensure_ascii=False, indent=1)
        for p in res["pages"]:
            print(f"{stem} p{p['page']+1} [{p['method']}] views={len(p['views'])} {p['seconds']}s")
            for v in p["views"]:
                print(f"    V{v['id']} {v['bbox_pt']} {v['label'][:40]!r} {v['flags']}")
