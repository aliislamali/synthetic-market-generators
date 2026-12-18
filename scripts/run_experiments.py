"""Run every experiment and write results/results.json (+ a markdown summary)."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mktgen import experiment, report  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--quick", action="store_true", help="tiny smoke run (CI)")
ap.add_argument("--out", default="results/results.json")
ap.add_argument("--cache", default=None, help="directory for per-task results, so an interrupted run resumes")
a = ap.parse_args()

res = experiment.run(seeds=range(a.seeds), workers=a.workers, quick=a.quick, cache_dir=a.cache,
                     curve_seeds=(0,) if a.quick else (0, 1))
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
with open(a.out, "w") as f:
    json.dump(res, f)
md = report.summary_markdown(res)
with open(os.path.join(os.path.dirname(os.path.abspath(a.out)), "summary_table.md"), "w") as f:
    f.write(md)
print(md)
print(f"done in {res['elapsed_seconds']:.0f}s")
