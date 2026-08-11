#!/usr/bin/env python3
"""Check the archive extracted completely and the maths still holds.

    python verify_install.py
"""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REQUIRED = ["rubric.yaml", "README.md", "pyproject.toml",
            "src/exposure_select/__init__.py", "src/exposure_select/cli.py",
            "src/exposure_select/rubric.py", "src/exposure_select/ingest.py",
            "src/exposure_select/enrich.py", "src/exposure_select/tier0.py",
            "src/exposure_select/rubric_score.py", "src/exposure_select/geometry.py",
            "src/exposure_select/metric.py", "src/exposure_select/select.py",
            "src/exposure_select/report.py", "src/exposure_select/__main__.py",
            "src/exposure_select/measurement.py", "src/exposure_select/reliability.py",
            "src/exposure_select/ablation.py", "src/exposure_select/claims.py",
            "src/exposure_select/triage.py", "src/exposure_select/qualify.py",
            "src/exposure_select/robust.py", "src/exposure_select/compare.py",
            "src/exposure_select/sensitivity.py",
            "src/exposure_select/store.py", "src/exposure_select/interactions.py",
            "src/exposure_select/pipeline.py", "src/exposure_select/evidence.py",
            "tests/test_all.py",
            "run.py", "serve.py", "web/index.html", "_bootstrap.py", "pack.sh",
            ]

FLAT = not (ROOT / "src").is_dir()
if FLAT:
    # A flattened archive keeps data/ but loses src/exposure_select/, so only
    # src paths collapse to bare filenames — and the package markers vanish.
    required = [Path(f).name if f.startswith("src/") else f for f in REQUIRED
                if Path(f).name not in ("__init__.py", "__main__.py")]
    required = ["test_all.py" if f == "tests/test_all.py" else f for f in required]
else:
    required = list(REQUIRED)
missing = [f for f in required if not (ROOT / f).exists()]

# Data files are located by search, never by hard-coded folder — that mismatch
# is exactly what made the v3 artifact fail its own verification.
sys.path.insert(0, str(ROOT))
from _bootstrap import resolve_asset  # noqa: E402
try:
    sample = resolve_asset("sample_applications.csv", ROOT)
except FileNotFoundError as exc:
    missing.append(str(exc))
    sample = None
if missing:
    print("MISSING FILES — the archive did not extract completely:")
    for m in missing:
        print("  ", m)
    sys.exit(1)
print(f"files: all {len(required)} present" + (" (flat layout)" if FLAT else "")
      + f"; sample data at {sample.relative_to(ROOT)}")

from _bootstrap import ensure_importable  # noqa: E402

for dep in ("numpy", "yaml", "requests", "pypdf"):
    try:
        importlib.import_module(dep)
    except ImportError:
        print(f"MISSING DEPENDENCY: {dep} — run `pip install numpy pyyaml requests pypdf`")
        sys.exit(1)
print("dependencies: numpy, pyyaml, requests, pypdf present")

how = ensure_importable(ROOT)
for mod in ("rubric", "ingest", "enrich", "tier0", "rubric_score", "geometry",
            "metric", "select", "report", "cli", "measurement", "reliability",
            "ablation", "evidence"):
    importlib.import_module(f"exposure_select.{mod}")
print(f"imports: all modules load ({how})")

sys.path.insert(0, str(ROOT / "tests"))
import test_all  # noqa: E402

fns = [(n, f) for n, f in sorted(vars(test_all).items())
       if n.startswith("test_") and callable(f)]
bad = []
for name, fn in fns:
    try:
        fn()
    except Exception as e:
        bad.append(f"{name}: {type(e).__name__}: {e}")
print(f"tests: {len(fns)-len(bad)}/{len(fns)} passed")
for b in bad:
    print("  FAIL", b)
sys.exit(1 if bad else 0)
