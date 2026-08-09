"""Make `import exposure_select` work no matter how the archive arrived.

Some zip/download paths flatten directory structure, delivering the modules as
loose files (geometry.py, metric.py, ...) with no `src/exposure_select/`
package around them. The modules use relative imports, so they cannot be
imported as top-level scripts in that state, and `python test_all.py` fails
with ModuleNotFoundError. That is a packaging accident, not a code defect, but
it stops the person you handed it to — which makes it your problem.

This reconstructs the package in a temp directory when it finds a flat layout,
so every entry point works either way. Import it before anything else.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

MODULES = ["rubric", "ingest", "enrich", "tier0", "rubric_score", "geometry",
           "metric", "select", "report", "cli", "measurement", "reliability",
           "ablation", "claims", "triage", "qualify", "robust", "compare",
           "store", "interactions", "pipeline", "evidence",
           "search", "research_model", "research"]


def resolve_asset(name: str, start: Path | str | None = None) -> Path:
    """Find a data file whether or not the archive kept its folders.

    v3 shipped a flattened archive in which data/sample_applications.csv sat at
    the root as sample_applications.csv. `verify_install.py` and one test looked
    only in data/, so the artifact failed its own check — 36/37, not the 37/37
    the changelog claimed. Never hard-code the folder again.
    """
    base = Path(start or __file__).resolve()
    if not base.is_dir():
        base = base.parent
    stem = Path(name).name
    for root in (base, *base.parents[:2]):
        for candidate in (root / name, root / stem, root / "data" / stem):
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(
        f"could not find {stem!r} under {base} (looked at the root, in data/, "
        f"and two levels up)")


def ensure_importable(start: Path | str | None = None) -> str:
    """`start` may be a directory or a file path (pass __file__ from a script)."""
    if start is None:
        start = Path(__file__)
    start = Path(start).resolve()
    if not start.is_dir():
        start = start.parent

    for base in (start, *start.parents[:2]):
        if (base / "src" / "exposure_select" / "__init__.py").is_file():
            sys.path.insert(0, str(base / "src"))
            return "src layout"
        if (base / "exposure_select" / "__init__.py").is_file():
            sys.path.insert(0, str(base))
            return "package at root"

    for base in (start, *start.parents[:2]):
        loose = [m for m in MODULES if (base / f"{m}.py").is_file()]
        if len(loose) >= len(MODULES) - 1:
            tmp = Path(tempfile.mkdtemp(prefix="exposure_select_pkg_"))
            pkg = tmp / "exposure_select"
            pkg.mkdir()
            (pkg / "__init__.py").write_text('__version__ = "3.0.0"\n', encoding="utf-8")
            for m in loose:
                shutil.copy2(base / f"{m}.py", pkg / f"{m}.py")
            sys.path.insert(0, str(tmp))
            return f"flat layout reconstructed at {tmp}"

    raise ModuleNotFoundError(
        "Could not locate the exposure_select modules.\n"
        f"Looked under {start} for src/exposure_select/, exposure_select/, or "
        f"loose module files.\nRun `python verify_install.py` to see what is missing."
    )
