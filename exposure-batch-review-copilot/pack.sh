#!/usr/bin/env bash
# Build an archive that preserves the directory structure.
#
# Some download paths flatten folders, which strips src/exposure_select/ and
# leaves the modules as loose files. The code now survives that (_bootstrap.py
# reconstructs the package), but shipping a correct archive is better than
# relying on the recovery path. Run this, send the .zip.
set -euo pipefail
cd "$(dirname "$0")"
NAME="exposure-select-$(date +%Y%m%d).zip"
rm -f "$NAME"
zip -r "$NAME" . \
  -x '__pycache__/*' '*/__pycache__/*' '*.pyc' '*.pyo' '*.egg-info/*' \
     'out/*' '*/out/*' '.enrich_cache.json' '*.zip' 'CHANGES-*.md' >/dev/null
echo "wrote $NAME"
echo "Recipient runs:  unzip $NAME && python verify_install.py"
