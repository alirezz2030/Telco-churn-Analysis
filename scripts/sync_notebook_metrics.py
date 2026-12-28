#!/usr/bin/env python3
"""Sync percentage-bearing notebook markdown cells from reports/key_metrics.json.

The notebook exports every headline metric to ``reports/key_metrics.json``. The
markdown narrative percentages in ``notebooks/01_customer_churn_analysis.ipynb``
are rendered from those metrics using the templates in ``src/notebook_text.py``.

Run this script after regenerating ``reports/key_metrics.json``::

    python scripts/sync_notebook_metrics.py

Use ``--check`` in CI/tests to fail if the notebook markdown is out of date.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.notebook_text import TEMPLATES, metric_values, render_template  # noqa: E402

NOTEBOOK_PATH = ROOT / "notebooks" / "01_customer_churn_analysis.ipynb"
METRICS_PATH = ROOT / "reports" / "key_metrics.json"


def sync_notebook_markdown(
    notebook_path: Path = NOTEBOOK_PATH,
    metrics_path: Path = METRICS_PATH,
    check: bool = False,
) -> int:
    """Render generated markdown cells; return number of cells that changed."""
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    values = metric_values(metrics)
    cells_by_id = {cell["id"]: cell for cell in nb["cells"]}
    missing = sorted(set(TEMPLATES) - set(cells_by_id))
    if missing:
        raise SystemExit(f"Notebook is missing generated markdown cell(s): {missing}")

    changed = 0
    for cell_id, template in TEMPLATES.items():
        cell = cells_by_id[cell_id]
        if cell.get("cell_type") != "markdown":
            raise SystemExit(f"Cell {cell_id} is not markdown")
        rendered = render_template(template, values)
        new_source = rendered.splitlines(keepends=True)
        if cell["source"] != new_source:
            changed += 1
            if not check:
                cell["source"] = new_source

    if not check:
        notebook_path.write_text(
            json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"Synced {len(TEMPLATES)} markdown cells from {metrics_path.name} ({changed} updated).")
    elif changed:
        print(f"{changed} notebook markdown cell(s) out of date; run scripts/sync_notebook_metrics.py")
    return changed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Exit 1 if the notebook is out of date.")
    args = parser.parse_args()
    changed = sync_notebook_markdown(check=args.check)
    return 1 if args.check and changed else 0


if __name__ == "__main__":
    raise SystemExit(main())
