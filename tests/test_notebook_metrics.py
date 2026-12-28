"""Notebook markdown percentages must be generated from reports/key_metrics.json."""
import copy
import json
import re
from pathlib import Path

from src.notebook_text import TEMPLATES, metric_values, render_template

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "notebooks" / "01_customer_churn_analysis.ipynb"
METRICS_PATH = ROOT / "reports" / "key_metrics.json"
PCT_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?%")


def _load():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    return metrics, nb


def test_every_markdown_cell_with_percentages_is_generated_and_in_sync():
    metrics, nb = _load()
    values = metric_values(metrics)
    pct_cells = [
        cell
        for cell in nb["cells"]
        if cell["cell_type"] == "markdown" and PCT_RE.search("".join(cell["source"]))
    ]
    assert pct_cells, "expected percentage-bearing markdown cells in the notebook"
    missing = [cell["id"] for cell in pct_cells if cell["id"] not in TEMPLATES]
    assert not missing, f"markdown cells with typed percentages are not generated: {missing}"

    for cell in pct_cells:
        expected = render_template(TEMPLATES[cell["id"]], values)
        assert "".join(cell["source"]) == expected, (
            f"markdown cell {cell['id']} is out of sync with reports/key_metrics.json; "
            "run python scripts/sync_notebook_metrics.py"
        )


def test_all_templates_render_without_unknown_tokens():
    metrics, _ = _load()
    values = metric_values(metrics)
    for cell_id, template in TEMPLATES.items():
        rendered = render_template(template, values)
        assert "{{" not in rendered and "}}" not in rendered, cell_id


def test_rendered_percentages_follow_metrics_changes():
    metrics, _ = _load()
    base = render_template(TEMPLATES["78db8582"], metric_values(metrics))
    assert "26.5%" in base

    changed_metrics = copy.deepcopy(metrics)
    changed_metrics["dataset"]["churn_rate_pct"] = 99.9
    changed = render_template(TEMPLATES["78db8582"], metric_values(changed_metrics))
    assert "99.9%" in changed
    assert changed != base

    changed_contract = copy.deepcopy(metrics)
    changed_contract["eda"]["contract"]["Month-to-month"]["churn_rate_pct"] = 11.1
    rendered = render_template(TEMPLATES["89e797f7"], metric_values(changed_contract))
    assert "11.1%" in rendered
