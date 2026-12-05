"""Run the self-contained frontend Node suites that no other Python test runs.

Found by the 2026-12-03 review: these files were never executed by pytest or CI, so a
broken harness (selection_reconciliation_independent_review failed every case with a
duplicate declaration) went unnoticed. Suites that read recorded live evidence from an
environment variable are run by their own evidence tests and are not listed here.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

HERE = Path(__file__).parent
SUITES = (
    "changed_day_summary_contract",
    "copilot_context_actions_contract",
    "copilot_staged_lifecycle_contract",
    "deployment_client",
    "hosted_frontend_integration",
    "hosted_raster_runtime",
    "impact_read_recovery_contract",
    "interest_persistence",
    "interest_regions_contract",
    "map_initialization_recovery_contract",
    "map_presentation_edge_review",
    "map_selection_runtime_contract",
    "overlay_font_contract",
    "presentation_identity_adversarial_contract",
    "presentation_truth_contract",
    "preview_withdrawal_selection_contract",
    "selection_reconciliation_independent_review",
    "visible_tile_coverage_contract",
    "workspace_storage",
)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
@pytest.mark.parametrize("suite", SUITES)
def test_frontend_node_suite_passes(suite: str) -> None:
    path = HERE / f"{suite}.test.mjs"
    assert path.is_file(), path
    result = subprocess.run(
        ["node", "--test", str(path)],
        cwd=HERE.parents[1],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-2000:]
