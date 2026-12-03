"""Portable actual-browser inputs exercise current normalizers, not live acceptance."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

pytest_plugins = ["recorded_runtime_fixture"]
ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "suite",
    [
        "accepted_typed_preview_contract",
        "runtime_preview_response_contract",
        "completed_preview_reconciliation_contract",
    ],
)
def test_captured_browser_positive_and_adversarial_contracts(recorded_runtime_inputs, tmp_path, suite):
    capture = recorded_runtime_inputs / "results/e2e/cua_capture_recovery_20261031_v1"
    preview = json.loads((capture / "live_copilot_chat/product_preview_http_io.json").read_text(encoding="utf-8"))
    response = tmp_path / "preview.json"
    response.write_bytes(preview["response_body_utf8"].encode("utf-8"))
    environment = {
        **os.environ,
        "ACTUAL_TYPED_BROWSER_EVIDENCE_DIR": str(capture / "direct_edits"),
        "RUNTIME_PREVIEW_EVIDENCE_DIR": str(capture / "live_copilot_chat"),
        "RUNTIME_PREVIEW_WORKSPACE_IO": str(capture / "live_copilot_chat/product_parent_workspace_http_io.json"),
        "R19_PREVIEW_IO": str(response),
    }
    completed = subprocess.run(
        ["node", "--test", str(Path(__file__).with_name(suite + ".test.mjs"))],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
