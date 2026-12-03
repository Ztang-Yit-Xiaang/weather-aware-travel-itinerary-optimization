from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = Path(__file__).with_name("copilot_modal_contract.test.mjs")


def test_copilot_modal_and_escape_behavior() -> None:
    result = subprocess.run(
        ["node", "--test", str(CONTRACT)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
