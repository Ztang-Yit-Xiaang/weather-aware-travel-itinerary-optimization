"""Run exactly two separately authorized required official-live native cases."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from e2e1_provider_isolation import deterministic_environment
from e2e1_source_universe import deterministic_source_inputs
from run_e2e1_vertical_slice import _port_is_available, _wait_until_ready
from verify_e2e1_official_live_replan import BROWSER, sha, verify

ROOT = Path(__file__).resolve().parents[1]
LANE_INPUTS = (
    BROWSER,
    "scripts/run_e2e1_official_live_replan.py",
    "scripts/verify_e2e1_official_live_replan.py",
    "scripts/e2e1_official_source_isolation.py",
    "scripts/e2e1_interaction_coverage.py",
    "configs/e2e1_interaction_coverage.json",
    "tests/product_app/test_e2e1_interaction_coverage.py",
    "tests/product_app/test_e2e1_chat_closure_verifier.py",
    "tests/product_app/test_e2e1_provider_isolation.py",
)


def input_paths():
    return sorted(
        set(deterministic_source_inputs("tests/product_app/browser/test_chat_runtime_closure_live.py"))
        | set(LANE_INPUTS)
    )


def source_rows():
    rows = []
    for relative in input_paths():
        raw = (ROOT / relative).read_bytes()
        rows.append({"path": relative, "size_bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
    return rows


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-build-id", required=True)
    parser.add_argument("--port", type=int, default=8127)
    parser.add_argument("--allow-official-get", action="store_true")
    args = parser.parse_args()
    if not args.allow_official_get:
        parser.error("Explicit authorization for up to26 production official GETs is required")
    if not 1 <= args.port <= 65535 or not _port_is_available(args.port):
        parser.error("The dedicated loopback port must be unused")
    output = args.output_dir.resolve()
    if not output.is_relative_to(ROOT.resolve()):
        parser.error("Evidence must remain in the task workspace")
    output.mkdir(parents=True, exist_ok=False)
    before = source_rows()
    run_id = "official_replan_" + uuid4().hex
    base_url = f"http://127.0.0.1:{args.port}"
    # Parent also uses its established clean-environment launch guard. Forward
    # only OS necessities and the validated local map/router configuration.
    environment = deterministic_environment(
        {
            key: os.environ[key]
            for key in (
                "SYSTEMROOT",
                "WINDIR",
                "PATH",
                "PATHEXT",
                "COMSPEC",
                "TEMP",
                "TMP",
                "USERPROFILE",
                "LOCALAPPDATA",
                "APPDATA",
                "PROGRAMFILES",
                "PROGRAMFILES(X86)",
                "PRODUCT_MAP_BASE_URL",
                "PRODUCT_MAP_PORT",
                "PRODUCT_ROUTING_BASE_URL",
            )
            if key in os.environ
        }
    )
    environment.update(
        PRODUCT_APP_ORIGIN=base_url,
        PRODUCT_E2E_BASE_URL=base_url,
        PRODUCT_E2E_RUN_ID=run_id,
        PRODUCT_E2E_OFFICIAL_REPLAN_DISPOSABLE="1",
        PRODUCT_E2E_OFFICIAL_REPLAN_EVIDENCE_DIR=str(output / "official_replan"),
        PYTEST_ADDOPTS="",
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    (output / "official_replan").mkdir()
    command = [
        sys.executable,
        "-X",
        "utf8",
        "-B",
        "-m",
        "pytest",
        BROWSER,
        "-q",
        "-p",
        "no:cacheprovider",
        "--junitxml",
        str(output / "pytest_junit.xml"),
    ]
    pytest_exit, server_exit, health, error_type = 1, None, {}, None
    with tempfile.TemporaryDirectory(prefix="or-", dir=ROOT / "tmp") as temporary:
        state = Path(temporary) / "state"
        environment["PRODUCT_E2E_OFFICIAL_REPLAN_STATE_ROOT"] = str(state)
        command += ["--basetemp", str(Path(temporary) / "pytest")]
        server = None
        try:
            with (
                (output / "server.stdout.log").open("w", encoding="utf-8") as stdout,
                (output / "server.stderr.log").open("w", encoding="utf-8") as stderr,
            ):
                server = subprocess.Popen(
                    [
                        sys.executable,
                        "-X",
                        "utf8",
                        "-B",
                        "scripts/e2e1_official_source_isolation.py",
                        "--port",
                        str(args.port),
                        "--state-root",
                        str(state),
                        "--output",
                        str(output / "official_isolation.json"),
                        "--run-id",
                        run_id,
                    ],
                    cwd=ROOT,
                    env=environment,
                    stdout=stdout,
                    stderr=stderr,
                    stdin=subprocess.PIPE,
                    text=True,
                )
                health = _wait_until_ready(server, base_url)
                if health["build_id"] != args.expected_build_id:
                    raise RuntimeError("official_lane_build_identity_mismatch")
                completed = subprocess.run(
                    command,
                    cwd=ROOT,
                    env=environment,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    check=False,
                    timeout=900,
                )
                pytest_exit = completed.returncode
                (output / "pytest_output.txt").write_text(completed.stdout + completed.stderr, encoding="utf-8")
        except Exception as error:
            error_type = type(error).__name__
            if not (output / "pytest_output.txt").exists():
                (output / "pytest_output.txt").write_text("Runner failed: " + error_type + "\n", encoding="utf-8")
        finally:
            if server is not None:
                if server.poll() is None:
                    try:
                        server.communicate("stop\n", timeout=20)
                    except (OSError, subprocess.TimeoutExpired):
                        server.kill()
                        server.wait(timeout=5)
                server_exit = server.returncode
            cache = output / "planning_cache"
            cache.mkdir()
            retained = []
            for source in sorted((state / "trip_plans").glob("*.json")):
                destination = cache / source.name
                shutil.copyfile(source, destination)
                raw = source.read_bytes()
                retained.append(
                    {
                        "state_relative_path": "trip_plans/" + source.name,
                        "retained_path": "planning_cache/" + source.name,
                        "size_bytes": len(raw),
                        "sha256": hashlib.sha256(raw).hexdigest(),
                        "retained_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                    }
                )
            write(
                output / "state_retention.json",
                {
                    "scope": "Actual generated planning cache only; no workspace/session credentials retained",
                    "files": retained,
                    "server_terminal": server is None or server.poll() is not None,
                },
            )
    after = source_rows()
    files = [
        {
            "path": path.relative_to(output).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for path in sorted(output.rglob("*"))
        if path.is_file()
    ]
    manifest = {
        "schema_version": "e2e1-official-live-replan-manifest-v1",
        "run_id": run_id,
        "base_url": base_url,
        "command": command,
        "expected_build_id": args.expected_build_id,
        "health": health,
        "generated_at": datetime.now(UTC).isoformat(),
        "required_for_full_phase": True,
        "zero_egress_claimed": False,
        "pytest_exit_code": pytest_exit,
        "server_exit_code": server_exit,
        "runner_error_type": error_type,
        "assertions_passed": pytest_exit == server_exit == 0 and before == after and error_type is None,
        "source_inputs": before,
        "source_inputs_after": after,
        "files": files,
    }
    manifest["content_hash"] = sha(manifest)
    write(output / "file_io_manifest.json", manifest)
    try:
        result = verify(output)
    except Exception as error:
        write(
            output / "verification.json",
            {
                "verified": False,
                "error": str(error),
                "scope": "Required official-live replan; no core72 or full-phase pass claimed",
            },
        )
        return 1
    write(output / "verification.json", result)
    print(
        json.dumps(
            {
                "verified": True,
                "contexts": 2,
                "official_GETs": 26,
                "OpenAI_calls": 0,
                "guide_positive_verified": result["guide_positive_verified"],
                "guide_gate_status": result["guide_gate_status"],
                "full_phase_completion_claimed": False,
                "source_file_count": len(before),
                "output": str(output),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
