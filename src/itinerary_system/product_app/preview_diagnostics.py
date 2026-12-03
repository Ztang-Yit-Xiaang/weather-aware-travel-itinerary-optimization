"""Small, privacy-safe diagnostics for the Preview request and its result."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from time import monotonic
from uuid import uuid4

from starlette.datastructures import MutableHeaders

PREVIEW_ID_HEADER = "X-Preview-Id"
PREVIEW_STAGE_HEADER = "X-Preview-Stage"
PREVIEW_CODE_HEADER = "X-Preview-Code"
PREVIEW_PATH = re.compile(r"/api/sessions/[^/]+/preview\Z")
_CODE = re.compile(r"[a-z][a-z0-9_]{0,79}\Z")
_LOGGER = logging.getLogger("uvicorn.error")


def is_preview_request(method: str, path: str) -> bool:
    return method == "POST" and bool(PREVIEW_PATH.fullmatch(path))


def preview_code(value: object, fallback: str = "preview_request_rejected") -> str:
    return value if isinstance(value, str) and _CODE.fullmatch(value) else fallback


def preview_failure_stage(code: str, current: str) -> str:
    if current != "compute":
        return current
    if code.startswith(("routing_", "trip_planning_road_", "trip_planning_avoidance_")):
        return "routing"
    if code == "official_source_unavailable" or code.startswith("trip_planning_official_"):
        return "official_sources"
    if code in {"trip_planning_constraints_infeasible", "trip_planning_driving_limit_exceeded"} or code.startswith(
        "trip_planning_solver_"
    ):
        return "optimizer"
    if code == "draft_geography_evidence_mismatch":
        return "geography"
    return current


@dataclass
class PreviewDiagnostic:
    build: str
    stage: str
    preview_id: str = field(default_factory=lambda: uuid4().hex)
    began: float = field(default_factory=monotonic)
    code: str | None = None
    outcome: str | None = None
    findings: tuple[str, ...] = ()

    def error(self, code: object, fallback: str = "preview_request_rejected") -> None:
        self.code = preview_code(code, fallback)
        self.stage = preview_failure_stage(self.code, self.stage)

    def evaluated(self, proposal: dict) -> None:
        self.outcome = preview_code(proposal.get("state"), "unknown_result")
        execution = proposal.get("runtime_execution") or {}
        schedule = proposal.get("certificate_schedule_evidence") or {}
        certificate = (
            proposal.get("evaluation_certificate")
            or execution.get("evaluation_certificate")
            or schedule.get("certificate_record")
            or {}
        )
        findings = certificate.get("failures") or proposal.get("blocking_findings") or ()
        self.findings = tuple(
            dict.fromkeys(preview_code(row.get("code"), "unknown_finding") for row in findings if isinstance(row, dict))
        )[:12]
        if self.outcome != "eligible":
            self.code = preview_code(proposal.get("reason"), "preview_not_eligible")
            self.stage = "evaluation" if self.outcome == "ineligible" else "compute"

    def log(self, status: int) -> None:
        outcome = self.outcome if status < 400 else "request_failed"
        record = {
            "event": "preview_outcome",
            "preview_id": self.preview_id,
            "build": self.build,
            "stage": self.stage,
            "outcome": outcome or "unknown_result",
            "code": self.code,
            "finding_codes": self.findings if status < 400 else (),
            "http_status": status,
            "elapsed_ms": round((monotonic() - self.began) * 1000),
        }
        _LOGGER.log(
            logging.WARNING if status >= 400 or outcome != "eligible" else logging.INFO,
            "%s",
            json.dumps(record, separators=(",", ":")),
        )

    def attach(self, headers: MutableHeaders) -> None:
        headers[PREVIEW_ID_HEADER] = self.preview_id
        headers[PREVIEW_STAGE_HEADER] = self.stage
        if self.code:
            headers[PREVIEW_CODE_HEADER] = self.code
