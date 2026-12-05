"""Application boundary over immutable product-dashboard artifacts."""

from __future__ import annotations

import asyncio
import json
import math
from copy import deepcopy
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from ..evaluation import PlanEvaluator, PlanEvaluatorConfig
from ..plans.diff import PlanDiffBuilder, build_attribute_diff_context
from ..product_dashboard_adapter import load_product_dashboard_source
from ..product_dashboard_view_models import build_plan_assessment, build_product_dashboard_view_model
from ..research_artifacts import stable_content_hash
from .acceptance import AcceptanceError, AcceptanceStore
from .conversations import ConversationRepository
from .copilot import (
    CopilotAdapter,
)
from .draft_compiler import CANONICAL_OPERATIONS, FrozenDraftCompiler
from .evaluated_stop_edits import build_role_constraint_evidence
from .geography_v2 import build_geographic_workspace_v2
from .interaction_contracts import (
    ATOMIC_DIRECT_EDIT_OPERATIONS,
    DRAFT_ONLY_TYPED_EDIT_OPERATIONS,
    EVALUATED_TYPED_EDIT_OPERATIONS,
    DraftOperationTypeV2,
    typed_edit_capabilities,
)
from .models import (
    ProductSession,
)
from .nearby_places import NearbyPlaceCache
from .product_demo import load_product_demo_package
from .proposal_evidence import (  # noqa: F401  (re-exported: callers import these from here)
    ALL_ROLE_VALUES,
    EVALUATED_STOP_ROLES,
    _accounting_evidence_without_identity,
    _attach_role_proposal_evidence,
    _attach_time_window_proposal_evidence,
    _canonical_duration_record,
    _canonical_time_window_record,
    _clock_minutes,
    _copilot_name_aliases,
    _copilot_plan_place,
    _expected_role_constraint_warning_codes,
    _expected_role_owner_strength,
    _first_plan_field,
    _plan_clock_minute,
    _plan_opening_window,
    _role_changes_match_states,
    _role_only_selected_stop_change,
    _role_states_match_plan,
    _time_window_changes_match_traces,
    _time_window_traces_match_plan,
    _valid_clock,
    _valid_clock_minute_number,
    _valid_duration_change,
    _valid_duration_cost_policy,
    _valid_duration_minutes,
    _valid_finite_number,
    _valid_nonnegative_finite,
    _valid_role_change,
    _valid_role_cost_policy,
    _valid_time_window_change,
    _valid_time_window_cost_policy,
    _valid_time_window_route_evidence,
    _valid_time_window_schedule_accounting,
    _valid_time_window_trace,
)
from .proposal_integrity import (  # noqa: F401  (re-exported: callers import these from here)
    _attach_role_proposal_integrity,
    _draft_content_hash,
    _replay_direct_certificate_with_persisted_timestamp,
    _replay_role_certificate_with_persisted_timestamp,
    _verify_role_proposal_integrity,
)
from .registry import ProductRunRegistry
from .route_delta import apply_edit_route_evidence, configured_route_matrix
from .service_copilot import CopilotServiceMixin
from .service_places import PlacesServiceMixin
from .service_support import (  # noqa: F401  (re-exported: callers import these from here)
    CopilotServiceError,
    _ineligible_message,
    _over_time_limit_message,
    _parent_stops_by_id,
    _relineage_geography_plan,
    _route_endpoint,
    _route_projection,
    _StoredSnapPreview,
    _unsafe_stop_fixes,
    _utc_now,
    _weekly_spend_budget,
)
from .workspace import WorkspaceError, WorkspaceStore

if TYPE_CHECKING:
    from .config import ProductRuntimeConfig


# Marks a public-trial visitor trip; only these are ever discarded.
VISITOR_TRIP_MARKER = "-visitor-"
TRIAL_SESSION_TTL = timedelta(hours=24)
TRIAL_SESSION_RETENTION = timedelta(days=2)


class ProductService(PlacesServiceMixin, CopilotServiceMixin):
    MAX_STORED_SNAP_PREVIEWS = 128

    def __init__(
        self,
        registry: ProductRunRegistry,
        state_root: Path,
        *,
        copilot: CopilotAdapter | None = None,
        runtime_config: ProductRuntimeConfig | None = None,
        planning_router: Any = None,
    ) -> None:
        self.registry = registry
        self._planning_state_root = Path(state_root) / "trip_plans"
        self.nearby_places = NearbyPlaceCache(Path(state_root) / "nearby_places")
        self._planning_routing_url = runtime_config.routing_base_url if runtime_config else None
        self._planning_router = planning_router
        self.acceptance = AcceptanceStore(state_root)
        # Public trial: every new session gets its own trip, so one visitor's accepted change
        # never becomes another visitor's baseline. Local use keeps one trip per registered run.
        self.isolate_session_trips = bool(getattr(runtime_config, "isolate_session_trips", False))
        self.workspace = WorkspaceStore(
            state_root,
            accepted_plan_resolver=self._load_acceptance_pointer,
            accepted_selection_resolver=self._load_accepted_selection,
        )
        if self.isolate_session_trips:
            # Visitor sessions, their trips and stored decisions last a day (files kept two days), so
            # the size-bounded hosted store holds recent visitors rather than every past one.
            self.workspace.SESSION_TTL = TRIAL_SESSION_TTL
            self.workspace.SESSION_RETENTION = TRIAL_SESSION_RETENTION
        self.conversations = ConversationRepository(state_root)
        self.copilot_unavailable_code: str | None = None
        self.copilot_mode = (
            runtime_config.copilot_adapter
            if runtime_config is not None
            else getattr(copilot, "provider_name", "deterministic")
        )
        self.copilot = copilot if copilot is not None else self._configured_copilot(runtime_config)
        self._copilot_locks: dict[str, asyncio.Lock] = {}
        self._bundles: dict[str, Any] = {}
        self._views: dict[str, dict[str, Any]] = {}
        self._geographies: dict[str, dict[str, Any]] = {}
        self._alternative_evidence: dict[str, dict[str, dict[str, Any]]] = {}
        self._evidence_bundles: dict[str, dict[str, Any]] = {}
        self._draft_compilers: dict[str, FrozenDraftCompiler | None] = {}
        self._accepted_compilers: dict[tuple[str, str, str], FrozenDraftCompiler] = {}
        self._accepted_compiler_lock = RLock()
        self._accepted_planning_validation: tuple[tuple[str, str, str], Any] | None = None
        self._map_preview_lock = RLock()
        self._map_snap_previews: dict[str, _StoredSnapPreview] = {}

    def load(self, run_id: str) -> tuple[Any, dict[str, Any]]:
        if run_id not in self._bundles:
            run_dir = self.registry.run_dir(run_id)
            if "multi_plan_product_demo" in self.registry.get(run_id).capabilities:
                package = load_product_demo_package(self.registry.repository_root, run_dir)
                bundle = package.primary_bundle
                geography = build_geographic_workspace_v2(
                    bundle,
                    additional_plans=package.additional_plans,
                    route_legs_by_plan=package.route_legs_by_plan,
                )
                view = build_product_dashboard_view_model(bundle)
                view["alternatives"] = [deepcopy(row) for row in package.alternatives]
                view["alternative_evidence"] = deepcopy(package.evidence)
                self._alternative_evidence[run_id] = deepcopy(package.evidence)
                self._evidence_bundles[run_id] = dict(package.evidence_bundles)
                self._draft_compilers[run_id] = FrozenDraftCompiler(
                    bundle.parent_plan,
                    self._evidence_bundles[run_id],
                    repository_root=self.registry.repository_root,
                    route_matrix=configured_route_matrix(self.registry.repository_root, run_id, bundle.route_matrix),
                    planning_state_root=self._planning_state_root,
                    planning_routing_url=self._planning_routing_url,
                    planning_router=self._planning_router,
                )
            else:
                bundle = load_product_dashboard_source(run_dir)
                geography = build_geographic_workspace_v2(bundle)
                view = build_product_dashboard_view_model(bundle)
                self._alternative_evidence[run_id] = {}
                self._evidence_bundles[run_id] = {}
                self._draft_compilers[run_id] = None
            assessments = {}
            for candidate in self._evidence_bundles[run_id].values():
                if candidate.child_plan and candidate.diff and candidate.certificate:
                    assessments[candidate.child_plan["plan_id"]] = build_plan_assessment(
                        candidate.parent_plan, candidate.child_plan, candidate.diff, candidate.certificate
                    )
            compiler = self._draft_compilers[run_id]
            if compiler is not None:
                matrix, day_config, _ = compiler._runtime_inputs()
                parent = compiler._parent_artifact
                evaluator = PlanEvaluator(
                    route_matrix=matrix,
                    planner_runs={row["run_id"]: row for row in bundle.planner_runs},
                    reference_plan=parent,
                    config=PlanEvaluatorConfig(
                        strict_routes=True,
                        max_day_minutes=day_config.max_day_minutes,
                        day_start_time=day_config.day_start_time,
                        default_visit_minutes=day_config.default_visit_minutes,
                        enforce_opening_windows=day_config.enforce_opening_windows,
                        start_anchor_by_day=dict(day_config.start_anchor_by_day),
                        end_anchor_by_day=dict(day_config.end_anchor_by_day),
                        require_lodging_assignments=bool(parent.lodging_assignments),
                        include_schedule_metrics=True,
                    ),
                )
                certificate = evaluator.evaluate_final_plan(parent).to_record()
                baseline_diff = (
                    PlanDiffBuilder(default_visit_minutes=day_config.default_visit_minutes)
                    .diff(parent, parent)
                    .to_record()
                )
                assessments[parent.plan_id] = build_plan_assessment(
                    bundle.parent_plan, bundle.parent_plan, baseline_diff, certificate
                )
            view["plan_assessments"] = assessments
            self._bundles[run_id] = bundle
            self._views[run_id] = view
            self._geographies[run_id] = geography
        record = self.registry.get(run_id)
        self.acceptance.ensure_pointer(
            trip_id=record.trip_id,
            run_id=run_id,
            original_plan=self._bundles[run_id].parent_plan,
        )
        return self._bundles[run_id], deepcopy(self._views[run_id])

    def _load_acceptance_pointer(self, trip_id: str) -> dict[str, Any]:
        try:
            return self.acceptance.load_pointer(trip_id)
        except AcceptanceError as exc:
            if exc.code != "acceptance_pointer_not_found":
                raise
        matches = [record for record in self.registry.all() if record.trip_id == trip_id]
        if len(matches) != 1:
            raise AcceptanceError("acceptance_pointer_context_mismatch")
        self.load(matches[0].run_id)
        return self.acceptance.load_pointer(trip_id)

    def _load_accepted_selection(self, trip_id: str) -> dict[str, Any]:
        """Resolve canonical selection only when a preview is withdrawn."""

        pointer = self._load_acceptance_pointer(trip_id)
        self.load(pointer["run_id"])
        geography = next(
            (
                plan
                for plan in self._geographies[pointer["run_id"]]["plans"]
                if plan["plan_id"] == pointer["accepted_plan_id"]
                and plan["content_hash"] == pointer["accepted_plan_content_hash"]
            ),
            None,
        )
        if geography is None and pointer.get("decision_id"):
            geography = self.acceptance.load_snapshot(pointer["decision_id"]).get("geography_plan")
        if (
            not isinstance(geography, dict)
            or geography.get("plan_id") != pointer["accepted_plan_id"]
            or geography.get("content_hash") != pointer["accepted_plan_content_hash"]
        ):
            raise WorkspaceError("accepted_selection_context_unavailable", 409)
        return {**pointer, "selection_geography": geography}

    def evidence_bundle(self, run_id: str, plan_id: str | None) -> Any:
        bundle, _ = self.load(run_id)
        alternatives = self._evidence_bundles[run_id]
        if not alternatives:
            return bundle
        if not plan_id:
            raise WorkspaceError("evidence_plan_required")
        selected = alternatives.get(plan_id)
        if selected is None:
            raise WorkspaceError("evidence_plan_not_found")
        return selected

    def workspace_view(self, run_id: str, trip_id: str | None = None) -> dict[str, Any]:
        _, view = self.load(run_id)
        view["geography"] = deepcopy(self._geographies[run_id])
        compiler = self._draft_compilers[run_id]
        if compiler is not None and compiler._coherent_product:
            compiler = self._compiler_for_current_baseline(run_id, trip_id)
        view["draft_capabilities"] = (
            compiler.capabilities()
            if compiler
            else {
                "schema_version": "draft-capabilities-v1",
                "operations": {},
                "candidate_choices": [],
            }
        )
        view["map_edit_capabilities"] = {
            "schema_version": "map-edit-capabilities-v1",
            "operations": {
                operation: {
                    "enabled": True,
                    "feedback_tier": "route_checked",
                    "preview_executable": False,
                    "evaluated_repair": False,
                }
                for operation in (
                    "add_custom_waypoint",
                    "add_route_waypoint",
                    "relocate_custom_waypoint",
                )
            },
        }
        combinations = view["draft_capabilities"].get("executable_combinations") or ()
        view["typed_edit_capabilities"] = typed_edit_capabilities(
            combinable_operation_types=tuple(combinations[0]["operations"]) if combinations else (),
        )
        if compiler:
            for name, capability in view["typed_edit_capabilities"]["operations"].items():
                if compiler._unsupported_product_operation(name):
                    capability.update(
                        {
                            "enabled": False,
                            "feedback_tier": "draft_only",
                            "preview_executable": False,
                            "evaluated_repair": False,
                            "blocking_code": "unsupported_optimizer_mapping",
                        }
                    )
        view["role_constraint_evidence"] = build_role_constraint_evidence(
            compiler.parent_plan if compiler is not None else self._bundles[run_id].parent_plan
        )
        if compiler is not None and compiler._coherent_product:
            view["attribute_diff_context"] = build_attribute_diff_context(
                compiler._parent_artifact,
                default_visit_minutes=compiler._runtime_inputs()[1].default_visit_minutes,
            )
        if self.copilot_mode == "deterministic":
            view["interaction"] = {
                "enabled": True,
                "provider": "deterministic",
                "state": "deterministic_demo",
                "message": "Deterministic demo. Requests stay local and no external provider is called.",
            }
        else:
            view["interaction"] = {
                "enabled": self.copilot is not None,
                "provider": "openai",
                "state": self.copilot_unavailable_code or "openai_configured",
                "message": (
                    "OpenAI Copilot sends the visible trip context, your message, and bounded recent conversation history to OpenAI."
                    if self.copilot is not None
                    else "OpenAI Copilot is unavailable in the current local configuration."
                ),
            }
        return view

    def workspace_view_for_session(self, session: ProductSession) -> dict[str, Any]:
        view = self.workspace_view(session.run_id, session.trip_id)
        pointer = self.acceptance.load_pointer(session.trip_id)
        if pointer["accepted_plan_id"] != session.accepted_plan_id:
            raise WorkspaceError("acceptance_pointer_conflict", 409)
        geography = view.get("geography") or {}
        plans = list(geography.get("plans") or ())
        snapshot = None
        if pointer.get("decision_id") is not None and session.accepted_plan_id != pointer["original_plan_id"]:
            snapshot = self.acceptance.load_snapshot(pointer["decision_id"])
        if not any(plan.get("plan_id") == session.accepted_plan_id for plan in plans):
            decision_id = pointer.get("decision_id")
            if not isinstance(decision_id, str):
                raise WorkspaceError("acceptance_snapshot_not_found", 409)
            snapshot = snapshot or self.acceptance.load_snapshot(decision_id)
            accepted_geography = deepcopy(snapshot.get("geography_plan"))
            if (
                not isinstance(accepted_geography, dict)
                or accepted_geography.get("plan_id") != session.accepted_plan_id
                or accepted_geography.get("content_hash") != pointer["accepted_plan_content_hash"]
            ):
                raise WorkspaceError("acceptance_snapshot_invalid", 409)
            geography["plans"] = [
                *[plan for plan in plans if plan.get("plan_id") != session.accepted_plan_id],
                accepted_geography,
            ]
        view["geography"] = geography
        if snapshot is not None:
            certificate = snapshot.get("certificate") or {}
            diff = snapshot.get("diff") or {}
            if (
                certificate.get("plan_id") != session.accepted_plan_id
                or certificate.get("plan_content_hash") != pointer["accepted_plan_content_hash"]
                or diff.get("child_plan_id") != session.accepted_plan_id
            ):
                raise WorkspaceError("acceptance_snapshot_invalid", 409)
            view.setdefault("alternative_evidence", {})[session.accepted_plan_id] = {
                "plan_id": session.accepted_plan_id,
                "plan_content_hash": pointer["accepted_plan_content_hash"],
                "parent_plan_id": diff.get("parent_plan_id"),
                "certificate_id": certificate.get("certificate_id"),
                "diff_id": diff.get("diff_id"),
                "certificate": deepcopy(certificate),
                "diff": deepcopy(diff),
            }
            reference = self.acceptance.plan_repository.load(diff["parent_plan_id"]).to_record()
            view.setdefault("plan_assessments", {})[session.accepted_plan_id] = build_plan_assessment(
                reference, snapshot["plan"], diff, certificate
            )
        view["accepted_plan_pointer"] = {
            "schema_version": pointer["schema_version"],
            "accepted_plan_id": pointer["accepted_plan_id"],
            "accepted_plan_content_hash": pointer["accepted_plan_content_hash"],
            "decision_id": pointer["decision_id"],
            "revision": pointer["revision"],
        }
        original_id = pointer["original_plan_id"]
        compiler = self._draft_compilers.get(session.run_id)
        if session.accepted_plan_id != original_id and (compiler is None or not compiler._coherent_product):
            blocker = "accepted_plan_requires_new_repair_baseline"
            for name in ("draft_capabilities", "map_edit_capabilities", "typed_edit_capabilities"):
                for capability in (view.get(name) or {}).get("operations", {}).values():
                    capability["enabled"] = False
                    capability["preview_executable"] = False
                    capability["evaluated_repair"] = False
                    capability["blocking_code"] = blocker
        return view

    def ensure_editable_baseline(self, session: ProductSession) -> None:
        self.compiler_for_session(session)

    def _current_baseline(
        self, run_id: str, trip_id: str | None = None
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
        """Load the authoritative accepted artifact and verify its saved evidence.

        This bounded continuation uses the registered immutable route matrix.
        A different route/context bundle requires explicit onboarding, never a
        silent substitution or a reconstructed certificate.
        """
        bundle, _ = self.load(run_id)
        trip_id = trip_id or self.registry.get(run_id).trip_id
        pointer = self.acceptance.load_pointer(trip_id)
        plan = self.acceptance.plan_repository.load(pointer["accepted_plan_id"]).to_record(include_content_hash=True)
        if plan["content_hash"] != pointer["accepted_plan_content_hash"]:
            raise WorkspaceError("accepted_baseline_plan_mismatch", 409)
        if plan["plan_id"] == pointer["original_plan_id"]:
            if plan != bundle.parent_plan:
                raise WorkspaceError("accepted_baseline_plan_mismatch", 409)
            return pointer, plan, None
        snapshot = self.acceptance.load_snapshot(pointer["decision_id"])
        decisions = [row for row in self.acceptance.history(trip_id) if row["decision_id"] == pointer["decision_id"]]
        certificate = snapshot.get("certificate") or {}
        diff = snapshot.get("diff") or {}
        certificate_payload = {key: value for key, value in certificate.items() if key != "content_hash"}
        if (
            len(decisions) != 1
            or decisions[0]["snapshot_content_hash"] != snapshot["content_hash"]
            or decisions[0]["selected_plan_id"] != plan["plan_id"]
            or decisions[0]["selected_plan_content_hash"] != plan["content_hash"]
            or snapshot["trip_id"] != trip_id
            or snapshot["run_id"] != run_id
            or snapshot["plan"] != plan
            or certificate.get("content_hash") != stable_content_hash(certificate_payload)
            or certificate.get("plan_id") != plan["plan_id"]
            or certificate.get("plan_content_hash") != plan["content_hash"]
            or certificate.get("comparison_eligibility") != "eligible"
            or certificate.get("evaluation_status") not in {"PASSED", "PASSED_WITH_WARNINGS"}
            or diff.get("child_plan_id") != plan["plan_id"]
            or diff.get("parent_plan_id") != plan.get("parent_plan_id")
        ):
            raise WorkspaceError("accepted_baseline_evidence_mismatch", 409)
        planning = snapshot.get("planning_bundle")
        if planning is not None:
            from .trip_replanner import validate_planning_bundle

            ancestor_parent = self.acceptance.plan_repository.load(planning["parent_plan_id"]).to_record(
                include_content_hash=True
            )
            validation_key = (run_id, snapshot["content_hash"], ancestor_parent["content_hash"])
            # load_snapshot and the decision above verify the whole snapshot,
            # including planning bytes. Reuse only that exact immutable material;
            # current pointer, certificate, context and lineage checks remain fresh.
            with self._accepted_compiler_lock:
                cached = self._accepted_planning_validation
                if cached is None or cached[0] != validation_key:
                    ancestor, _, _, checked = validate_planning_bundle(ancestor_parent, planning, check_age=False)
                    if checked["comparison_eligibility"] != "eligible":
                        raise WorkspaceError("accepted_baseline_route_evidence_mismatch", 409)
                    self._accepted_planning_validation = (validation_key, ancestor)
                else:
                    ancestor = cached[1]
            if (
                plan["context_snapshot_id"] != ancestor.context_snapshot_id
                or plan["catalog_snapshot_id"] != ancestor.catalog_snapshot_id
            ):
                raise WorkspaceError("accepted_baseline_route_evidence_mismatch", 409)
            cursor = plan
            for _ in range(1000):
                if cursor["plan_id"] == ancestor.plan_id:
                    break
                if not cursor.get("parent_plan_id"):
                    raise WorkspaceError("accepted_baseline_evidence_mismatch", 409)
                cursor = self.acceptance.plan_repository.load(cursor["parent_plan_id"]).to_record(
                    include_content_hash=True
                )
            else:
                raise WorkspaceError("accepted_baseline_evidence_mismatch", 409)
            route = certificate.get("route_validation") or {}
            expected_matrix = planning["route_matrix"]
            if snapshot.get("route_evidence") is not None:
                expected_matrix = apply_edit_route_evidence(expected_matrix, snapshot["route_evidence"])
            if not route.get("publication_ready") or any(
                route.get(key) != expected_matrix.get(key)
                for key in ("matrix_id", "context_snapshot_id", "source_bundle_id", "source_content_sha256")
            ):
                raise WorkspaceError("accepted_baseline_route_evidence_mismatch", 409)
            return pointer, plan, snapshot
        route = certificate.get("route_validation") or {}
        matrices = [bundle.route_matrix or {}]
        compiler = self._draft_compilers.get(run_id)
        if compiler is not None:
            matrices.append(compiler._base_bundle.route_matrix or {})
            if snapshot.get("route_evidence") is not None:
                matrices.append(
                    apply_edit_route_evidence(compiler._base_bundle.route_matrix, snapshot["route_evidence"])
                )
        if (
            route.get("publication_ready") is not True
            or not any(
                all(
                    route.get(key) == matrix.get(key)
                    for key in (
                        "matrix_id",
                        "context_snapshot_id",
                        "source_bundle_id",
                        "source_content_sha256",
                    )
                )
                for matrix in matrices
            )
            or plan["context_snapshot_id"] != bundle.parent_plan["context_snapshot_id"]
            or plan["catalog_snapshot_id"] != bundle.parent_plan["catalog_snapshot_id"]
        ):
            raise WorkspaceError("accepted_baseline_route_evidence_mismatch", 409)
        return pointer, plan, snapshot

    def _compiler_for_current_baseline(self, run_id: str, trip_id: str | None = None) -> FrozenDraftCompiler | None:
        pointer, parent, snapshot = self._current_baseline(run_id, trip_id)
        compiler = self._draft_compilers[run_id]
        if compiler is None or parent["plan_id"] == pointer["original_plan_id"]:
            return compiler
        if not compiler._coherent_product:
            raise WorkspaceError("accepted_plan_requires_new_repair_baseline", 409)
        key = (run_id, parent["plan_id"], parent["content_hash"])
        with self._accepted_compiler_lock:
            if key not in self._accepted_compilers:
                current = compiler.for_parent(
                    parent,
                    planning_bundle=(snapshot or {}).get("planning_bundle"),
                    route_evidence=(snapshot or {}).get("route_evidence"),
                )
                # Keep a few accepted baselines per run: trial visitors each have their own.
                same_run = [saved for saved in self._accepted_compilers if saved[0] == run_id]
                for saved in same_run[: max(0, len(same_run) - 7)]:
                    del self._accepted_compilers[saved]
                self._accepted_compilers[key] = current
            return self._accepted_compilers[key]

    def compiler_for_session(self, session: ProductSession) -> FrozenDraftCompiler | None:
        self.load(session.run_id)
        pointer = self.acceptance.load_pointer(session.trip_id)
        if pointer["run_id"] != session.run_id or pointer["accepted_plan_id"] != session.accepted_plan_id:
            raise WorkspaceError("acceptance_pointer_conflict", 409)
        compiler = self._compiler_for_current_baseline(session.run_id, session.trip_id)
        if compiler is not None and compiler.parent_plan_id != session.accepted_plan_id:
            raise WorkspaceError("acceptance_pointer_conflict", 409)
        return compiler

    def create_session(self, run_id: str) -> tuple[Any, str, dict[str, Any]]:
        bundle, view = self.load(run_id)
        record = self.registry.get(run_id)
        trip_id = record.trip_id
        if self.isolate_session_trips:
            # Visitor trips live only as long as their session; drop the ones whose session is gone
            # so stored decisions stay bounded by the active visitors, not by every past visitor.
            live = self.workspace.live_trip_ids()
            for stale in self.acceptance.trip_ids():
                if VISITOR_TRIP_MARKER in stale and stale not in live:
                    self.acceptance.discard_trip(stale)
            # A visitor's own trip starts from the original plan, not from anyone's accepted change.
            trip_id = f"{record.trip_id}{VISITOR_TRIP_MARKER}{uuid4().hex[:20]}"
            self.acceptance.ensure_pointer(trip_id=trip_id, run_id=run_id, original_plan=bundle.parent_plan)
        pointer = self.acceptance.load_pointer(trip_id)
        session, mutation_token = self.workspace.create_session(
            run_id,
            pointer["accepted_plan_id"],
            int(view["trip"]["selected_day"]),
            trip_id=trip_id,
        )
        self._conversation_for(session)
        return session, mutation_token, self.workspace_view_for_session(session)

    def accept_evaluated(
        self,
        session: ProductSession,
        *,
        expected_revision: Any,
        confirmation: Any,
        idempotency_key: Any,
        mutation_token: str | None,
    ) -> dict[str, Any]:
        if confirmation != "accept_evaluated_repair":
            raise WorkspaceError("acceptance_confirmation_required", 422)
        if "local_acceptance" not in self.registry.get(session.run_id).capabilities:
            raise WorkspaceError("acceptance_not_enabled_for_run", 409)
        if not isinstance(idempotency_key, str):
            raise WorkspaceError("acceptance_idempotency_key_invalid", 422)
        replay = self.acceptance.find_idempotent(session.trip_id, idempotency_key)
        if replay is not None:
            if (
                replay.decision["session_id"] != session.session_id
                or replay.decision["decision_type"] != "accept_repair"
            ):
                raise WorkspaceError("acceptance_idempotency_conflict", 409)
            return self._acceptance_response(replay, session)

        self.workspace.expect_revision(session, expected_revision)
        self.validate_session_draft(session)
        proposal = deepcopy(session.proposal or {})
        if proposal.get("schema_version") != "draft-preview-v1":
            raise WorkspaceError("acceptance_proposal_required", 409)
        if (proposal.get("role_impact") or {}).get("schema_version") == "evaluated-role-impact-v1":
            _verify_role_proposal_integrity(proposal, mutation_token)
        compiler = self.compiler_for_session(session)
        if compiler is None:
            raise WorkspaceError("draft_preview_not_supported", 409)
        compiled = compiler.compile(
            session.draft,
            accepted_plan_id=session.accepted_plan_id,
            read_only=any(operation.type in {"move_day", "set_stop_day", "remove_stop"} for operation in session.draft)
            or compiler._has_endpoint_role_edit(tuple(operation.as_dict() for operation in session.draft)),
        )
        child = deepcopy(compiled.child_plan or {})
        diff = deepcopy(compiled.diff or {})
        certificate = deepcopy(compiled.certificate or {})
        if (
            compiled.schedule_impact is not None
            and compiled.schedule_impact.get("schema_version") == "evaluated-role-impact-v1"
        ):
            certificate = _replay_role_certificate_with_persisted_timestamp(certificate, proposal)
        elif compiled.execution_mode == "typed_direct_edit_independent_evaluation":
            certificate = _replay_direct_certificate_with_persisted_timestamp(certificate, proposal)
        revalidation_certificate = None
        if compiled.runtime_execution is not None:
            # Disk/API JSON stores evidence references as arrays. Normalize the
            # freshly recomputed record to that same wire representation before
            # exact semantic comparison; do not discard any evaluation fields.
            certificate = json.loads(json.dumps(certificate, allow_nan=False))
            revalidation_certificate = deepcopy(certificate)
            stored = (proposal.get("runtime_execution") or {}).get("evaluation_certificate")
            if not isinstance(stored, dict):
                raise WorkspaceError("acceptance_proposal_invalid", 409)
            stored_payload = {key: value for key, value in stored.items() if key != "content_hash"}
            ignored = {"content_hash", "evaluated_at"}
            if stable_content_hash(stored_payload) != stored.get("content_hash") or {
                key: value for key, value in stored.items() if key not in ignored
            } != {key: value for key, value in certificate.items() if key not in ignored}:
                raise WorkspaceError("acceptance_proposal_invalid", 409)
            # Accept exactly the certificate the user inspected, after a fresh
            # execution independently reproduces every semantic evaluation field.
            certificate = deepcopy(stored)
        diff_hash = stable_content_hash(diff) if diff else None
        if (
            compiled.state != "eligible"
            or certificate.get("comparison_eligibility") != "eligible"
            or not child
            or not diff
            or not certificate
            or proposal.get("state") != "eligible"
            or proposal.get("acceptance_eligible") is not True
            or proposal.get("draft_content_hash") != _draft_content_hash(session.draft)
            or proposal.get("session_revision") != session.revision
            or proposal.get("parent_plan_id") != compiler.parent_plan_id
            or proposal.get("parent_plan_content_hash") != compiler.parent_plan.get("content_hash")
            or proposal.get("child_plan_id") != child.get("plan_id")
            or proposal.get("child_plan_content_hash") != child.get("content_hash")
            or proposal.get("diff_id") != diff.get("diff_id")
            or proposal.get("diff_content_hash") != diff_hash
            or proposal.get("certificate_id") != certificate.get("certificate_id")
            or proposal.get("certificate_content_hash") != certificate.get("content_hash")
        ):
            raise WorkspaceError("acceptance_proposal_invalid", 409)
        geography_plan = self._accepted_geography_plan(
            session.run_id,
            compiler,
            compiled,
            child,
            diff,
            certificate,
        )
        pointer = self.acceptance.load_pointer(session.trip_id)
        if pointer["run_id"] != session.run_id or pointer["accepted_plan_id"] != session.accepted_plan_id:
            raise WorkspaceError("acceptance_pointer_conflict", 409)
        proposal_identity = {
            key: proposal.get(key)
            for key in (
                "proposal_id",
                "draft_content_hash",
                "diff_id",
                "diff_content_hash",
                "certificate_id",
                "certificate_content_hash",
            )
        }
        result = self.acceptance.commit(
            trip_id=session.trip_id,
            run_id=session.run_id,
            session_id=session.session_id,
            session_revision_before=session.revision,
            expected_pointer_revision=pointer["revision"],
            expected_plan_id=pointer["accepted_plan_id"],
            expected_plan_content_hash=pointer["accepted_plan_content_hash"],
            decision_type="accept_repair",
            idempotency_key=idempotency_key,
            selected_plan=child,
            snapshot={
                "diff": diff,
                "certificate": certificate,
                "route_legs": [deepcopy(row) for row in compiled.route_legs],
                "geography_plan": geography_plan,
                "proposal_identity": proposal_identity,
                "acceptance_revalidation_certificate": revalidation_certificate,
                **(
                    {"route_evidence": compiled.route_evidence or compiler._route_evidence}
                    if compiled.route_evidence or compiler._route_evidence
                    else {}
                ),
                **(
                    {
                        "planning_bundle": (compiled.runtime_execution or {}).get("planning_bundle")
                        or compiler._planning_baseline_bundle
                    }
                    if (compiled.runtime_execution or {}).get("planning_bundle") or compiler._planning_baseline_bundle
                    else {}
                ),
            },
            proposal_identity=proposal_identity,
        )
        self.workspace.apply_acceptance(
            session,
            expected_revision=expected_revision,
            accepted_plan_id=result.pointer["accepted_plan_id"],
        )
        return self._acceptance_response(result, session)

    def keep_original_plan(
        self,
        session: ProductSession,
        *,
        expected_revision: Any,
        confirmation: Any,
        idempotency_key: Any,
    ) -> dict[str, Any]:
        if confirmation != "keep_original_plan":
            raise WorkspaceError("acceptance_confirmation_required", 422)
        if "local_acceptance" not in self.registry.get(session.run_id).capabilities:
            raise WorkspaceError("acceptance_not_enabled_for_run", 409)
        if not isinstance(idempotency_key, str):
            raise WorkspaceError("acceptance_idempotency_key_invalid", 422)
        replay = self.acceptance.find_idempotent(session.trip_id, idempotency_key)
        if replay is not None:
            if (
                replay.decision["session_id"] != session.session_id
                or replay.decision["decision_type"] != "keep_original"
            ):
                raise WorkspaceError("acceptance_idempotency_conflict", 409)
            return self._acceptance_response(replay, session)
        self.workspace.expect_revision(session, expected_revision)
        pointer = self.acceptance.load_pointer(session.trip_id)
        original = self.acceptance.plan_repository.load(pointer["original_plan_id"])
        result = self.acceptance.commit(
            trip_id=session.trip_id,
            run_id=session.run_id,
            session_id=session.session_id,
            session_revision_before=session.revision,
            expected_pointer_revision=pointer["revision"],
            expected_plan_id=pointer["accepted_plan_id"],
            expected_plan_content_hash=pointer["accepted_plan_content_hash"],
            decision_type="keep_original",
            idempotency_key=idempotency_key,
            selected_plan=original.to_record(include_content_hash=True),
            snapshot=None,
            proposal_identity=None,
        )
        self.workspace.apply_acceptance(
            session,
            expected_revision=expected_revision,
            accepted_plan_id=result.pointer["accepted_plan_id"],
        )
        return self._acceptance_response(result, session)

    def rollback_acceptance(
        self,
        session: ProductSession,
        *,
        target_decision_id: str,
        expected_revision: Any,
        confirmation: Any,
        idempotency_key: Any,
    ) -> dict[str, Any]:
        if confirmation != "rollback_to_prior_decision":
            raise WorkspaceError("acceptance_confirmation_required", 422)
        if "local_acceptance" not in self.registry.get(session.run_id).capabilities:
            raise WorkspaceError("acceptance_not_enabled_for_run", 409)
        if not isinstance(idempotency_key, str):
            raise WorkspaceError("acceptance_idempotency_key_invalid", 422)
        replay = self.acceptance.find_idempotent(session.trip_id, idempotency_key)
        if replay is not None:
            if (
                replay.decision["session_id"] != session.session_id
                or replay.decision["decision_type"] != "rollback_to_eligible_plan"
                or replay.decision["proposal_id"] != target_decision_id
            ):
                raise WorkspaceError("acceptance_idempotency_conflict", 409)
            return self._acceptance_response(replay, session)
        self.workspace.expect_revision(session, expected_revision)
        history = self.acceptance.history(session.trip_id)
        targets = [row for row in history if row["decision_id"] == target_decision_id]
        if len(targets) != 1:
            raise WorkspaceError("acceptance_rollback_target_not_found", 404)
        target = targets[0]
        pointer = self.acceptance.load_pointer(session.trip_id)
        if target["selected_plan_id"] == pointer["accepted_plan_id"]:
            raise WorkspaceError("acceptance_rollback_no_effect", 409)
        selected = self.acceptance.plan_repository.load(target["selected_plan_id"])
        snapshot = None
        if target["snapshot_content_hash"] is not None:
            stored = self.acceptance.load_snapshot(target_decision_id)
            if (
                stored["content_hash"] != target["snapshot_content_hash"]
                or stored["plan"]["plan_id"] != target["selected_plan_id"]
                or stored["plan"]["content_hash"] != target["selected_plan_content_hash"]
            ):
                raise WorkspaceError("acceptance_snapshot_invalid", 409)
            snapshot = {
                "diff": stored["diff"],
                "certificate": stored["certificate"],
                "route_legs": stored["route_legs"],
                "geography_plan": stored["geography_plan"],
                "proposal_identity": {"proposal_id": target_decision_id},
            }
        result = self.acceptance.commit(
            trip_id=session.trip_id,
            run_id=session.run_id,
            session_id=session.session_id,
            session_revision_before=session.revision,
            expected_pointer_revision=pointer["revision"],
            expected_plan_id=pointer["accepted_plan_id"],
            expected_plan_content_hash=pointer["accepted_plan_content_hash"],
            decision_type="rollback_to_eligible_plan",
            idempotency_key=idempotency_key,
            selected_plan=selected.to_record(include_content_hash=True),
            snapshot=snapshot,
            proposal_identity={"proposal_id": target_decision_id},
        )
        self.workspace.apply_acceptance(
            session,
            expected_revision=expected_revision,
            accepted_plan_id=result.pointer["accepted_plan_id"],
        )
        return self._acceptance_response(result, session)

    def acceptance_history(self, session: ProductSession) -> dict[str, Any]:
        return {
            "schema_version": "acceptance-history-v1",
            "pointer": self.acceptance.load_pointer(session.trip_id),
            "decisions": list(self.acceptance.history(session.trip_id)),
        }

    def _acceptance_response(self, result: Any, session: ProductSession) -> dict[str, Any]:
        return {
            "schema_version": "acceptance-action-v1",
            "result": result.as_dict(),
            "session": session.public_dict(),
            "workspace": self.workspace_view_for_session(session),
        }

    def _accepted_geography_plan(
        self,
        run_id: str,
        compiler: FrozenDraftCompiler,
        compiled: Any,
        child: dict[str, Any],
        diff: dict[str, Any],
        certificate: dict[str, Any],
    ) -> dict[str, Any]:
        plan = next(
            (
                deepcopy(row)
                for row in self._geographies[run_id].get("plans") or ()
                if row.get("plan_id") == child.get("plan_id") and row.get("content_hash") == child.get("content_hash")
            ),
            None,
        )
        if plan is None and not compiled.route_legs:
            source_child = compiled.source_bundle.child_plan or {}
            source_geography = next(
                (
                    row
                    for row in self._geographies[run_id].get("plans") or ()
                    if row.get("plan_id") == source_child.get("plan_id")
                    and row.get("content_hash") == source_child.get("content_hash")
                ),
                None,
            )
            if source_geography is not None and _route_projection(child) == _route_projection(source_child):
                plan = _relineage_geography_plan(source_geography, child)
        if plan is None and compiled.route_legs:
            runtime_bundle = replace(
                compiled.source_bundle,
                child_plan=child,
                diff=diff,
                certificate=certificate,
                planner_runs=(compiled.planner_run,) if compiled.planner_run else compiled.source_bundle.planner_runs,
            )
            geography = build_geographic_workspace_v2(
                runtime_bundle,
                route_legs_by_plan={
                    compiler.parent_plan_id: compiled.parent_route_legs,
                    str(child.get("plan_id") or ""): compiled.route_legs,
                },
            )
            plan = next(
                (
                    deepcopy(row)
                    for row in geography.get("plans") or ()
                    if row.get("plan_id") == child.get("plan_id")
                    and row.get("content_hash") == child.get("content_hash")
                ),
                None,
            )
        route_validation = certificate.get("route_validation") or {}
        coverage = (plan or {}).get("coverage") or {}
        if (
            plan is None
            or coverage.get("complete") is not True
            or coverage.get("required_leg_count") != route_validation.get("required_leg_count")
            or coverage.get("road_validated_leg_count") != route_validation.get("road_validated_leg_count")
            or coverage.get("gap_count") != route_validation.get("missing_leg_count")
        ):
            raise WorkspaceError("acceptance_geography_evidence_mismatch", 409)
        plan["role"] = "accepted"
        plan["label"] = "Accepted plan"
        for collection_name in ("stops", "route_path", "validated_legs", "gaps"):
            for feature in plan[collection_name]["features"]:
                feature["properties"]["role"] = "accepted"
        return plan

    def valid_stops(self, run_id: str, trip_id: str | None = None) -> set[str]:
        bundle, view = self.load(run_id)
        pointer, parent, _ = self._current_baseline(run_id, trip_id)
        if parent["plan_id"] != pointer["original_plan_id"]:
            return set(parent["sequence"])
        visible = {str(stop["id"]) for day in view["timeline"] for stop in day["stops"] if stop.get("id")}
        artifact_stops = {
            str(feature.get("properties", {}).get("stop_id") or "")
            for plan in self._geographies[run_id].get("plans", [])
            for feature in plan.get("stops", {}).get("features", [])
        }
        return visible | {stop_id for stop_id in artifact_stops if stop_id}

    def valid_segments(self, run_id: str) -> set[str]:
        self.load(run_id)
        return {
            str(feature.get("properties", {}).get("route_leg_id") or "")
            for plan in self._geographies[run_id].get("plans", [])
            for feature in plan.get("validated_legs", {}).get("features", [])
            if feature.get("properties", {}).get("route_leg_id")
        }

    def valid_segments_for_plan(self, run_id: str, plan_id: str, trip_id: str | None = None) -> set[str]:
        self.load(run_id)
        matches = [plan for plan in self._geographies[run_id].get("plans", []) if plan.get("plan_id") == plan_id]
        if not matches:
            _, parent, snapshot = self._current_baseline(run_id, trip_id)
            geography = (snapshot or {}).get("geography_plan") or {}
            if (
                parent["plan_id"] == plan_id
                and geography.get("plan_id") == plan_id
                and geography.get("content_hash") == parent["content_hash"]
            ):
                matches = [geography]
        if len(matches) != 1:
            raise WorkspaceError("accepted_route_context_unavailable", 409)
        return {
            str(feature.get("properties", {}).get("route_leg_id") or "")
            for feature in matches[0].get("validated_legs", {}).get("features", [])
            if feature.get("properties", {}).get("route_leg_id")
        }

    def protected_stop_ids(self, run_id: str, trip_id: str | None = None) -> set[str]:
        """Return artifact-owned hard commitments that direct editing cannot weaken."""

        _, parent, _ = self._current_baseline(run_id, trip_id)
        protected: set[str] = set()
        for row in parent.get("owned_constraints") or ():
            if not isinstance(row, dict):
                continue
            strength = str(row.get("strength") or row.get("commitment_strength") or "").lower()
            target = str(row.get("target_stop_id") or row.get("target_id") or row.get("stop_id") or "")
            if target and strength in {"must_keep", "locked", "booked"}:
                protected.add(target)
        return protected

    def parent_day_by_stop(self, run_id: str, trip_id: str | None = None) -> dict[str, int]:
        _, parent, _ = self._current_baseline(run_id, trip_id)
        result: dict[str, int] = {}
        for row in parent.get("selected_stops") or ():
            if not isinstance(row, dict):
                continue
            stop_id = str(row.get("stop_id") or row.get("poi_id") or "")
            day = row.get("day")
            if stop_id and isinstance(day, int) and not isinstance(day, bool):
                result[stop_id] = day
        return result

    def parent_order_by_day(self, run_id: str, trip_id: str | None = None) -> dict[int, tuple[str, ...]]:
        """Return the accepted parent order used to validate same-day edits."""

        _, parent, _ = self._current_baseline(run_id, trip_id)
        result: dict[int, tuple[str, ...]] = {}
        for row in parent.get("ordered_days") or ():
            if not isinstance(row, dict):
                continue
            day = row.get("day")
            stop_ids = row.get("stop_ids")
            if (
                isinstance(day, int)
                and not isinstance(day, bool)
                and isinstance(stop_ids, list)
                and all(isinstance(stop_id, str) and stop_id for stop_id in stop_ids)
            ):
                result[day] = tuple(stop_ids)
        return result

    def parent_duration_by_stop(self, run_id: str, trip_id: str | None = None) -> dict[str, dict[str, Any]]:
        """Return only explicit parent duration data; evaluator defaults stay implicit."""

        _, parent, _ = self._current_baseline(run_id, trip_id)
        result: dict[str, dict[str, Any]] = {}
        for row in parent.get("selected_stops") or ():
            if not isinstance(row, dict):
                continue
            stop_id = str(row.get("stop_id") or row.get("poi_id") or "")
            if not stop_id:
                continue
            scalar = next(
                (
                    row.get(key)
                    for key in (
                        "visit_duration_minutes",
                        "duration_minutes",
                        "service_minutes",
                        "dwell_minutes",
                    )
                    if row.get(key) is not None
                ),
                None,
            )
            result[stop_id] = {
                "duration_constraint": deepcopy(row.get("duration_constraint")),
                "visit_duration_minutes": scalar,
            }
        return result

    def parent_time_window_by_stop(
        self,
        run_id: str,
        trip_id: str | None = None,
    ) -> dict[str, dict[str, Any] | None]:
        """Return only trip-owned required windows, never place opening hours."""

        _, parent, _ = self._current_baseline(run_id, trip_id)
        result: dict[str, dict[str, Any] | None] = {}
        for row in parent.get("selected_stops") or ():
            if not isinstance(row, dict):
                continue
            stop_id = str(row.get("stop_id") or row.get("poi_id") or "")
            if stop_id:
                result[stop_id] = deepcopy(row.get("time_window_constraint"))
        return result

    def parent_role_by_stop(self, run_id: str, trip_id: str | None = None) -> dict[str, dict[str, Any]]:
        """Return trip-owned itinerary roles without inferring place categories."""

        _, parent, _ = self._current_baseline(run_id, trip_id)
        result: dict[str, dict[str, Any]] = {}
        for row in parent.get("selected_stops") or ():
            if not isinstance(row, dict):
                continue
            stop_id = str(row.get("stop_id") or row.get("poi_id") or "")
            if stop_id:
                result[stop_id] = {
                    "itinerary_role": row.get("itinerary_role"),
                    "itinerary_role_source": row.get("itinerary_role_source"),
                }
        return result

    def role_constraints_by_stop(
        self,
        run_id: str,
        trip_id: str | None = None,
    ) -> dict[str, tuple[dict[str, Any], ...]]:
        """Return only active STOP/POI constraints explicitly scoped to role."""

        evidence = self.workspace_view(run_id, trip_id)["role_constraint_evidence"]
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in evidence["constraints"]:
            target = row["target_stop_id"]
            grouped.setdefault(target, []).append(
                {
                    "constraint_id": row["constraint_id"],
                    "strength": row["strength"],
                    "value": row["required_role"],
                    "permission_semantics": row["permission_semantics"],
                }
            )
        return {target: tuple(rows) for target, rows in grouped.items()}

    def validate_session_draft(self, session: ProductSession) -> None:
        """Fail closed when a restored draft no longer matches its registered artifacts."""

        _, view = self.load(session.run_id)
        # Accepted runtime children have no staged draft and their geography is
        # loaded from the committed snapshot, not the registered-demo inventory.
        # Authentication and accepted-pointer reconciliation happen at the API
        # boundary; there are no draft-domain route requirements to validate.
        if not session.draft:
            return
        capabilities = self.workspace_view(session.run_id, trip_id=session.trip_id)["draft_capabilities"]
        candidate_rows = [
            row
            for row in capabilities.get("candidate_choices") or ()
            if isinstance(row, dict) and row.get("candidate_id")
        ]
        self.workspace.validate_draft_domain(
            session.draft,
            parent_targets=set(capabilities.get("parent_targets") or ()),
            candidate_ids={str(row["candidate_id"]) for row in candidate_rows},
            candidate_replacements={
                str(row["candidate_id"]): str(row["replaces_stop_id"])
                for row in candidate_rows
                if row.get("replaces_stop_id")
            },
            day_count=int(view["trip"]["day_count"]),
            route_leg_ids=self.valid_segments_for_plan(
                session.run_id, session.accepted_plan_id, trip_id=session.trip_id
            ),
            protected_stop_ids=self.protected_stop_ids(session.run_id, trip_id=session.trip_id),
            parent_day_by_stop=self.parent_day_by_stop(session.run_id, trip_id=session.trip_id),
            parent_order_by_day=self.parent_order_by_day(session.run_id, trip_id=session.trip_id),
            parent_duration_by_stop=self.parent_duration_by_stop(session.run_id, trip_id=session.trip_id),
            parent_time_window_by_stop=self.parent_time_window_by_stop(session.run_id, trip_id=session.trip_id),
            parent_role_by_stop=self.parent_role_by_stop(session.run_id, trip_id=session.trip_id),
            role_constraints_by_stop=self.role_constraints_by_stop(session.run_id, trip_id=session.trip_id),
        )

    def select(
        self,
        session: ProductSession,
        payload: dict[str, Any],
        mutation_token: str | None,
    ) -> None:
        """Keep a validated role preview bound to an atomic selection update."""
        with self.workspace._lock:
            if "mutation_id" in payload and self.workspace.replay_mutation(session, "selection", payload):
                return
            self.workspace.expect_revision(session, payload.get("expected_revision"))
            role_proposal = self._role_proposal_after_revision(session, mutation_token)
            self.workspace.select(session, payload, role_proposal=role_proposal)

    def _role_proposal_after_revision(
        self,
        session: ProductSession,
        mutation_token: str | None,
    ) -> dict[str, Any] | None:
        proposal = session.proposal or {}
        if (proposal.get("role_impact") or {}).get("schema_version") != "evaluated-role-impact-v1":
            if (
                proposal.get("state") == "eligible"
                and proposal.get("parent_plan_id") == session.accepted_plan_id
                and proposal.get("draft_content_hash") == _draft_content_hash(session.draft)
            ):
                refreshed = deepcopy(proposal)
                refreshed["expected_revision"] = session.revision
                refreshed["session_revision"] = session.revision + 1
                return refreshed
            return None
        self.validate_cached_role_proposal(session, mutation_token)
        role_proposal = deepcopy(proposal)
        role_proposal["expected_revision"] = session.revision
        role_proposal["session_revision"] = session.revision + 1
        _attach_role_proposal_integrity(role_proposal, mutation_token)
        return role_proposal

    def resolve_pending_mutation(
        self,
        session: ProductSession,
        action: str,
        payload: dict[str, Any],
        mutation_token: str | None,
    ) -> dict[str, Any] | None:
        with self.workspace._lock:
            self.validate_session_draft(session)
            role_proposal = self._role_proposal_after_revision(session, mutation_token)
            if role_proposal is None:
                self.validate_cached_role_proposal(session, mutation_token)
            return self.workspace.resolve_pending_mutation(
                session,
                action,
                payload,
                role_proposal=role_proposal,
            )

    def validate_cached_role_proposal(
        self,
        session: ProductSession,
        mutation_token: str | None,
    ) -> None:
        """Recompile and compare a persisted role proposal without mutating it."""

        proposal = session.proposal or {}
        role_draft = bool(session.draft) and all(
            operation.type == DraftOperationTypeV2.SET_STOP_ROLE.value for operation in session.draft
        )
        if not proposal or not role_draft:
            return
        if (proposal.get("role_impact") or {}).get("schema_version") != "evaluated-role-impact-v1":
            raise WorkspaceError("draft_role_proposal_invalid", 409)
        if role_draft:
            self.preview(
                session.session_id,
                session.revision,
                mutation_token=mutation_token,
            )

    def draft_impact_preview(self, session: ProductSession, expected_revision: Any) -> dict[str, Any]:
        """Describe persisted draft effects without evaluating or certifying them."""

        self.workspace.expect_revision(session, expected_revision)
        self.validate_session_draft(session)
        bundle, _ = self.load(session.run_id)
        impact_parent = (
            self.acceptance.plan_repository.load(session.accepted_plan_id).to_record(include_content_hash=True)
            if session.accepted_plan_id != bundle.parent_plan.get("plan_id")
            else bundle.parent_plan
        )
        compiler = self.compiler_for_session(session)
        executable_legacy = (
            {name for name in CANONICAL_OPERATIONS if not compiler._unsupported_product_operation(name)}
            if compiler is not None
            else set()
        )
        rows: list[dict[str, Any]] = []
        blocking_codes: list[str] = []
        changed_attribute_by_type = {
            "move_day": ("day",),
            DraftOperationTypeV2.SET_STOP_ROLE.value: ("itinerary_role",),
            DraftOperationTypeV2.SET_STOP_DAY.value: ("day",),
            DraftOperationTypeV2.SET_STOP_ORDER.value: ("day", "sequence_order"),
            DraftOperationTypeV2.SET_STOP_DURATION.value: ("duration",),
            DraftOperationTypeV2.SET_STOP_TIME_WINDOW.value: ("time_window",),
            DraftOperationTypeV2.SET_STOP_COMMITMENT.value: ("commitment",),
            DraftOperationTypeV2.SET_ATTRIBUTE_CONSTRAINT.value: (),
            DraftOperationTypeV2.REPORT_ROUTE_ISSUE.value: ("user_route_report",),
            DraftOperationTypeV2.CHANGE_ROUTE_PREFERENCE.value: ("route_preference",),
        }
        for operation in session.draft:
            kind = operation.type
            addition_readiness = (
                compiler.candidate_addition_readiness(operation.target, operation.parameters.get("day"))
                if compiler and compiler._coherent_product and kind == "add_candidate"
                else None
            )
            if addition_readiness and not addition_readiness["preview_executable"]:
                tier = "draft_only"
                executable = False
                codes = [addition_readiness["status"]]
            elif compiler and compiler._unsupported_product_operation(kind):
                tier = "draft_only"
                executable = False
                codes = ["unsupported_optimizer_mapping"]
            elif kind == DraftOperationTypeV2.SET_STOP_ROLE.value and operation.parameters.get(
                "role"
            ) not in EVALUATED_STOP_ROLES | {"origin", "destination"}:
                tier = "draft_only"
                executable = False
                codes = ["stop_role_evaluation_not_supported"]
            elif kind == DraftOperationTypeV2.SET_STOP_DURATION.value and (
                operation.parameters.get("duration") or {}
            ).get("mode") not in {"exact", "preferred", "minimum", "maximum", "range"}:
                tier = "draft_only"
                executable = False
                codes = ["duration_mode_evaluation_not_supported"]
            elif kind in EVALUATED_TYPED_EDIT_OPERATIONS or kind in executable_legacy:
                tier = "evaluated"
                executable = True
                codes: list[str] = []
            elif kind in DRAFT_ONLY_TYPED_EDIT_OPERATIONS or kind in self.workspace.CONFIRMED_MAP_OPERATIONS:
                tier = "draft_only"
                executable = False
                code = {
                    DraftOperationTypeV2.CHANGE_ROUTE_PREFERENCE.value: ("route_preference_not_supported"),
                    DraftOperationTypeV2.SET_STOP_TIME_WINDOW.value: ("departure_window_evaluation_not_supported"),
                }.get(kind, "full_evaluation_not_supported")
                codes = [code]
            else:
                tier = "draft_only"
                executable = False
                codes = ["draft_operation_not_executable"]
            changed_attributes = changed_attribute_by_type.get(kind, ())
            if kind == DraftOperationTypeV2.SET_ATTRIBUTE_CONSTRAINT.value:
                changed_attributes = (str(operation.parameters.get("attribute") or ""),)
            rows.append(
                {
                    "operation_id": operation.operation_id,
                    "type": kind,
                    "target": operation.target,
                    "feedback_tier": tier,
                    "preview_executable": executable,
                    "evaluated_repair": executable,
                    "changed_attributes": list(changed_attributes),
                    "blocking_codes": codes,
                }
            )
            blocking_codes.extend(codes)
        unique_blocking = list(dict.fromkeys(blocking_codes))
        operation_count = len(rows)
        executable_count = sum(1 for row in rows if row["preview_executable"])
        direct_types = ATOMIC_DIRECT_EDIT_OPERATIONS
        present_direct_types = {row["type"] for row in rows} & direct_types
        mixed = bool(present_direct_types) and (
            len(present_direct_types) != 1 or any(row["type"] not in present_direct_types for row in rows)
        )
        combinations = compiler.capabilities()["executable_combinations"] if compiler else ()
        combination_unsupported = mixed and not any(
            {row["type"] for row in rows}.issubset(set(combination["operations"]))
            and len(rows) <= combination["cardinality"]
            for combination in combinations
        )
        if combination_unsupported:
            unique_blocking.append("draft_evaluated_operation_combination_unsupported")
        unique_blocking = list(dict.fromkeys(unique_blocking))
        return {
            "schema_version": "product-draft-impact-preview-v1",
            "session_id": session.session_id,
            "session_revision": session.revision,
            "parent_plan_id": str(impact_parent.get("plan_id") or ""),
            "parent_plan_content_hash": str(impact_parent.get("content_hash") or ""),
            "certification_status": "not_certified",
            "is_certified": False,
            "operations": rows,
            "summary": {
                "operation_count": operation_count,
                "evaluated_executable_count": executable_count,
                "draft_only_count": operation_count - executable_count,
                "can_run_evaluated_preview": (
                    bool(operation_count) and executable_count == operation_count and not unique_blocking
                ),
                "blocking_codes": unique_blocking,
            },
        }

    def valid_alternatives(self, run_id: str) -> set[str]:
        self.load(run_id)
        return {
            str(plan.get("plan_id") or "")
            for plan in self._geographies[run_id].get("plans", [])
            if plan.get("role") != "original" and plan.get("plan_id")
        }

    def preview(
        self,
        session_id: str,
        expected_revision: Any,
        *,
        mutation_token: str | None = None,
        publish: bool = True,
    ) -> dict[str, Any]:
        with self.workspace._lock:
            session = self.workspace.get(session_id)
            if not publish:
                session = deepcopy(session)
        self.validate_session_draft(session)
        draft_content_hash = _draft_content_hash(session.draft)
        existing = session.proposal or {}
        existing_revision = existing.get("expected_revision")
        cache_matches = (
            existing.get("schema_version") == "draft-preview-v1"
            and existing.get("execution_mode") != "registered_independent_evaluation"
            and (
                existing.get("execution_mode") != "deterministic_repair_pipeline"
                or (existing.get("runtime_execution") or {}).get("schema_version") == "runtime-repair-execution-v1"
            )
            and existing.get("draft_content_hash") == draft_content_hash
            and isinstance(existing_revision, int)
            and existing_revision + 1 == session.revision
            and expected_revision in {existing_revision, session.revision}
        )
        existing_is_role = (existing.get("role_impact") or {}).get("schema_version") == "evaluated-role-impact-v1"
        if existing_is_role:
            _verify_role_proposal_integrity(existing, mutation_token)
        existing_should_be_role = (
            bool(existing)
            and bool(session.draft)
            and all(operation.type == DraftOperationTypeV2.SET_STOP_ROLE.value for operation in session.draft)
        )
        if existing_should_be_role and not existing_is_role:
            raise WorkspaceError("draft_role_proposal_invalid", 409)
        if existing_is_role and not cache_matches:
            raise WorkspaceError("draft_role_proposal_invalid", 409)
        revalidate_cached_role = existing_is_role and cache_matches
        trip_replan = any(row.type == "replan_trip" for row in session.draft)
        if cache_matches and not revalidate_cached_role:
            if not trip_replan:
                return deepcopy(existing)
            from .trip_replanner import validate_planning_bundle

            parent = self.acceptance.plan_repository.load(session.accepted_plan_id).to_record(include_content_hash=True)
            bundle = (existing.get("runtime_execution") or {}).get("planning_bundle") or {}
            try:
                validate_planning_bundle(parent, bundle)
            except WorkspaceError as exc:
                if exc.code != "trip_planning_evidence_expired":
                    raise
                validate_planning_bundle(parent, bundle, check_age=False)
            else:
                return deepcopy(existing)
        if not revalidate_cached_role:
            self.workspace.expect_revision(session, expected_revision)
        self.load(session.run_id)
        if not session.draft:
            raise WorkspaceError("draft_is_empty")
        compiler = self.compiler_for_session(session)
        if compiler is None:
            raise WorkspaceError("draft_preview_not_supported", 409)
        if trip_replan:
            compiled = compiler.compile(session.draft, accepted_plan_id=session.accepted_plan_id, refresh_expired=True)
        else:
            compiled = compiler.compile(session.draft, accepted_plan_id=session.accepted_plan_id)
        certificate = deepcopy(compiled.certificate or {})
        if (
            compiled.schedule_impact is not None
            and compiled.schedule_impact.get("schema_version") == "evaluated-role-impact-v1"
        ):
            certificate = json.loads(
                json.dumps(
                    certificate,
                    allow_nan=False,
                    ensure_ascii=False,
                )
            )
        if revalidate_cached_role:
            certificate = _replay_role_certificate_with_persisted_timestamp(
                certificate,
                existing,
            )
        child = compiled.child_plan or {}
        diff = compiled.diff or {}
        eligible = compiled.state == "eligible"
        repair = None
        geography_plan = None
        if child and diff and certificate:
            runtime_bundle = replace(
                compiled.source_bundle,
                child_plan=child,
                diff=diff,
                certificate=certificate,
                planner_runs=(compiled.planner_run,) if compiled.planner_run else compiled.source_bundle.planner_runs,
                request=(compiled.runtime_execution or {}).get("repair_request", compiled.source_bundle.request),
                metrics={} if compiled.runtime_execution else compiled.source_bundle.metrics,
            )
            repair = build_product_dashboard_view_model(runtime_bundle)["repair"]
            repair["plan_assessment"] = build_plan_assessment(compiler.parent_plan, child, diff, certificate)
            geography_plan = next(
                (
                    deepcopy(plan)
                    for plan in self._geographies[session.run_id].get("plans") or ()
                    if plan.get("plan_id") == child.get("plan_id")
                    and plan.get("content_hash") == child.get("content_hash")
                ),
                None,
            )
            if geography_plan is None and not compiled.route_legs:
                source_child = compiled.source_bundle.child_plan or {}
                source_geography = next(
                    (
                        plan
                        for plan in self._geographies[session.run_id].get("plans") or ()
                        if plan.get("plan_id") == source_child.get("plan_id")
                        and plan.get("content_hash") == source_child.get("content_hash")
                    ),
                    None,
                )
                if source_geography is not None and _route_projection(child) == _route_projection(source_child):
                    geography_plan = _relineage_geography_plan(source_geography, child)
            if geography_plan is None and compiled.route_legs:
                runtime_geography = build_geographic_workspace_v2(
                    runtime_bundle,
                    route_legs_by_plan={
                        compiler.parent_plan_id: compiled.parent_route_legs,
                        str(child.get("plan_id") or ""): compiled.route_legs,
                    },
                )
                geography_plan = next(
                    (
                        deepcopy(plan)
                        for plan in runtime_geography.get("plans") or ()
                        if plan.get("plan_id") == child.get("plan_id")
                        and plan.get("content_hash") == child.get("content_hash")
                    ),
                    None,
                )
                route_validation = certificate.get("route_validation") or {}
                coverage = (geography_plan or {}).get("coverage") or {}
                if (
                    geography_plan is None
                    or coverage.get("complete") is not True
                    or coverage.get("required_leg_count") != route_validation.get("required_leg_count")
                    or coverage.get("road_validated_leg_count") != route_validation.get("road_validated_leg_count")
                    or coverage.get("gap_count") != route_validation.get("missing_leg_count")
                ):
                    raise WorkspaceError("draft_geography_evidence_mismatch", 409)
            if geography_plan:
                geography_plan["role"] = "draft_preview"
                geography_plan["label"] = "Evaluated draft preview"
                for collection_name in ("stops", "route_path", "validated_legs", "gaps"):
                    for feature in geography_plan[collection_name]["features"]:
                        feature["properties"]["role"] = "draft_preview"
        unsafe_stop_fixes = (
            _unsafe_stop_fixes(certificate, compiler.parent_plan, compiler._candidates, compiled.operations)
            if compiled.state == "ineligible"
            else []
        )
        proposal = {
            "schema_version": "draft-preview-v1",
            "state": compiled.state,
            "reason": compiled.reason,
            "eligibility": certificate.get("comparison_eligibility") or "not_evaluated",
            "provenance": (
                "independent_evaluated_combined_edit"
                if compiled.execution_mode == "atomic_combined_independent_evaluation"
                else "independent_evaluated_direct_edit"
                if compiled.execution_mode == "typed_direct_edit_independent_evaluation"
                else "registered_independent_evaluation"
                if compiled.execution_mode == "registered_independent_evaluation"
                else "deterministic_repair_pipeline"
            ),
            "execution_mode": compiled.execution_mode,
            "expected_revision": (existing_revision if revalidate_cached_role else expected_revision),
            "session_revision": (session.revision if revalidate_cached_role else session.revision + 1),
            "draft_content_hash": draft_content_hash,
            "draft_operation_ids": [row.get("operation_id") for row in compiled.operations],
            "message": (
                "The typed draft produced an immutable in-memory child that passed independent evaluation."
                if eligible
                else _ineligible_message(certificate, compiler.parent_plan, unsafe_stop_fixes)
                if compiled.state == "ineligible"
                else "Preview blocked: required road evidence is unavailable. No child was evaluated; the accepted itinerary remains active."
                if compiled.state == "blocked"
                else "The repair did not complete. No child was evaluated; the accepted itinerary remains active."
                if compiled.state == "failed"
                else _over_time_limit_message(compiled.blocking_findings)
                or "No admissible child was produced for independent evaluation. The accepted itinerary remains active."
            ),
            "parent_plan_id": compiler.parent_plan_id,
            "parent_plan_content_hash": compiler.parent_plan.get("content_hash"),
            "child_plan_id": child.get("plan_id"),
            "child_plan_content_hash": child.get("content_hash"),
            "certificate_id": certificate.get("certificate_id"),
            "certificate_content_hash": certificate.get("content_hash"),
            "diff_id": diff.get("diff_id"),
            "diff_content_hash": stable_content_hash(diff) if diff else None,
            "diff_identity": {
                "diff_id": diff.get("diff_id"),
                "parent_plan_id": diff.get("parent_plan_id"),
                "child_plan_id": diff.get("child_plan_id"),
                "content_hash": stable_content_hash(diff) if diff else None,
            },
            "evaluation_status": certificate.get("evaluation_status"),
            "certificate_identity": {
                "certificate_id": certificate.get("certificate_id"),
                "plan_id": certificate.get("plan_id"),
                "plan_content_hash": certificate.get("plan_content_hash"),
                "content_hash": certificate.get("content_hash"),
            },
            "route_validation": deepcopy(certificate.get("route_validation") or {}),
            "route_validation_identity": {
                key: (certificate.get("route_validation") or {}).get(key)
                for key in (
                    "matrix_id",
                    "context_snapshot_id",
                    "source_bundle_id",
                    "source_content_sha256",
                )
            },
            "evidence": {
                "artifact_grounding_status": certificate.get("artifact_grounding_status"),
                "hard_feasibility_status": certificate.get("hard_feasibility_status"),
                "evaluation_status": certificate.get("evaluation_status"),
                "comparison_eligibility": certificate.get("comparison_eligibility"),
                "route_validation": deepcopy(certificate.get("route_validation") or {}),
                "requested_method": (compiled.planner_run or {}).get("method_requested")
                or certificate.get("requested_method"),
                "executed_method": (compiled.planner_run or {}).get("method_executed")
                or certificate.get("executed_method"),
            },
            "geography_plan": geography_plan,
            "compiled_request": {
                "schema_version": "typed-repair-request-v1",
                "source_request_id": compiled.source_request_id,
                "operations": [deepcopy(row) for row in compiled.operations],
            },
            "repair": repair,
        }
        if not certificate:
            proposal["blocking_findings"] = deepcopy(list(compiled.blocking_findings))
        if compiled.runtime_execution is not None:
            proposal["runtime_execution"] = json.loads(json.dumps(compiled.runtime_execution, allow_nan=False))
        elif compiled.execution_mode == "typed_direct_edit_independent_evaluation" and compiled.schedule_impact is None:
            proposal["evaluation_certificate"] = json.loads(json.dumps(certificate, allow_nan=False))
            proposal["plan_diff"] = deepcopy(diff)
        decision_eligible = eligible and certificate.get("comparison_eligibility") == "eligible"
        proposal["decision_eligible"] = decision_eligible
        proposal["ranking_eligible"] = False
        proposal["acceptance_eligible"] = decision_eligible
        proposal["acceptance_blocking_code"] = None if decision_eligible else "proposal_not_eligible"
        if unsafe_stop_fixes:
            proposal["unsafe_stop_fixes"] = unsafe_stop_fixes
        if (
            compiled.schedule_impact is not None
            and compiled.schedule_impact.get("schema_version") == "evaluated-role-impact-v1"
        ):
            route_matrix, _, _ = compiler._runtime_inputs()
            _attach_role_proposal_evidence(
                proposal,
                role_impact=compiled.schedule_impact,
                diff=diff,
                certificate=certificate,
                parent_plan=compiler.parent_plan,
                child_plan=child,
                route_matrix=route_matrix,
                expected_route_legs=compiled.parent_route_legs,
            )
            _attach_role_proposal_integrity(proposal, mutation_token)
            if revalidate_cached_role:
                if proposal != existing:
                    raise WorkspaceError("draft_role_proposal_invalid", 409)
                return deepcopy(existing)
            if publish:
                self.workspace.set_proposal(session, proposal, expected_revision)
            return proposal
        if (
            compiled.schedule_impact is not None
            and compiled.schedule_impact.get("schema_version") == "evaluated-time-window-schedule-impact-v1"
        ):
            route_matrix, _, _ = compiler._runtime_inputs()
            _attach_time_window_proposal_evidence(
                proposal,
                schedule_impact=compiled.schedule_impact,
                diff=diff,
                certificate=certificate,
                parent_plan=compiler.parent_plan,
                child_plan=child,
                route_matrix=route_matrix,
                expected_route_legs=compiled.parent_route_legs,
            )
            if publish:
                self.workspace.set_proposal(session, proposal, expected_revision)
            return proposal
        if compiled.schedule_impact is not None:
            schedule_impact = deepcopy(compiled.schedule_impact)
            schedule_payload = dict(schedule_impact)
            schedule_hash = str(schedule_payload.pop("content_hash", ""))
            parent_schedule = schedule_impact.get("parent") or {}
            child_schedule = schedule_impact.get("child") or {}
            default_visit_minutes = schedule_impact.get("configured_default_visit_minutes")
            duration_cost_policy = schedule_impact.get("duration_cost_policy")
            duration_changes = diff.get("duration_changes")
            if (
                stable_content_hash(schedule_payload) != schedule_hash
                or not isinstance(default_visit_minutes, (int, float))
                or isinstance(default_visit_minutes, bool)
                or not math.isfinite(default_visit_minutes)
                or not 15 <= float(default_visit_minutes) <= 480
                or not _valid_duration_cost_policy(duration_cost_policy)
                or diff.get("schema_version") != "plan-diff-v2"
                or not isinstance(duration_changes, list)
                or not duration_changes
                or diff.get("time_shifts")
                or diff.get("road_changes")
                or any(
                    not _valid_duration_change(
                        change,
                        float(default_visit_minutes),
                        duration_cost_policy,
                    )
                    for change in duration_changes
                )
                or schedule_impact.get("route_matrix_id")
                != (certificate.get("route_validation") or {}).get("matrix_id")
                or parent_schedule.get("plan_id") != compiler.parent_plan_id
                or parent_schedule.get("plan_content_hash") != compiler.parent_plan.get("content_hash")
                or child_schedule.get("plan_id") != child.get("plan_id")
                or child_schedule.get("plan_content_hash") != child.get("content_hash")
            ):
                raise WorkspaceError("draft_schedule_evidence_mismatch", 409)
            proposal["schedule_impact"] = schedule_impact
            proposal["plan_diff"] = deepcopy(diff)
            certificate_metrics = certificate.get("metrics") or {}
            schedule_metrics = {
                key: value
                for key, value in certificate_metrics.items()
                if key.startswith("day_") or key.startswith("route_") or key == "schedule_missing_opening_window_count"
            }
            accounting_metrics = {
                key: value for key, value in schedule_metrics.items() if key != "schedule_missing_opening_window_count"
            }
            certificate_warning_codes = [row.get("code") for row in certificate.get("warnings") or ()]
            certificate_failure_codes = [row.get("code") for row in certificate.get("failures") or ()]
            missing_window_ids = child_schedule.get("missing_opening_window_stop_ids") or []
            warning_codes = ["opening_window_evidence_missing"] if missing_window_ids else []
            schedule_blocking_codes = list(child_schedule.get("blocking_codes") or ())
            failure_codes = certificate_failure_codes
            expected_schedule_outcome = (
                ("FAILED", "ineligible")
                if failure_codes
                else ("PASSED_WITH_WARNINGS", "eligible")
                if warning_codes
                else ("PASSED", "eligible")
            )
            if (
                accounting_metrics != child_schedule.get("metrics")
                or schedule_metrics.get("schedule_missing_opening_window_count") != float(len(missing_window_ids))
                or warning_codes != certificate_warning_codes
                or any(code not in failure_codes for code in schedule_blocking_codes)
                or (
                    certificate.get("evaluation_status"),
                    certificate.get("comparison_eligibility"),
                )
                != expected_schedule_outcome
            ):
                raise WorkspaceError("draft_schedule_evidence_mismatch", 409)
            certificate_schedule_payload = {
                "schema_version": "evaluated-duration-certificate-schedule-evidence-v1",
                "certificate_record": json.loads(json.dumps(certificate, allow_nan=False)),
                "certificate_id": certificate.get("certificate_id"),
                "certificate_content_hash": certificate.get("content_hash"),
                "plan_id": certificate.get("plan_id"),
                "plan_content_hash": certificate.get("plan_content_hash"),
                "evaluator_version": certificate.get("evaluator_version"),
                "evaluation_status": certificate.get("evaluation_status"),
                "comparison_eligibility": certificate.get("comparison_eligibility"),
                "warning_codes": warning_codes,
                "failure_codes": failure_codes,
                "schedule_metrics": schedule_metrics,
            }
            proposal["certificate_schedule_evidence"] = {
                **certificate_schedule_payload,
                "content_hash": stable_content_hash(certificate_schedule_payload),
            }
            duration_eligible = certificate.get("comparison_eligibility") == "eligible"
            proposal["decision_eligible"] = duration_eligible
            proposal["ranking_eligible"] = False
            proposal["acceptance_eligible"] = duration_eligible
            proposal["acceptance_blocking_code"] = None if duration_eligible else "proposal_not_eligible"
            proposal["schedule_impact_identity"] = {
                "content_hash": schedule_hash,
                "evaluator_version": schedule_impact.get("evaluator_version"),
                "route_matrix_id": schedule_impact.get("route_matrix_id"),
                "parent_plan_id": parent_schedule.get("plan_id"),
                "parent_plan_content_hash": parent_schedule.get("plan_content_hash"),
                "child_plan_id": child_schedule.get("plan_id"),
                "child_plan_content_hash": child_schedule.get("plan_content_hash"),
                "certificate_id": certificate.get("certificate_id"),
                "certificate_content_hash": certificate.get("content_hash"),
            }
        if publish:
            self.workspace.set_proposal(session, proposal, expected_revision)
        return proposal

    def registered_proposal(self, session_id: str, expected_revision: Any) -> dict[str, Any]:
        session = self.workspace.get(session_id)
        bundle, view = self.load(session.run_id)
        if not (bundle.child_plan and bundle.certificate and bundle.diff):
            raise WorkspaceError("registered_repair_unavailable", 409)
        proposal = {
            "state": "eligible",
            "provenance": "registered_fixture_artifacts",
            "message": "Registered repair ready for comparison and evidence review.",
            "parent_plan_id": bundle.parent_plan["plan_id"],
            "child_plan_id": bundle.child_plan["plan_id"],
            "certificate_id": bundle.certificate.get("certificate_id"),
            "diff_id": bundle.diff.get("diff_id"),
            "repair": view["repair"],
        }
        self.workspace.set_proposal(session, proposal, expected_revision)
        return proposal
