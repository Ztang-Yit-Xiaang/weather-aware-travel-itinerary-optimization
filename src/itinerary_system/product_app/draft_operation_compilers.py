"""Per-operation compile steps (order, duration, endpoint roles, role, time window) of the frozen draft compiler."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from ..evaluation import PlanEvaluator, PlanEvaluatorConfig
from ..plans.diff import PlanDiffBuilder
from ..research_artifacts import PlanArtifactV2, PlannerRun, stable_content_hash
from .draft_compiler_support import (  # noqa: F401  (re-exported: callers import these from here)
    _candidate_parameter,
    _endpoint_roles,
    _finite_unit_interval,
    _operation_record,
    _plan_artifact,
    _plan_stop_ids,
    _record,
    _route_matrix,
    _stop_id,
    _unevaluated_outcome,
    _valid_day,
    _verify_certificate_id,
    _verify_diff,
)
from .draft_types import (  # noqa: F401  (re-exported: callers import these from here)
    _DAY_ANCHORS,
    _PREFERENCES,
    CANONICAL_OPERATIONS,
    LEGACY_CAPABILITY_OPERATIONS,
    CompiledDraftPreview,
    ExecutableCandidate,
)
from .evaluated_stop_edits import (
    ROLE_SOURCE,
    EvaluatedStopDurationCompiler,
    EvaluatedStopOrderCompiler,
    EvaluatedStopRoleCompiler,
    EvaluatedStopTimeWindowCompiler,
    _enforce_role_constraints,
    _reordered_stop_records,
    _role_constraints_by_target,
    _route_legs,
)
from .workspace import WorkspaceError


class OperationCompilersMixin:
    def _compile_stop_sequence(
        self,
        operations: tuple[dict[str, Any], ...],
    ) -> CompiledDraftPreview:
        route_matrix, day_config, _ = self._runtime_inputs()
        compiler = EvaluatedStopOrderCompiler(
            parent=self._parent_artifact,
            route_matrix=route_matrix,
            start_anchor_by_day=day_config.start_anchor_by_day,
            end_anchor_by_day=day_config.end_anchor_by_day,
            max_day_minutes=day_config.max_day_minutes,
            default_visit_minutes=day_config.default_visit_minutes,
        )
        artifacts = (
            compiler.compile_day(operations)
            if all(row["type"] in {"move_day", "set_stop_day"} for row in operations)
            else compiler.compile(operations)
        )
        child = artifacts.child_plan.to_record()
        diff = artifacts.diff.to_record()
        certificate = artifacts.certificate.to_record()
        self._verify_pipeline_artifacts(child, diff, certificate)
        eligible = certificate.get("comparison_eligibility") == "eligible" and certificate.get("evaluation_status") in {
            "PASSED",
            "PASSED_WITH_WARNINGS",
        }
        return CompiledDraftPreview(
            state="eligible" if eligible else "ineligible",
            reason=None if eligible else "independent_evaluation_failed",
            source_request_id=artifacts.source_request_id,
            operations=operations,
            source_bundle=self._base_bundle,
            child_plan=child,
            diff=diff,
            certificate=certificate,
            planner_run=artifacts.planner_run.to_record(),
            parent_route_legs=artifacts.parent_route_legs,
            route_legs=artifacts.route_legs,
            schedule_impact=artifacts.schedule_impact,
            execution_mode="typed_direct_edit_independent_evaluation",
        )

    def _compile_stop_duration(
        self,
        operations: tuple[dict[str, Any], ...],
    ) -> CompiledDraftPreview:
        route_matrix, day_config, _ = self._runtime_inputs()
        artifacts = EvaluatedStopDurationCompiler(
            parent=self._parent_artifact,
            route_matrix=route_matrix,
            start_anchor_by_day=day_config.start_anchor_by_day,
            end_anchor_by_day=day_config.end_anchor_by_day,
            max_day_minutes=day_config.max_day_minutes,
            default_visit_minutes=day_config.default_visit_minutes,
        ).compile(operations)
        child = artifacts.child_plan.to_record()
        diff = artifacts.diff.to_record()
        certificate = artifacts.certificate.to_record()
        self._verify_pipeline_artifacts(child, diff, certificate)
        eligible = certificate.get("comparison_eligibility") == "eligible" and certificate.get("evaluation_status") in {
            "PASSED",
            "PASSED_WITH_WARNINGS",
        }
        return CompiledDraftPreview(
            state="eligible" if eligible else "ineligible",
            reason=None if eligible else "independent_evaluation_failed",
            source_request_id=artifacts.source_request_id,
            operations=operations,
            source_bundle=self._base_bundle,
            child_plan=child,
            diff=diff,
            certificate=certificate,
            planner_run=artifacts.planner_run.to_record(),
            parent_route_legs=artifacts.parent_route_legs,
            route_legs=artifacts.route_legs,
            schedule_impact=artifacts.schedule_impact,
            execution_mode="typed_direct_edit_independent_evaluation",
        )

    def _has_endpoint_role_edit(self, operations: tuple[dict[str, Any], ...]) -> bool:
        roles = {_stop_id(stop): stop.get("itinerary_role") for stop in self.parent_plan["selected_stops"]}
        return any(
            row["type"] == "set_stop_role"
            and (
                row["parameters"].get("role") in {"origin", "destination"}
                or roles.get(row["target"]) in {"origin", "destination"}
            )
            for row in operations
        )

    def _endpoint_projection(self, operations: tuple[dict[str, Any], ...]) -> PlanArtifactV2:
        days = self._expected_day_stops(operations)
        original = {row["day"]: list(row["stop_ids"]) for row in self.parent_plan["ordered_days"]}
        affected = {day for day in days if days[day] != original[day]}
        stops = _reordered_stop_records(self._parent_artifact, days, affected, allow_day_changes=True)
        lookup = {_stop_id(stop): dict(stop) for stop in stops}
        constraints = _role_constraints_by_target(self._parent_artifact)
        for row in operations:
            if row["type"] != "set_stop_role":
                continue
            target, role = row["target"], row["parameters"]["role"]
            if role not in {"attraction", "activity", "meal", "rest_stop", "scenic_stop", "origin", "destination"}:
                raise WorkspaceError("stop_role_evaluation_not_supported", 409)
            _enforce_role_constraints(target, role, constraints.get(target, ()))
            lookup[target]["itinerary_role"] = role
            lookup[target]["itinerary_role_source"] = ROLE_SOURCE
        sequence = tuple(stop for day in sorted(days) for stop in days[day])
        return replace(
            self._parent_artifact,
            selected_stops=tuple(lookup[_stop_id(stop)] for stop in stops),
            sequence=sequence,
            ordered_days=tuple({"day": day, "stop_ids": tuple(days[day])} for day in sorted(days)),
            day_assignments={stop: day for day in days for stop in days[day]},
        )

    def _compile_endpoint_roles(self, operations: tuple[dict[str, Any], ...]) -> CompiledDraftPreview:
        projected = self._endpoint_projection(operations)
        matrix, parent_config, _ = self._runtime_inputs()
        _, config, _ = self.for_parent(projected.to_record())._runtime_inputs()
        order = EvaluatedStopOrderCompiler(
            parent=projected,
            route_matrix=matrix,
            start_anchor_by_day=config.start_anchor_by_day,
            end_anchor_by_day=config.end_anchor_by_day,
            max_day_minutes=config.max_day_minutes,
            default_visit_minutes=config.default_visit_minutes,
        )
        old_days = {row["day"]: list(row["stop_ids"]) for row in self.parent_plan["ordered_days"]}
        route_ids = dict(projected.route_ids_by_day)
        for row in projected.ordered_days:
            day, stops = row["day"], list(row["stop_ids"])
            if (
                stops != old_days[day]
                or config.start_anchor_by_day[day] != parent_config.start_anchor_by_day[day]
                or config.end_anchor_by_day[day] != parent_config.end_anchor_by_day[day]
            ):
                route_ids[day] = order._route_id(day, stops)
        seed = {
            "parent": self._parent_artifact.content_hash,
            "operations": [{key: row[key] for key in ("type", "target", "parameters")} for row in operations],
            "projection": projected.content_hash,
            "route_ids": route_ids,
        }
        identity = stable_content_hash(seed)
        run_id, request_id = f"trip_endpoint_run_{identity}", f"trip_endpoint_{identity}"
        child = replace(
            projected,
            plan_id=f"plan_{identity}",
            parent_plan_id=self.parent_plan_id,
            source_run_id=run_id,
            planning_request_id=request_id,
            route_ids_by_day=route_ids,
            modeled_metrics={},
            context_exposure_components={},
            change_components={},
            certificate_id=None,
            created_at="",
        )
        planner = PlannerRun(
            run_id=run_id,
            parent_run_id=self._parent_artifact.source_run_id or None,
            planning_request_id=request_id,
            catalog_snapshot_id=child.catalog_snapshot_id,
            context_snapshot_id=child.context_snapshot_id,
            planner_specification_id="typed_trip_endpoints_v1",
            method_requested="typed_trip_endpoints_v1",
            method_executed="typed_trip_endpoints_v1",
            execution_status="COMPLETED",
            solver_backend="typed_direct_edits",
            result_plan_id=child.plan_id,
        )
        evaluator = PlanEvaluator(
            route_matrix=matrix,
            planner_runs={run_id: planner},
            reference_plan=self._parent_artifact,
            config=PlanEvaluatorConfig(
                strict_routes=True,
                max_day_minutes=config.max_day_minutes,
                day_start_time=config.day_start_time,
                default_visit_minutes=config.default_visit_minutes,
                start_anchor_by_day=config.start_anchor_by_day,
                end_anchor_by_day=config.end_anchor_by_day,
                require_lodging_assignments=bool(child.lodging_assignments),
                include_schedule_metrics=True,
            ),
        )
        certificate = evaluator.evaluate_final_plan(child, planner_run=planner).to_record()
        diff = (
            PlanDiffBuilder(default_visit_minutes=config.default_visit_minutes)
            .diff(self._parent_artifact, child)
            .to_record()
        )
        return CompiledDraftPreview(
            state="eligible" if certificate["eligible"] else "ineligible",
            reason=None if certificate["eligible"] else "independent_evaluation_failed",
            source_request_id=request_id,
            operations=operations,
            source_bundle=self._base_bundle,
            child_plan=child.to_record(),
            diff=diff,
            certificate=certificate,
            planner_run=planner.to_record(),
            parent_route_legs=_route_legs(
                self._parent_artifact, matrix, parent_config.start_anchor_by_day, parent_config.end_anchor_by_day
            ),
            route_legs=_route_legs(child, matrix, config.start_anchor_by_day, config.end_anchor_by_day),
        )

    def _compile_stop_role(
        self,
        operations: tuple[dict[str, Any], ...],
    ) -> CompiledDraftPreview:
        if self._has_endpoint_role_edit(operations):
            return self._compile_endpoint_roles(operations)
        route_matrix, day_config, _ = self._runtime_inputs()
        artifacts = EvaluatedStopRoleCompiler(
            parent=self._parent_artifact,
            route_matrix=route_matrix,
            start_anchor_by_day=day_config.start_anchor_by_day,
            end_anchor_by_day=day_config.end_anchor_by_day,
            max_day_minutes=day_config.max_day_minutes,
            default_visit_minutes=day_config.default_visit_minutes,
            day_start_time=day_config.day_start_time,
        ).compile(operations)
        child = artifacts.child_plan.to_record()
        diff = artifacts.diff.to_record()
        certificate = artifacts.certificate.to_record()
        self._verify_pipeline_artifacts(child, diff, certificate)
        eligible = certificate.get("comparison_eligibility") == "eligible" and certificate.get("evaluation_status") in {
            "PASSED",
            "PASSED_WITH_WARNINGS",
        }
        return CompiledDraftPreview(
            state="eligible" if eligible else "ineligible",
            reason=None if eligible else "independent_evaluation_failed",
            source_request_id=artifacts.source_request_id,
            operations=operations,
            source_bundle=self._base_bundle,
            child_plan=child,
            diff=diff,
            certificate=certificate,
            planner_run=artifacts.planner_run.to_record(),
            parent_route_legs=artifacts.parent_route_legs,
            route_legs=artifacts.route_legs,
            schedule_impact=artifacts.schedule_impact,
            execution_mode="typed_direct_edit_independent_evaluation",
        )

    def _compile_stop_time_window(
        self,
        operations: tuple[dict[str, Any], ...],
    ) -> CompiledDraftPreview:
        route_matrix, day_config, _ = self._runtime_inputs()
        artifacts = EvaluatedStopTimeWindowCompiler(
            parent=self._parent_artifact,
            route_matrix=route_matrix,
            start_anchor_by_day=day_config.start_anchor_by_day,
            end_anchor_by_day=day_config.end_anchor_by_day,
            max_day_minutes=day_config.max_day_minutes,
            default_visit_minutes=day_config.default_visit_minutes,
            day_start_time=day_config.day_start_time,
        ).compile(operations)
        child = artifacts.child_plan.to_record()
        diff = artifacts.diff.to_record()
        certificate = artifacts.certificate.to_record()
        self._verify_pipeline_artifacts(child, diff, certificate)
        eligible = certificate.get("comparison_eligibility") == "eligible" and certificate.get("evaluation_status") in {
            "PASSED",
            "PASSED_WITH_WARNINGS",
        }
        return CompiledDraftPreview(
            state="eligible" if eligible else "ineligible",
            reason=None if eligible else "independent_evaluation_failed",
            source_request_id=artifacts.source_request_id,
            operations=operations,
            source_bundle=self._base_bundle,
            child_plan=child,
            diff=diff,
            certificate=certificate,
            planner_run=artifacts.planner_run.to_record(),
            parent_route_legs=artifacts.parent_route_legs,
            route_legs=artifacts.route_legs,
            schedule_impact=artifacts.schedule_impact,
            execution_mode="typed_direct_edit_independent_evaluation",
        )

    def _exact_replacement(
        self,
        operations: tuple[dict[str, Any], ...],
    ) -> ExecutableCandidate | None:
        if len(operations) != 1 or operations[0]["type"] != "replace_nearby":
            return None
        row = operations[0]
        candidate = self._candidates[_candidate_parameter(row["parameters"])]
        return candidate
