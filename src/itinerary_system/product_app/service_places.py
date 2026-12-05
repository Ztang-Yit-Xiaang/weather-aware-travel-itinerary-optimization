"""Place search, interest regions and map snap methods of the product service."""

from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime
from typing import Any

from .candidate_discovery import discover_poi_candidates
from .interest_regions import discover_interest_regions
from .map_interactions import SnapPreviewV1
from .models import (
    DraftOperationV1,
    ProductSession,
)
from .poi_catalog import POICatalogError, ProductPOICatalogV1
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
from .workspace import WorkspaceError


class PlacesServiceMixin:
    def statewide_poi_search(self, session: ProductSession, *, query: str, limit: int) -> dict[str, Any]:
        """Search source-backed California places without claiming route feasibility."""

        if not isinstance(query, str) or len(query) > 120:
            raise WorkspaceError("poi_search_query_invalid", 422)
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 20:
            raise WorkspaceError("poi_search_limit_invalid", 422)
        manifest = (
            self.registry.repository_root
            / "configs"
            / "product_poi_catalogs"
            / "california_statewide"
            / "manifest.json"
        )
        try:
            catalog = ProductPOICatalogV1.load(manifest)
            places = catalog.search(query, limit=limit)
        except POICatalogError as exc:
            raise WorkspaceError("statewide_poi_catalog_invalid", 503) from exc
        return {
            "schema_version": "product-poi-statewide-discovery-v1",
            "session_id": session.session_id,
            "session_revision": session.revision,
            "catalog": {
                "catalog_id": catalog.catalog_id,
                "catalog_sha256": catalog.manifest_sha256,
                "generated_at": catalog.generated_at,
                "scope": "bounded_california_statewide_discovery",
            },
            "places": [
                {
                    "place_id": place.place_id,
                    "name": place.name,
                    "aliases": list(place.aliases),
                    "categories": list(place.place_categories),
                    "region_id": place.region_id,
                    "display_coordinate": {
                        "longitude": place.display_coordinate.longitude,
                        "latitude": place.display_coordinate.latitude,
                    },
                    "route_status": "route_validation_required",
                    "road_validated_access": False,
                    "recommendation_status": "not_evaluated",
                }
                for place in places
            ],
        }

    def poi_candidates(
        self,
        session: ProductSession,
        *,
        expected_revision: int,
        day: int,
        route_leg_id: str,
        replacement_target_id: str | None,
        role: str | None,
        maximum_detour_minutes: float,
        limit: int,
    ) -> dict[str, Any]:
        """Discover candidates without mutating session or accepted-plan state."""

        self.workspace.expect_revision(session, expected_revision)
        bundle, _ = self.load(session.run_id)
        view = self.workspace_view_for_session(session)
        parent_plan = self.compiler_for_session(session).parent_plan
        day_count = int(view["trip"]["day_count"])
        if isinstance(day, bool) or not 1 <= day <= day_count:
            raise WorkspaceError("selected_day_invalid", 422)
        record = self.registry.get(session.run_id)
        return discover_poi_candidates(
            repository_root=self.registry.repository_root,
            session_id=session.session_id,
            session_revision=session.revision,
            trip_id=record.trip_id,
            accepted_plan_id=session.accepted_plan_id,
            day=day,
            route_leg_id=route_leg_id,
            geography=view["geography"],
            route_matrix_record=bundle.route_matrix or {},
            parent_plan=parent_plan,
            registered_bundles=tuple(self._evidence_bundles[session.run_id].values()),
            replacement_target_id=replacement_target_id,
            role=role,
            maximum_detour_minutes=maximum_detour_minutes,
            limit=limit,
        )

    def interest_plan_context(
        self,
        session: ProductSession,
        plan_id: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str]:
        """Resolve read-only exploration against the accepted plan or current evaluated child."""
        self.load(session.run_id)
        pointer, parent, snapshot = self._current_baseline(session.run_id, session.trip_id)
        if pointer["accepted_plan_id"] != session.accepted_plan_id:
            raise WorkspaceError("acceptance_pointer_conflict", 409)
        compiler = self.compiler_for_session(session)
        if plan_id is None or plan_id == session.accepted_plan_id:
            geography = (
                snapshot.get("geography_plan")
                if snapshot
                else next(
                    (
                        plan
                        for plan in self._geographies[session.run_id]["plans"]
                        if plan["plan_id"] == parent["plan_id"]
                    ),
                    None,
                )
            )
            if (
                not isinstance(geography, dict)
                or geography.get("content_hash") != parent["content_hash"]
                or geography.get("plan_id") != parent["plan_id"]
            ):
                raise WorkspaceError("acceptance_snapshot_invalid", 409)
            return parent, geography, compiler._base_bundle.route_matrix or {}, "accepted"
        proposal = session.proposal or {}
        if (
            proposal.get("state") != "eligible"
            or proposal.get("child_plan_id") != plan_id
            or proposal.get("parent_plan_id") != parent["plan_id"]
            or proposal.get("parent_plan_content_hash") != parent["content_hash"]
            or proposal.get("draft_content_hash") != _draft_content_hash(session.draft)
        ):
            raise WorkspaceError("interest_preview_unavailable", 409)
        compiled = compiler.compile(session.draft, accepted_plan_id=session.accepted_plan_id, read_only=True)
        child, certificate = compiled.child_plan or {}, compiled.certificate or {}
        if (
            compiled.state != "eligible"
            or certificate.get("comparison_eligibility") != "eligible"
            or child.get("plan_id") != plan_id
            or child.get("content_hash") != proposal.get("child_plan_content_hash")
        ):
            raise WorkspaceError("interest_preview_unavailable", 409)
        geography = self._accepted_geography_plan(
            session.run_id,
            compiler,
            compiled,
            child,
            compiled.diff or {},
            certificate,
        )
        geography["role"], geography["label"] = "evaluated_preview", "Evaluated preview"
        return child, geography, compiled.source_bundle.route_matrix or {}, "evaluated_preview"

    def interest_regions(
        self,
        session: ProductSession,
        *,
        expected_revision: int,
        day: int,
        route_leg_id: str,
        replacement_target_id: str | None,
        role: str | None,
        maximum_detour_minutes: float,
        nature_preference: float,
        plan_id: str | None = None,
        focus_stop_id: str | None = None,
        radius_km: float = 5.0,
        search_area: str = "visitor_area",
        refresh_places: bool = False,
    ) -> dict[str, Any]:
        self.workspace.expect_revision(session, expected_revision)
        accepted_pointer = self.acceptance.load_pointer(session.trip_id)
        parent_plan, geography, matrix, scope = self.interest_plan_context(session, plan_id)
        days = {row["day"] for row in parent_plan.get("ordered_days") or ()}
        if isinstance(day, bool) or day not in days:
            raise WorkspaceError("selected_day_invalid", 422)
        record = self.registry.get(session.run_id)
        response = discover_interest_regions(
            repository_root=self.registry.repository_root,
            session_id=session.session_id,
            session_revision=session.revision,
            trip_id=record.trip_id,
            accepted_plan_id=parent_plan["plan_id"],
            day=day,
            route_leg_id=route_leg_id,
            geography={"plans": [geography]},
            route_matrix_record={"schema_version": "route-matrix-v1", **matrix},
            parent_plan=parent_plan,
            registered_bundles=tuple(self._evidence_bundles[session.run_id].values()),
            replacement_target_id=replacement_target_id,
            role=role,
            maximum_detour_minutes=maximum_detour_minutes,
            nature_preference=nature_preference,
            focus_stop_id=focus_stop_id,
            radius_km=radius_km,
            search_area=search_area,
            place_cache=self.nearby_places,
            refresh_places=refresh_places,
        )
        self.workspace.expect_revision(session, expected_revision)
        response.update(
            {
                "exploration_plan_id": parent_plan["plan_id"],
                "exploration_plan_content_hash": parent_plan["content_hash"],
                "plan_scope": scope,
                "accepted_plan_id": session.accepted_plan_id,
                "accepted_plan_content_hash": accepted_pointer["accepted_plan_content_hash"],
            }
        )
        return response

    def resolve_validated_route_context(
        self,
        *,
        session: ProductSession,
        route_leg_id: str,
        selected_day: int,
    ) -> tuple[
        tuple[str, tuple[float, float]],
        tuple[str, tuple[float, float]],
    ]:
        """Resolve one exact accepted-plan leg into authoritative insertion endpoints."""

        view = self.workspace_view_for_session(session)
        plans = [plan for plan in view["geography"].get("plans", []) if plan.get("plan_id") == session.accepted_plan_id]
        if len(plans) != 1:
            raise WorkspaceError("accepted_route_context_unavailable", 409)
        matches = [
            feature
            for feature in plans[0].get("validated_legs", {}).get("features", [])
            if feature.get("properties", {}).get("route_leg_id") == route_leg_id
        ]
        if not matches:
            raise WorkspaceError("selected_route_segment_not_found", 422)
        if len(matches) != 1:
            raise WorkspaceError("selected_route_segment_ambiguous", 409)
        feature = matches[0]
        properties = feature.get("properties")
        geometry = feature.get("geometry")
        if not isinstance(properties, dict) or not isinstance(geometry, dict):
            raise WorkspaceError("selected_route_segment_invalid", 409)
        allowed_days = {
            value
            for value in (
                properties.get("day"),
                properties.get("from_day"),
                properties.get("to_day"),
            )
            if isinstance(value, int) and not isinstance(value, bool)
        }
        if allowed_days and selected_day not in allowed_days:
            raise WorkspaceError("selected_route_segment_day_mismatch", 422)
        coordinates = geometry.get("coordinates")
        if geometry.get("type") != "LineString" or not isinstance(coordinates, list) or len(coordinates) < 2:
            raise WorkspaceError("selected_route_segment_invalid", 409)
        origin_id = str(properties.get("origin_id") or "")
        destination_id = str(properties.get("destination_id") or "")
        if not origin_id or not destination_id:
            raise WorkspaceError("selected_route_segment_invalid", 409)
        return (
            (origin_id, _route_endpoint(coordinates[0])),
            (destination_id, _route_endpoint(coordinates[-1])),
        )

    def store_map_snap_preview(
        self,
        *,
        session: ProductSession,
        preview: SnapPreviewV1,
        selected_day: int,
        route_leg_id: str | None,
        predecessor_id: str | None,
        successor_id: str | None,
        travel_mode: str,
        target_waypoint_id: str | None,
    ) -> None:
        """Retain only executable route-checked previews for an explicit confirmation."""

        if preview.operation_intent not in self.workspace.CONFIRMED_MAP_OPERATIONS:
            return
        if not preview.draft_append_allowed or preview.validation_state != "route_checked":
            return
        if not route_leg_id or not predecessor_id or not successor_id:
            raise WorkspaceError("snap_preview_route_context_required", 409)
        if preview.operation_intent == "relocate_custom_waypoint":
            current = self.resolve_custom_waypoint(session, target_waypoint_id)
            insertion = current["insertion"]
            if (
                current["day"] != selected_day
                or insertion["route_leg_id"] != route_leg_id
                or insertion["predecessor_id"] != predecessor_id
                or insertion["successor_id"] != successor_id
                or insertion["travel_mode"] != travel_mode
            ):
                raise WorkspaceError("waypoint_insertion_context_mismatch", 409)
        elif target_waypoint_id is not None:
            raise WorkspaceError("unexpected_target_waypoint", 422)
        try:
            expires_at = datetime.fromisoformat(preview.expires_at)
        except ValueError:
            raise WorkspaceError("snap_preview_invalid", 409) from None
        if expires_at.tzinfo is None or expires_at.utcoffset() is None:
            raise WorkspaceError("snap_preview_invalid", 409)
        with self._map_preview_lock:
            self._purge_map_snap_previews_locked()
            while len(self._map_snap_previews) >= self.MAX_STORED_SNAP_PREVIEWS:
                self._map_snap_previews.pop(next(iter(self._map_snap_previews)))
            self._map_snap_previews[preview.snap_preview_id] = _StoredSnapPreview(
                preview=preview,
                session_id=session.session_id,
                session_revision=session.revision,
                accepted_plan_id=session.accepted_plan_id,
                selected_day=selected_day,
                route_leg_id=route_leg_id,
                predecessor_id=predecessor_id,
                successor_id=successor_id,
                travel_mode=travel_mode,
                operation_intent=preview.operation_intent,
                target_waypoint_id=target_waypoint_id,
                expires_at=expires_at,
            )

    def confirm_map_snap_preview(
        self,
        *,
        session: ProductSession,
        snap_preview_id: str,
        payload: dict[str, Any],
    ) -> DraftOperationV1:
        """Resolve one stored preview into exactly one persistent typed operation."""

        with self._map_preview_lock:
            entry = self._map_snap_previews.get(snap_preview_id)
            if entry is None:
                self._purge_map_snap_previews_locked()
                raise WorkspaceError("snap_preview_not_found", 404)
            if entry.session_id != session.session_id:
                raise WorkspaceError("snap_preview_session_mismatch", 403)
            if entry.consumed:
                raise WorkspaceError("snap_preview_already_consumed", 409)
            if datetime.now(UTC) >= entry.expires_at:
                self._map_snap_previews.pop(snap_preview_id, None)
                raise WorkspaceError("snap_preview_expired", 410)
            expected_revision = payload.get("expected_revision")
            self.workspace.expect_revision(session, expected_revision)
            self.validate_session_draft(session)
            if (
                entry.session_revision != session.revision
                or entry.accepted_plan_id != session.accepted_plan_id
                or entry.preview.operation_intent != entry.operation_intent
                or not entry.preview.draft_append_allowed
                or entry.preview.validation_state != "route_checked"
            ):
                raise WorkspaceError("stale_snap_preview", 409)
            if entry.preview.confirmation_required and payload.get("warning_acknowledged") is not True:
                raise WorkspaceError("snap_warning_acknowledgement_required", 409)

            operation_type = entry.operation_intent
            if operation_type == "relocate_custom_waypoint":
                existing = self.resolve_custom_waypoint(session, entry.target_waypoint_id)
                for field in ("name", "role", "duration"):
                    if field in payload and payload[field] != existing[field]:
                        raise WorkspaceError("relocation_metadata_mismatch", 422)
                target = str(entry.target_waypoint_id)
                name = existing["name"]
                role = existing["role"]
                duration = deepcopy(existing["duration"])
            else:
                required_metadata = {"name", "role", "duration"}
                if not required_metadata.issubset(payload):
                    raise WorkspaceError("confirmed_waypoint_metadata_required", 422)
                target = entry.preview.entity_id
                name_value = payload.get("name")
                name = name_value.strip() if isinstance(name_value, str) else name_value
                role = payload.get("role")
                duration = deepcopy(payload.get("duration"))

            preview_payload = entry.preview.as_dict()
            parameters = {
                "schema_version": "confirmed-map-operation-v1",
                "snap_preview_id": snap_preview_id,
                "waypoint_id": target,
                "name": name,
                "day": entry.selected_day,
                "role": role,
                "duration": duration,
                "raw_coordinate": preview_payload["raw_coordinate"],
                "snapped_coordinate": preview_payload["snapped_coordinate"],
                "selected_access_point": preview_payload["selected_access_point"],
                "insertion": {
                    "route_leg_id": entry.route_leg_id,
                    "predecessor_id": entry.predecessor_id,
                    "successor_id": entry.successor_id,
                    "travel_mode": entry.travel_mode,
                },
                "affected_route_legs": preview_payload["affected_route_legs"],
            }
            evidence_refs = tuple(f"route_query:{leg.query_hash}" for leg in entry.preview.affected_route_legs)
            operation = self.workspace.append_confirmed_map_operation(
                session,
                expected_revision=expected_revision,
                operation_type=operation_type,
                target=target,
                parameters=parameters,
                evidence_refs=evidence_refs,
            )
            entry.consumed = True
            return operation

    def resolve_custom_waypoint(
        self,
        session: ProductSession,
        target_waypoint_id: str | None,
    ) -> dict[str, Any]:
        if not target_waypoint_id:
            raise WorkspaceError("target_waypoint_required", 422)
        resolved = self.workspace.reduce_confirmed_map_draft(session.draft).get(target_waypoint_id)
        if resolved is None:
            raise WorkspaceError("custom_waypoint_not_found", 422)
        return deepcopy(resolved)

    def _purge_map_snap_previews_locked(self) -> None:
        now = datetime.now(UTC)
        expired = [key for key, entry in self._map_snap_previews.items() if now >= entry.expires_at]
        for key in expired:
            self._map_snap_previews.pop(key, None)
