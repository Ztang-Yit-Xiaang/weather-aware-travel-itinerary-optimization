"""Copilot conversation methods of the product service."""

from __future__ import annotations

import asyncio
import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from .conversations import ConversationError
from .copilot import (
    CopilotAdapter,
    CopilotContractError,
    DeterministicCopilotAdapter,
    validate_copilot_interpretation,
)
from .copilot_answers import answer_plan_question, build_trip_facts, looks_like_plan_question
from .copilot_memory import bound_records, context_binding, derive_memory, empty_memory, project_capabilities
from .copilot_prompt import PROMPT_VERSION, prompt_sha256
from .draft_compiler import CANONICAL_OPERATIONS
from .models import (
    ConversationV1,
    CopilotContextV2,
    CopilotIntentV1,
    CopilotInterpretationV1,
    CopilotTurnV1,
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

if TYPE_CHECKING:
    from .config import ProductRuntimeConfig


class CopilotServiceMixin:
    def copilot_context(
        self,
        session: ProductSession,
        *,
        view: dict[str, Any] | None = None,
        dispatch_records: tuple[dict[str, Any], ...] | None = None,
    ) -> CopilotContextV2:
        view = self.workspace_view_for_session(session) if view is None else view
        pointer = view["accepted_plan_pointer"]
        accepted = self.acceptance.plan_repository.load(session.accepted_plan_id).to_record(include_content_hash=True)
        if (
            pointer["accepted_plan_id"] != accepted["plan_id"]
            or pointer["accepted_plan_content_hash"] != accepted["content_hash"]
        ):
            raise CopilotServiceError("copilot_result_context_stale", 409)
        capabilities = view["draft_capabilities"]
        stop_ids = tuple(accepted["sequence"])
        days = tuple(row["day"] for row in accepted["ordered_days"])
        segment_ids = tuple(
            sorted(
                {
                    str(feature["properties"]["route_leg_id"])
                    for plan in view["geography"]["plans"]
                    if plan.get("plan_id") == accepted["plan_id"]
                    for feature in plan.get("validated_legs", {}).get("features", [])
                    if feature.get("properties", {}).get("route_leg_id")
                }
            )
        )
        candidate_ids = tuple(
            sorted(
                str(row["candidate_id"])
                for row in capabilities.get("candidate_choices") or ()
                if isinstance(row, dict) and row.get("candidate_id")
            )
        )
        proposal = self._decision_safe_proposal(session.proposal)
        projected = project_capabilities(
            capabilities,
            typed_capabilities=view["typed_edit_capabilities"],
            stop_positions=tuple(
                {"stop_id": stop, "day": day["day"], "sequence_index": index}
                for day in accepted["ordered_days"]
                for index, stop in enumerate(day["stop_ids"])
            ),
            registered_repair_current=(self._bundles[session.run_id].parent_plan["plan_id"] == accepted["plan_id"]),
        )
        projected["candidate_replacements"] = tuple(
            row for row in projected["candidate_replacements"] if row["replaces_stop_id"] in stop_ids
        )
        context = CopilotContextV2(
            run_id=session.run_id,
            trip_id=session.trip_id,
            session_id=session.session_id,
            session_revision=session.revision,
            accepted_plan_id=session.accepted_plan_id,
            selected_day=session.selected_day if session.selected_day in days else None,
            selected_stop_id=session.selected_stop_id if session.selected_stop_id in stop_ids else None,
            selected_segment_id=session.selected_segment_id if session.selected_segment_id in segment_ids else None,
            selected_candidate_id=session.selected_candidate_id,
            selected_alternative_id=session.selected_alternative_id,
            draft_operations=tuple(
                {
                    "type": operation.type,
                    "target": operation.target,
                    "parameters": deepcopy(operation.parameters),
                }
                for operation in session.draft
            ),
            evaluated_proposal=proposal,
            allowed_stop_ids=stop_ids,
            allowed_candidate_ids=candidate_ids,
            allowed_days=days,
            allowed_segment_ids=segment_ids,
            allowed_alternative_ids=tuple(sorted(self.valid_alternatives(session.run_id))),
            known_places=self._copilot_known_places(session.run_id, capabilities, accepted),
            accepted_plan_content_hash=accepted["content_hash"],
            capabilities=projected,
            conversation_memory=empty_memory(accepted["plan_id"], accepted["content_hash"]),
        )
        if dispatch_records is None:
            conversation = self._conversation_for(session)
            dispatch_records = self.conversations.dispatch_history(conversation.conversation_id, session.session_id)
        return replace(context, conversation_memory=derive_memory(context, dispatch_records))

    def _copilot_known_places(
        self, run_id: str, capabilities: dict[str, Any], accepted_plan: dict[str, Any]
    ) -> tuple[dict[str, Any], ...]:
        """Build a bounded name-aware place universe without a feasibility claim."""

        self.load(run_id)
        records: dict[str, tuple[int, dict[str, Any]]] = {}
        names: dict[str, str] = {}

        def add(record: dict[str, Any], priority: int) -> None:
            normalized_name = " ".join(str(record["name"]).casefold().split())
            prior_id = names.get(normalized_name)
            if prior_id is not None and records[prior_id][0] > priority:
                return
            if prior_id is not None:
                records.pop(prior_id, None)
            prior = records.get(str(record["place_id"]))
            if prior is not None and prior[0] > priority:
                return
            records[str(record["place_id"])] = (priority, record)
            names[normalized_name] = str(record["place_id"])

        manifest = (
            self.registry.repository_root
            / "configs"
            / "product_poi_catalogs"
            / "california_statewide"
            / "manifest.json"
        )
        try:
            statewide = ProductPOICatalogV1.load(manifest)
        except POICatalogError as exc:
            raise CopilotServiceError("statewide_poi_catalog_invalid", 503) from exc
        for place in statewide.places:
            add(
                {
                    "place_id": place.place_id,
                    "name": place.name,
                    "aliases": place.aliases,
                    "categories": place.place_categories,
                    "region_id": place.region_id,
                    "route_status": "discovery_only_route_validation_required",
                },
                0,
            )

        accepted_ids: set[str] = set()
        for stop in accepted_plan.get("selected_stops") or ():
            record = _copilot_plan_place(stop, route_status="accepted_stop")
            if record is not None:
                accepted_ids.add(str(record["place_id"]))
                add(record, 3)
        for evidence_bundle in self._evidence_bundles.get(run_id, {}).values():
            for stop in evidence_bundle.child_plan.get("selected_stops") or ():
                record = _copilot_plan_place(stop, route_status="registered_route_candidate")
                if record is not None and record["place_id"] not in accepted_ids:
                    add(record, 2)
        for choice in capabilities.get("candidate_choices") or ():
            if not isinstance(choice, dict):
                continue
            candidate_id = choice.get("candidate_id")
            label = choice.get("label")
            if isinstance(candidate_id, str) and candidate_id and isinstance(label, str) and label:
                add(
                    {
                        "place_id": candidate_id,
                        "name": label,
                        "aliases": _copilot_name_aliases(label),
                        "categories": ("registered_candidate",),
                        "region_id": None,
                        "route_status": "registered_route_candidate",
                    },
                    2,
                )
        return tuple(record for _, record in sorted(records.values(), key=lambda item: str(item[1]["place_id"])))

    def read_conversation(self, session: ProductSession) -> ConversationV1:
        return self._conversation_for(session)

    async def interpret_copilot_message(
        self,
        *,
        session_id: str,
        mutation_token: str | None,
        expected_revision: int,
        client_message_id: str,
        message: str,
    ) -> dict[str, Any]:
        lock = self._copilot_locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            session = self.workspace.authenticate(session_id, mutation_token)
            conversation = self._conversation_for(session)
            existing = self._existing_turn(conversation.turns, client_message_id, message)
            if existing is not None:
                return self._copilot_response(existing, conversation.revision, session)
            previous = self.conversations.dispatch_record(
                conversation.conversation_id,
                session_id,
                client_message_id,
                message,
            )
            if previous is not None:
                return self._recover_copilot_dispatch(previous, conversation, session)
            self.workspace.expect_revision(session, expected_revision)
            view = self.workspace_view_for_session(session)
            records = self.conversations.dispatch_history(conversation.conversation_id, session_id)
            context = self.copilot_context(session, view=view, dispatch_records=records)
            history = tuple(self.conversations._validate_turn(row["turn"]) for row in bound_records(context, records))
            draft_capabilities = {
                **view["draft_capabilities"],
                "operations": {
                    **view["draft_capabilities"]["operations"],
                    **view["typed_edit_capabilities"]["operations"],
                },
            }
            registered_repair_current = self._bundles[session.run_id].parent_plan["plan_id"] == context.accepted_plan_id
            created_at = _utc_now()
            provider = self.copilot.provider_name if self.copilot is not None else "openai"
            model = getattr(self.copilot, "model", None)
            context_sha256 = hashlib.sha256(
                json.dumps(
                    {"context": context.as_dict(), "history": [turn.as_dict() for turn in history]},
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                ).encode("utf-8")
            ).hexdigest()
            reservation, created = self.conversations.reserve_dispatch(
                conversation.conversation_id,
                session_id,
                client_message_id=client_message_id,
                message=message,
                context_sha256=context_sha256,
                context_revision=expected_revision,
                provider=provider,
                model=model,
                prompt_sha256=prompt_sha256(),
                prompt_version=PROMPT_VERSION,
                context_binding=context_binding(context),
            )
            if not created:
                return self._recover_copilot_dispatch(reservation, conversation, session)
            if self.copilot is None:
                code = self.copilot_unavailable_code or "copilot_provider_unavailable"
                return self._persist_failed_turn_and_raise(
                    session_id=session_id,
                    mutation_token=mutation_token,
                    expected_revision=expected_revision,
                    conversation_id=conversation.conversation_id,
                    client_message_id=client_message_id,
                    message=message,
                    created_at=created_at,
                    provider="openai",
                    model=None,
                    code=code,
                )

            try:
                interpretation = None
                if looks_like_plan_question(message):
                    # Questions are answered from the same view the page renders and
                    # never reach the draft pipeline; an edit phrased as a question
                    # falls through (None) to typed interpretation below.
                    proposal = session.proposal or {}
                    facts = build_trip_facts(
                        view,
                        context,
                        repository_root=self.registry.repository_root,
                        proposal={
                            "status": proposal.get("state"),
                            "comparison_eligibility": proposal.get("eligibility"),
                        }
                        if proposal
                        else None,
                    )
                    interpretation = await answer_plan_question(
                        self.copilot,
                        context=context,
                        history=history,
                        message=message,
                        facts=facts,
                    )
                if interpretation is None:
                    interpretation = await self.copilot.interpret(
                        context=context,
                        history=history,
                        message=message,
                    )
                interpretation = validate_copilot_interpretation(
                    context=context,
                    interpretation=interpretation,
                )
                interpretation = self._capability_checked_copilot(
                    interpretation,
                    draft_capabilities,
                    registered_repair_current=registered_repair_current,
                )
            except asyncio.CancelledError:
                try:
                    self.conversations.finish_dispatch(
                        conversation.conversation_id,
                        session_id,
                        client_message_id,
                        message,
                        turn=None,
                        outcome="unknown",
                    )
                    reservation["outcome"] = "unknown"
                    self._recover_copilot_dispatch(reservation, conversation, session)
                except (ConversationError, CopilotServiceError):
                    # The pre-dispatch pending record already prevents another attempt.
                    pass
                raise
            except Exception as exc:  # provider/contract details are normalized below
                code = self._copilot_error_code(exc)
                return self._persist_failed_turn_and_raise(
                    session_id=session_id,
                    mutation_token=mutation_token,
                    expected_revision=expected_revision,
                    conversation_id=conversation.conversation_id,
                    client_message_id=client_message_id,
                    message=message,
                    created_at=created_at,
                    provider=self.copilot.provider_name,
                    model=getattr(self.copilot, "model", None),
                    code=code,
                )

            state = "refused" if interpretation.state == "refused" else "completed"
            if interpretation.state == "failed":
                state = "failed"
            turn = self._turn(
                client_message_id=client_message_id,
                context_revision=expected_revision,
                provider=self.copilot.provider_name,
                model=getattr(self.copilot, "model", None),
                state=state,
                user_message=message,
                assistant_message=interpretation.assistant_message,
                interpretation=interpretation,
                error_code=None,
                created_at=created_at,
            )
            self.conversations.finish_dispatch(
                conversation.conversation_id,
                session_id,
                client_message_id,
                message,
                turn=turn,
                outcome="failed" if state == "failed" else "completed",
            )
            saved = self.conversations.append_turn(
                conversation.conversation_id,
                session_id,
                turn,
            )
            persisted = self._existing_turn(saved.turns, client_message_id, message)
            assert persisted is not None
            current = self.workspace.authenticate(session_id, mutation_token)
            self.workspace.expect_revision(current, expected_revision)
            return self._copilot_response(persisted, saved.revision, current)

    @staticmethod
    def _capability_checked_copilot(
        interpretation: CopilotInterpretationV1,
        capabilities: dict[str, Any],
        *,
        registered_repair_current: bool = True,
    ) -> CopilotInterpretationV1:
        """Do not publish any draftable subset of a non-executable proposal.

        A known candidate is a valid identifier, not proof that insertion has
        the exact road evidence required by the authoritative draft compiler.
        """
        blocked: list[str] = []
        for intent in interpretation.intents:
            if intent.type == "review_registered_repair" and not registered_repair_current:
                blocked.append(
                    "review repair: the registered repair belongs to the original plan, not the accepted child"
                )
                continue
            if intent.type not in CANONICAL_OPERATIONS:
                continue
            capability = capabilities.get("operations", {}).get(intent.type, {})
            ready = capability.get("enabled") is True and capability.get("preview_executable") is True
            if intent.type == "add_candidate" and "candidate_day_readiness" in capability:
                matches = [
                    row
                    for row in capability["candidate_day_readiness"]
                    if row.get("candidate_id") == intent.candidate_id and row.get("day") == intent.destination_day
                ]
                ready = ready and len(matches) == 1 and matches[0].get("preview_executable") is True
            if ready:
                continue
            if capability.get("blocking_code") == "accepted_plan_requires_new_repair_baseline":
                reason = "the accepted child needs a new repair baseline before another edit can run"
            elif intent.type == "add_candidate":
                reason = "the exact candidate/day road-route evidence is missing or invalid"
            else:
                reason = "this edit is not enabled in the current optimizer workflow"
            blocked.append(f"{intent.type.replace('_', ' ')}: {reason}")
        if not blocked:
            return interpretation
        return CopilotInterpretationV1(
            state="unsupported",
            assistant_message=(
                "I cannot offer an executable draft for this request (" + "; ".join(blocked) + "). "
                "No part was staged and no itinerary was changed."
            ),
            intents=(CopilotIntentV1(type="unsupported_request"),),
        )

    def _recover_copilot_dispatch(
        self,
        record: dict[str, Any],
        conversation: ConversationV1,
        session: ProductSession,
    ) -> dict[str, Any]:
        if record["turn"] is None:
            if record["outcome"] == "pending":
                # Another process may still own this request. Do not overwrite
                # its future result with a fabricated terminal failure.
                raise CopilotServiceError("copilot_outcome_unknown", 409)
            # Recoverable uncertainty is a real transcript state, never fresh
            # permission to dispatch. Preserve the original prompt identity.
            turn = CopilotTurnV1(
                turn_id=f"copilot_turn_{uuid4().hex}",
                client_message_id=record["client_message_id"],
                context_revision=record["context_revision"],
                provider=record["provider"],
                model=record["model"],
                prompt_version=record["prompt_version"],
                prompt_sha256=record["prompt_sha256"],
                state="failed",
                user_message=record["user_message"],
                assistant_message=self._safe_failure_message("copilot_outcome_unknown"),
                interpretation=None,
                error_code="copilot_outcome_unknown",
                created_at=record["created_at"],
                completed_at=_utc_now(),
            )
            self.conversations.finish_dispatch(
                conversation.conversation_id,
                session.session_id,
                record["client_message_id"],
                record["user_message"],
                turn=turn,
                outcome="unknown",
            )
        else:
            turn = self.conversations._validate_turn(record["turn"])
        saved = self.conversations.append_turn(conversation.conversation_id, session.session_id, turn)
        return self._copilot_response(turn, saved.revision, session)

    def delete_conversation(
        self,
        session: ProductSession,
        expected_revision: int,
    ) -> bool:
        with self.workspace._lock:
            self.workspace.expect_revision(session, expected_revision)
            conversation = self._conversation_for(session)
            self.workspace.clear_conversation_id(session, expected_revision, conversation.conversation_id)
            try:
                return self.conversations.delete(conversation.conversation_id, session.session_id)
            except ConversationError:
                # Exclude readers until rollback has restored the original owner.
                self.workspace.bind_conversation_id(session, conversation.conversation_id)
                raise

    def delete_all_conversations(self, session: ProductSession, expected_revision: int) -> int:
        self.workspace.expect_revision(session, expected_revision)
        # A trial visitor may clear only their own conversations, never other visitors'.
        return self.conversations.delete_all(session.trip_id if self.isolate_session_trips else None)

    def _configured_copilot(
        self,
        runtime_config: ProductRuntimeConfig | None,
    ) -> CopilotAdapter | None:
        if runtime_config is None or runtime_config.copilot_adapter == "deterministic":
            return DeterministicCopilotAdapter()
        if not runtime_config.openai_api_key:
            self.copilot_unavailable_code = "openai_not_configured"
            return None
        try:
            from .openai_copilot import OpenAICopilotAdapter

            return OpenAICopilotAdapter(
                model=runtime_config.openai_model,
                api_key=runtime_config.openai_api_key,
                timeout_seconds=runtime_config.openai_timeout_seconds,
                history_messages=runtime_config.openai_history_messages,
                history_characters=runtime_config.openai_history_characters,
                spend_budget=_weekly_spend_budget(runtime_config),
            )
        except Exception:  # noqa: BLE001 - construction details remain server-only
            self.copilot_unavailable_code = "openai_transport_unavailable"
            return None

    def _conversation_for(self, session: ProductSession) -> ConversationV1:
        # Authentication refreshes the same in-memory session from disk. Keep
        # creation and binding together so it cannot restore an unbound owner
        # between these writes and allocate a competing conversation.
        with self.workspace._lock:
            conversation = self.conversations.get_or_create(session)
            self.workspace.bind_conversation_id(session, conversation.conversation_id)
            return conversation

    @staticmethod
    def _existing_turn(
        turns: tuple[CopilotTurnV1, ...],
        client_message_id: str,
        message: str,
    ) -> CopilotTurnV1 | None:
        for turn in turns:
            if turn.client_message_id != client_message_id:
                continue
            if turn.user_message != message:
                raise ConversationError("message_id_conflict")
            return turn
        return None

    def _persist_failed_turn_and_raise(
        self,
        *,
        session_id: str,
        mutation_token: str | None,
        expected_revision: int,
        conversation_id: str,
        client_message_id: str,
        message: str,
        created_at: str,
        provider: str,
        model: str | None,
        code: str,
    ) -> Any:
        turn = self._turn(
            client_message_id=client_message_id,
            context_revision=expected_revision,
            provider=provider,
            model=model,
            state="failed",
            user_message=message,
            assistant_message=self._safe_failure_message(code),
            interpretation=None,
            error_code=code,
            created_at=created_at,
        )
        self.conversations.finish_dispatch(
            conversation_id,
            session_id,
            client_message_id,
            message,
            turn=turn,
            outcome="unknown"
            if code
            in {
                "openai_timeout",
                "openai_provider_unavailable",
                "copilot_provider_unavailable",
            }
            else "failed",
        )
        self.conversations.append_turn(conversation_id, session_id, turn)
        current = self.workspace.authenticate(session_id, mutation_token)
        self.workspace.expect_revision(current, expected_revision)
        raise CopilotServiceError(code, self._copilot_error_status(code))

    @staticmethod
    def _turn(
        *,
        client_message_id: str,
        context_revision: int,
        provider: str,
        model: str | None,
        state: str,
        user_message: str,
        assistant_message: str,
        interpretation: CopilotInterpretationV1 | None,
        error_code: str | None,
        created_at: str,
    ) -> CopilotTurnV1:
        return CopilotTurnV1(
            turn_id=f"copilot_turn_{uuid4().hex}",
            client_message_id=client_message_id,
            context_revision=context_revision,
            provider=provider,
            model=model,
            prompt_version=PROMPT_VERSION,
            prompt_sha256=prompt_sha256(),
            state=state,
            user_message=user_message,
            assistant_message=assistant_message,
            interpretation=interpretation,
            error_code=error_code,
            created_at=created_at,
            completed_at=_utc_now(),
        )

    def _copilot_response(
        self,
        turn: CopilotTurnV1,
        conversation_revision: int,
        session: ProductSession,
    ) -> dict[str, Any]:
        if turn.error_code == "copilot_outcome_unknown":
            raise CopilotServiceError("copilot_outcome_unknown", 409)
        if turn.context_revision != session.revision:
            raise CopilotServiceError("copilot_result_context_stale", 409)
        response: dict[str, Any] = {
            "turn": turn.as_dict(),
            "conversation_revision": conversation_revision,
            "session": session.public_dict(),
        }
        interpretation = turn.interpretation
        if interpretation and any(intent.type == "review_registered_repair" for intent in interpretation.intents):
            response["advisory"] = self._registered_repair_advisory(session.run_id, session.accepted_plan_id)
        return response

    def _registered_repair_advisory(self, run_id: str, accepted_plan_id: str) -> dict[str, Any] | None:
        bundle, view = self.load(run_id)
        if bundle.parent_plan.get("plan_id") != accepted_plan_id or not (
            bundle.child_plan and bundle.certificate and bundle.diff
        ):
            return None
        return {
            "schema_version": "copilot-registered-repair-advisory-v1",
            "state": "available",
            "parent_plan_id": bundle.parent_plan.get("plan_id"),
            "child_plan_id": bundle.child_plan.get("plan_id"),
            "certificate_id": bundle.certificate.get("certificate_id"),
            "diff_id": bundle.diff.get("diff_id"),
            "repair": deepcopy(view.get("repair")),
            "automatic_activation": False,
        }

    @staticmethod
    def _decision_safe_proposal(proposal: dict[str, Any] | None) -> dict[str, Any] | None:
        if not proposal:
            return None
        allowed = {
            "schema_version",
            "state",
            "reason",
            "eligibility",
            "provenance",
            "message",
            "parent_plan_id",
            "child_plan_id",
            "certificate_id",
            "diff_id",
            "evaluation_status",
            "session_revision",
            "child_plan_content_hash",
        }
        return {key: deepcopy(value) for key, value in proposal.items() if key in allowed}

    @staticmethod
    def _copilot_error_code(error: Exception) -> str:
        if isinstance(error, CopilotContractError):
            return error.code
        code = getattr(error, "code", None)
        if isinstance(code, str) and code in {
            "openai_not_configured",
            "openai_transport_unavailable",
            "openai_authentication_failed",
            "openai_timeout",
            "openai_rate_limited",
            "openai_quota_exhausted",
            "copilot_weekly_budget_reached",
            "openai_provider_unavailable",
            "openai_invalid_structured_output",
            "copilot_interpretation_invalid",
        }:
            return code
        return "copilot_provider_unavailable"

    @staticmethod
    def _copilot_error_status(code: str) -> int:
        return {
            "openai_timeout": 504,
            "openai_rate_limited": 429,
            "openai_quota_exhausted": 429,
            "copilot_weekly_budget_reached": 429,
            "openai_invalid_structured_output": 502,
            "copilot_interpretation_invalid": 422,
        }.get(code, 503)

    @staticmethod
    def _safe_failure_message(code: str) -> str:
        return {
            "copilot_outcome_unknown": "This message may already have reached the provider. No automatic retry is permitted; check the saved conversation before explicitly requesting a new attempt.",
            "openai_not_configured": "OpenAI Copilot is not configured on this device.",
            "openai_transport_unavailable": "OpenAI Copilot is unavailable in this runtime.",
            "openai_authentication_failed": "OpenAI authentication failed. Check the local provider configuration.",
            "openai_timeout": "OpenAI Copilot did not respond before the local timeout.",
            "openai_rate_limited": "OpenAI Copilot is temporarily rate limited. Try again later.",
            "openai_quota_exhausted": "OpenAI API quota or credits are unavailable for this project.",
            "copilot_weekly_budget_reached": "This week's Copilot budget is used up. Try again later; nothing was changed.",
            "openai_invalid_structured_output": "OpenAI returned a response that could not be safely interpreted.",
            "copilot_interpretation_invalid": "The Copilot result referenced unsupported itinerary data.",
        }.get(code, "Copilot is temporarily unavailable. No itinerary state was changed.")
