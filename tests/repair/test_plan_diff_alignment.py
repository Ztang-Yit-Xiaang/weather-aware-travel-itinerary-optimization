"""The master model's ownership-weighted change equals PlanDiff's weighted edit cost.

This is what makes the preservation MILP's certificate a PlanDiff certificate: for every
plan in the declared universe, the stage the MILP minimises and PlanDiff price it the same.
"""

from itertools import islice, permutations, product

import pytest
from _exact_preservation_fixtures import moves_fixture, oracle_model, radius_fixture, seeded_fixture

from itinerary_system.plans import compute_plan_diff
from itinerary_system.repair.exact_baselines import _lodging_choices, _route_ids_for_sequences, _selection_day_choices
from itinerary_system.repair.master_model import RepairSolution
from itinerary_system.repair.neighborhood import RepairRadius

PER_FIXTURE = 60


def universe_solutions(model, matrix):
    """Up to PER_FIXTURE plans from the oracle's enumeration order (feasible or not)."""
    days = tuple(sorted(model.neighborhood.editable_days))
    choices = _selection_day_choices(model, days)
    lodgings = _lodging_choices(model)
    closed = set(model.metadata.get("context_closed_route_ids", ()))

    def generate():
        for assignment in product(*choices.values()):
            day_of = {sid: day for sid, day in zip(choices, assignment, strict=True) if day is not None}
            if not day_of:
                continue
            all_days = sorted(set(day_of.values()))
            per_day = [
                tuple(permutations(sid for sid in choices if day_of[sid] == day) if sid in day_of else ())
                for day in all_days
                for sid in ()
            ] or [tuple(permutations([sid for sid in choices if day_of.get(sid) == day])) for day in all_days]
            for sequences in product(*per_day):
                day_sequences = {str(day): seq for day, seq in zip(all_days, sequences, strict=True)}
                for lodging_values in product(*lodgings.values()):
                    yield RepairSolution(
                        selected_stop_ids=tuple(sid for seq in sequences for sid in seq),
                        day_assignments=day_of,
                        lodging_assignments={str(d): v for d, v in zip(lodgings, lodging_values, strict=True)},
                        route_ids_by_day=_route_ids_for_sequences(
                            model, matrix, day_sequences, closed_route_ids=closed
                        ),
                        metadata={"day_sequences": day_sequences},
                    )

    return tuple(islice(generate(), PER_FIXTURE))


def _check(parent, request, matrix, radius=RepairRadius.FULL_REOPTIMIZATION):
    model = oracle_model(parent, request, matrix, False, radius)
    if radius != RepairRadius.FULL_REOPTIMIZATION and set(model.neighborhood.editable_days) != {
        int(day) for day in parent.lodging_assignments
    }:
        return 0  # frozen days are covered by the radius oracle; full-universe plans here
    component = next(c for c in model.objective_components if c.name == "ownership_weighted_change")
    checked = 0
    for index, solution in enumerate(universe_solutions(model, matrix)):
        child = model.extract_plan(solution, child_plan_id=f"{parent.plan_id}_child_{index}")
        expected = compute_plan_diff(parent, child).weighted_edit_cost
        assert component.evaluate(model.variable_values(solution)) == pytest.approx(expected, abs=1e-9), (
            parent.plan_id,
            solution.metadata["day_sequences"],
        )
        checked += 1
    return checked


@pytest.mark.parametrize("seed", range(80))
def test_model_change_cost_equals_plan_diff_on_seeded_universe(seed):
    parent, request, matrix, _ = seeded_fixture(seed)
    assert _check(parent, request, matrix) > 0


@pytest.mark.parametrize("seed", range(30))
def test_model_change_cost_equals_plan_diff_with_cross_day_moves(seed):
    parent, request, matrix, _ = moves_fixture(seed)
    assert _check(parent, request, matrix) > 0


@pytest.mark.parametrize("seed", range(20))
def test_model_change_cost_equals_plan_diff_for_single_day_disruptions(seed):
    parent, request, matrix, _ = radius_fixture(seed)
    assert _check(parent, request, matrix) > 0


def test_same_day_replacement_costs_only_the_deletion():
    parent, request, matrix, _ = seeded_fixture(0)
    model = oracle_model(parent, request, matrix)
    plans = universe_solutions(model, matrix)
    replaced = [
        s
        for s in plans
        if any(sid not in {x["stop_id"] for x in parent.selected_stops} for sid in s.selected_stop_ids)
        and len({x["stop_id"] for x in parent.selected_stops} - set(s.selected_stop_ids)) > 0
    ]
    for index, solution in enumerate(replaced):
        diff = compute_plan_diff(parent, model.extract_plan(solution, child_plan_id=f"replaced_{index}"))
        deleted_days = {change.day for change in diff.deleted_stops}
        for change in diff.added_stops:
            if change.day in deleted_days and sum(c.day == change.day for c in diff.deleted_stops) >= sum(
                a.day == change.day for a in diff.added_stops
            ):
                assert change.cost == 0.0


def _with_attribute_owners(parent):
    """Relation-specific owners: must_keep (existence), stop_order (order), day (day)."""
    from dataclasses import replace

    from itinerary_system.plans import OwnedConstraint

    stops = parent.sequence
    order = {
        sid: sum(1 for x in stops[: stops.index(sid) + 1] if parent.day_assignments[x] == parent.day_assignments[sid])
        for sid in stops
    }
    rows = []
    specs = (("must_keep", "booked", True), ("stop_order", "soft", None), ("day", "hard", None))
    for sid, (relation, strength, value) in zip(stops, specs, strict=False):
        if relation == "stop_order":
            value = order[sid]
        elif relation == "day":
            value = parent.day_assignments[sid]
        rows.append(
            OwnedConstraint(
                constraint_id=f"{relation}_{sid}",
                origin="user",
                strength=strength,
                scope="stop",
                target_id=sid,
                relation=relation,
                value=value,
                confirmed=True,
                relaxation_policy="auto_with_penalty",
            ).to_record()
        )
    return replace(parent, owned_constraints=tuple(rows))


@pytest.mark.parametrize("seed", range(60))
def test_model_change_cost_equals_plan_diff_with_attribute_owners(seed):
    parent, request, matrix, _ = seeded_fixture(seed)
    parent = _with_attribute_owners(parent)
    request = type(request)(**{**request.__dict__, "baseline_route": parent.selected_stops})
    assert _check(parent, request, matrix) > 0
