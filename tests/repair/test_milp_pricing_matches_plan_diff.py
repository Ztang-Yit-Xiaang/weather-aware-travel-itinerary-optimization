"""The MILP's edit-cost stage must price every plan as PlanDiff prices it.

The equivalence test compares the MILP with an oracle that scores through the same model
objective, so a pricing error shared by both would pass. Here every feasible plan in the tiny
universes is extracted and priced by PlanDiff, which the MILP does not use.
"""

from dataclasses import replace
from itertools import islice

import pytest
from _exact_preservation_fixtures import oracle_feasible_solutions, oracle_model, seeded_fixture

from itinerary_system.plans import OwnedConstraint, OwnershipPolicy, compute_plan_diff

PLANS_PER_SEED = 40


def _stage_cost(model, solution, name="ownership_weighted_change"):
    values = model.variable_values(solution)
    component = next(c for c in model.objective_components if c.name == name)
    return component.evaluate(values)


def _mismatches(parent, request, matrix, config):
    model = oracle_model(parent, request, matrix, config.strict_route_matrix)
    found = []
    for index, (solution, _) in enumerate(
        islice(oracle_feasible_solutions(model, request, matrix, config), PLANS_PER_SEED)
    ):
        child = model.extract_plan(solution, child_plan_id=f"{parent.plan_id}_child_{index}")
        priced = compute_plan_diff(parent, child, OwnershipPolicy()).weighted_edit_cost
        modeled = _stage_cost(model, solution)
        if priced != pytest.approx(modeled, abs=1e-6):
            found.append((dict(solution.lodging_assignments), solution.day_assignments, priced, modeled))
    return found


@pytest.mark.parametrize("seed", range(0, 200, 5))
def test_milp_edit_cost_matches_plan_diff_on_every_feasible_plan(seed):
    assert _mismatches(*seeded_fixture(seed)) == [], seed


def _strong_owner(target_id):
    return OwnedConstraint(
        constraint_id=f"keep_{target_id}",
        origin="user",
        strength="strong",
        scope="lodging",
        target_id=target_id,
        relation="protect",
        value=True,
        confirmed=True,
        relaxation_policy="auto_with_penalty",
    ).to_record()


def _owned(seed, target_id):
    parent, request, matrix, config = seeded_fixture(seed)
    owners = (*parent.owned_constraints, _strong_owner(target_id))
    return replace(parent, owned_constraints=owners), request, matrix, config


# Seed 1 has three days and two hotels, so day 1's hotel (hotel_0) can change to hotel_1.
@pytest.mark.parametrize("target_id", ["lodging:1", "1", "hotel_0", "hotel_1"])
def test_milp_prices_day_lodging_owners_like_plan_diff(target_id):
    assert _mismatches(*_owned(1, target_id)) == []


def _lodging_change_cost(parent, to_hotel):
    child = replace(parent, plan_id="child", lodging_assignments={**parent.lodging_assignments, "1": to_hotel})
    diff = compute_plan_diff(parent, child, OwnershipPolicy())
    return sum(change.cost for change in diff.lodging_changes)


def test_rule_c_prices_what_the_parent_gives_up_not_the_new_hotel():
    """Decision 2026-12-04 (rule C): the day target and the old hotel count; the new hotel does not."""
    unowned = _lodging_change_cost(seeded_fixture(1)[0], "hotel_1")
    assert _lodging_change_cost(_owned(1, "hotel_1")[0], "hotel_1") == unowned
    assert _lodging_change_cost(_owned(1, "hotel_0")[0], "hotel_1") > unowned
    assert _lodging_change_cost(_owned(1, "lodging:1")[0], "hotel_1") > unowned


def test_rule_a_a_moved_stop_sleeps_where_its_new_day_sleeps():
    """Decision 2026-12-04 (rule a): solvers and extraction share one moved-stop lodging rule."""
    from _exact_preservation_fixtures import oracle_feasibility

    from itinerary_system.repair.master_model import RepairSolution, required_stop_lodging

    parent, request, matrix, config = seeded_fixture(1)  # s0 sits on day 1 with hotel_1; every day sleeps at hotel_0.
    model = oracle_model(parent, request, matrix, config.strict_route_matrix)
    s0 = next(stop for stop in parent.selected_stops if stop["stop_id"] == "s0")
    assert required_stop_lodging(model, "s0", s0, 1) == "hotel_1"
    assert required_stop_lodging(model, "s0", s0, 2) == ""
    candidate = next(stop for stop in request.candidate_pois if stop.get("lodging_id"))
    assert required_stop_lodging(model, candidate["stop_id"], candidate, 3) == candidate["lodging_id"]

    moved = RepairSolution(
        selected_stop_ids=("s1", "s0"),
        day_assignments={"s1": 1, "s0": 2},
        lodging_assignments=dict(parent.lodging_assignments),
        route_ids_by_day={},
        metadata={"day_sequences": {"1": ("s1",), "2": ("s0",), "3": ()}},
    )
    violations, _ = oracle_feasibility(model, request, matrix, config, moved)
    assert not [v for v in violations if v.startswith("lodging_mismatch")], violations
    child = model.extract_plan(moved, child_plan_id="moved_child")
    assert next(stop for stop in child.selected_stops if stop["stop_id"] == "s0")["lodging_id"] == "hotel_0"
