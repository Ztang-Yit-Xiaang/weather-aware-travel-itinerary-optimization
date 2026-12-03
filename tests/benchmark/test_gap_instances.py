"""Generated gap-experiment instances: deterministic, feasible parents, consistent scenarios."""

import pytest

from itinerary_system.benchmark.gap_instances import GapInstanceSpec, generate_gap_instance
from itinerary_system.repair.day_route_solver import evaluate_route_sequence

SEEDS = range(12)


def _day_sequence(parent, day):
    return tuple(sid for sid in parent.sequence if parent.day_assignments[sid] == day)


def test_same_seed_gives_identical_records():
    a, b = generate_gap_instance(3), generate_gap_instance(3)
    assert a.parent.to_record() == b.parent.to_record()
    assert a.route_matrix.cells == b.route_matrix.cells
    assert [s.to_record() for s in a.scenarios] == [s.to_record() for s in b.scenarios]
    assert generate_gap_instance(4).parent.to_record() != a.parent.to_record()


@pytest.mark.parametrize("seed", SEEDS)
def test_parent_days_are_route_feasible(seed):
    instance = generate_gap_instance(seed)
    parent = instance.parent
    for day in sorted(int(d) for d in parent.lodging_assignments):
        evaluation = evaluate_route_sequence(
            instance.route_matrix,
            day=day,
            stop_sequence=_day_sequence(parent, day),
            stop_records=parent.selected_stops,
            config=instance.day_route_config,
        )
        assert evaluation.violations == (), (seed, day, evaluation.violations)


@pytest.mark.parametrize("seed", SEEDS)
def test_matrix_covers_every_stop_candidate_and_anchor(seed):
    instance = generate_gap_instance(seed)
    config = instance.day_route_config
    ids = (
        {s["stop_id"] for s in instance.parent.selected_stops}
        | {c["stop_id"] for c in instance.candidates}
        | set(config.start_anchor_by_day.values())
        | set(config.end_anchor_by_day.values())
    )
    for origin in ids:
        for destination in ids - {origin}:
            assert instance.route_matrix.cell(origin, destination).require_duration_s() >= 60


@pytest.mark.parametrize("seed", SEEDS)
def test_six_families_and_every_scenario_offers_the_candidate_pool(seed):
    instance = generate_gap_instance(seed)
    families = [s.family.value for s in instance.scenarios]
    assert len(families) == len(set(families)) == 6
    pool = {c["stop_id"] for c in instance.candidates}
    for scenario in instance.scenarios:
        offered = {c["stop_id"] for c in scenario.request.candidate_pois}
        assert pool <= offered
        assert scenario.request.confirmed_constraints["parent_plan_id"] == instance.parent.plan_id
    must_visit = next(s for s in instance.scenarios if s.family.value == "new_must_visit")
    # The must-visit target is a located pool candidate, so it has route cells.
    assert set(must_visit.target_stop_ids) <= pool


@pytest.mark.parametrize("seed", SEEDS)
def test_removal_targets_are_never_locked_or_booked(seed):
    instance = generate_gap_instance(seed)
    protected = {c["target_id"] for c in instance.parent.owned_constraints if c["strength"] in {"locked", "booked"}}
    for scenario in instance.scenarios:
        if scenario.family.value in {"weather_deterioration", "attraction_closure"}:
            assert not set(scenario.target_stop_ids) & protected


def test_spec_is_recorded_with_the_instance():
    spec = GapInstanceSpec(day_count=(2, 2), stops_per_day=(2, 2))
    instance = generate_gap_instance(7, spec)
    assert instance.summary()["spec"]["day_count"] == (2, 2)
    assert instance.summary()["day_count"] == 2


@pytest.mark.parametrize("seed", SEEDS)
def test_candidates_carry_no_lodging_tag(seed):
    assert all("lodging_id" not in c for c in generate_gap_instance(seed).candidates)
