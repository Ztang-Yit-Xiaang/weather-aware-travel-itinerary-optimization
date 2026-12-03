"""Seeded synthetic multi-day trip instances for the progressive-repair gap experiment.

Each instance is a feasible parent road trip, a pool of candidate stops, a complete
synthetic travel-time matrix and one repair scenario per BENCH-001 disruption family.
The disruptions come from the unchanged ``DisruptionGenerator``; this module only
builds the trips it perturbs.

Geometry: day ``d`` visits a cluster centred ``day_spacing_km`` further along a line;
stops lie within ``cluster_radius_km`` of the centre; the night-``d`` hotel sits near the
centre. Travel minutes are straight-line kilometres times ``detour_factor`` over
``speed_kmh``. The cells are synthetic, not road-validated, so instances are for the
non-publication gap experiment only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from random import Random
from typing import Any

from ..plans import OwnedConstraint
from ..repair.day_route_solver import DayRouteSolverConfig, evaluate_route_sequence
from ..research_artifacts import PlanArtifactV2
from ..routing import RouteMatrix, RouteMatrixCell
from .disruptions import DisruptionGenerator, DisruptionScenario

GAP_INSTANCE_SCHEMA_VERSION = "gap-instance-v1"
SYNTHETIC_PROVIDER = "synthetic_euclidean"


@dataclass(frozen=True)
class GapInstanceSpec:
    """Distribution of generated trips; every field is recorded with the instance."""

    day_count: tuple[int, int] = (3, 4)
    stops_per_day: tuple[int, int] = (2, 4)
    candidates_per_day: tuple[int, int] = (1, 2)
    day_spacing_km: float = 80.0
    cluster_radius_km: float = 25.0
    speed_kmh: float = 60.0
    detour_factor: float = 1.3
    visit_minutes: tuple[int, int] = (30, 120)
    max_day_minutes: float = 540.0
    day_start_time: str = "08:00"
    opening_window_rate: float = 0.4
    lodging_tag_rate: float = 0.3
    locked_stop_rate: float = 0.1
    booked_stop_rate: float = 0.15
    soft_stop_rate: float = 0.3
    booked_lodging_rate: float = 0.5

    def to_record(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}


@dataclass(frozen=True)
class GapInstance:
    instance_id: str
    seed: int
    spec: GapInstanceSpec
    parent: PlanArtifactV2
    candidates: tuple[dict[str, Any], ...]
    route_matrix: RouteMatrix
    day_route_config: DayRouteSolverConfig
    scenarios: tuple[DisruptionScenario, ...]
    schema_version: str = GAP_INSTANCE_SCHEMA_VERSION

    def summary(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "seed": self.seed,
            "day_count": len(self.parent.lodging_assignments),
            "parent_stop_count": len(self.parent.selected_stops),
            "candidate_count": len(self.candidates),
            "owned_constraint_count": len(self.parent.owned_constraints),
            "scenario_families": [scenario.family.value for scenario in self.scenarios],
            "spec": self.spec.to_record(),
            "schema_version": self.schema_version,
        }


def generate_gap_instance(seed: int, spec: GapInstanceSpec | None = None) -> GapInstance:
    """Return one deterministic instance; the same seed and spec give the same records."""

    spec = spec or GapInstanceSpec()
    rng = Random(seed)
    instance_id = f"gap_{seed:05d}"
    days = tuple(range(1, rng.randint(*spec.day_count) + 1))
    centres = {day: (day * spec.day_spacing_km, rng.uniform(-10.0, 10.0)) for day in days}
    points: dict[str, tuple[float, float]] = {}
    hotels = {day: f"{instance_id}_hotel_{day}" for day in days}
    for day in days:
        cx, cy = centres[day]
        points[hotels[day]] = (cx + rng.uniform(-3, 3), cy + rng.uniform(-3, 3))
    # Day d starts where night d-1 was spent; day 1 starts before the first cluster.
    first_x, first_y = centres[days[0]]
    starts = {day: f"start_d{day}" for day in days}
    ends = {day: f"end_d{day}" for day in days}
    for day in days:
        points[starts[day]] = points[hotels[day - 1]] if day > 1 else (first_x - spec.day_spacing_km / 2, first_y)
        points[ends[day]] = points[hotels[day]]

    def make_stop(stop_id: str, day: int, *, candidate: bool = False) -> dict[str, Any]:
        cx, cy = centres[day]
        angle, radius = rng.uniform(0, 2 * math.pi), spec.cluster_radius_km * math.sqrt(rng.random())
        x, y = cx + radius * math.cos(angle), cy + radius * math.sin(angle)
        points[stop_id] = (x, y)
        latitude, longitude = _lat_lon(x, y)
        stop = {
            "stop_id": stop_id,
            "name": stop_id.replace("_", " ").title(),
            "day": day,
            "latitude": latitude,
            "longitude": longitude,
            "visit_duration_minutes": rng.randrange(spec.visit_minutes[0], spec.visit_minutes[1] + 1, 15),
            "utility": rng.randint(1, 10),
            "estimated_cost": 0,
            "weather_risk": round(rng.random(), 3),
        }
        if rng.random() < spec.opening_window_rate:
            open_at = rng.choice((8, 9, 10)) * 60
            stop["opening_start"] = _clock(open_at)
            stop["opening_end"] = _clock(open_at + rng.choice((240, 360, 480)))
        # A lodging tag ties a planned stop to its night's hotel. Candidates carry none:
        # a disruption may place them on another day (new_must_visit sets target_days).
        if rng.random() < spec.lodging_tag_rate and not candidate:
            stop["lodging_id"] = hotels[day]
        return stop

    proposed = {
        day: [make_stop(f"{instance_id}_d{day}_s{i}", day) for i in range(rng.randint(*spec.stops_per_day))]
        for day in days
    }
    candidates = tuple(
        make_stop(f"{instance_id}_d{day}_c{i}", day, candidate=True)
        for day in days
        for i in range(rng.randint(*spec.candidates_per_day))
    )
    matrix = _matrix(instance_id, points, spec)
    config = DayRouteSolverConfig(
        max_day_minutes=spec.max_day_minutes,
        day_start_time=spec.day_start_time,
        default_visit_minutes=60,
        strict_route_matrix=False,
        start_anchor_by_day=dict(starts),
        end_anchor_by_day=dict(ends),
    )
    # Keep each parent day feasible: nearest-neighbour order, drop stops until it fits.
    sequences: dict[int, tuple[str, ...]] = {}
    kept: list[dict[str, Any]] = []
    for day in days:
        stops = list(proposed[day])
        while True:
            order = _nearest_neighbour(starts[day], [s["stop_id"] for s in stops], points)
            evaluation = evaluate_route_sequence(
                matrix, day=day, stop_sequence=order, stop_records=stops, config=config
            )
            if not evaluation.violations or not stops:
                break
            stops.pop()
        sequences[day] = order if stops else ()
        by_id = {s["stop_id"]: s for s in stops}
        kept.extend({**by_id[sid], "stop_order": position + 1} for position, sid in enumerate(sequences[day]))
    if not kept:
        raise ValueError(f"seed {seed} produced an empty parent plan")

    def make_parent(owned: tuple[dict[str, Any], ...]) -> PlanArtifactV2:
        return PlanArtifactV2(
            plan_id=f"{instance_id}_parent",
            source_run_id=f"{instance_id}_generator",
            planning_request_id=f"{instance_id}_request",
            catalog_snapshot_id=f"{instance_id}_catalog",
            context_snapshot_id=f"{instance_id}_context",
            selected_stops=tuple(kept),
            day_assignments={s["stop_id"]: s["day"] for s in kept},
            sequence=tuple(s["stop_id"] for s in kept),
            lodging_assignments={str(day): hotels[day] for day in days},
            ordered_days=tuple({"day": day, "stop_ids": sequences[day]} for day in days),
            route_ids_by_day={day: f"{instance_id}_route_{day}" for day in days},
            owned_constraints=owned,
            created_at="2026-11-29T00:00:00+00:00",
        )

    generator = DisruptionGenerator(seed=seed, candidate_pool=candidates)
    # The stock generator picks targets from stops alone, not from ownership. A weather or
    # closure target that is also locked or booked contradicts itself (must stay, must go),
    # so such targets get at most a soft tier; every other stop draws its tier freely.
    removal_targets = {
        stop_id
        for scenario in generator.generate(make_parent(()))
        if scenario.family.value in {"weather_deterioration", "attraction_closure"}
        for stop_id in scenario.target_stop_ids
    }
    parent = make_parent(_owned_constraints(rng, kept, hotels, spec, removal_targets))
    # The stock generator gives candidates only to new_must_visit; offer the whole pool to
    # every family so replacements are possible. Disruption constraints are unchanged.
    scenarios = tuple(
        replace(
            scenario,
            request=replace(
                scenario.request,
                candidate_pois=_merge_candidates(scenario.request.candidate_pois, candidates),
            ),
        )
        for scenario in generator.generate(parent)
    )
    return GapInstance(
        instance_id=instance_id,
        seed=seed,
        spec=spec,
        parent=parent,
        candidates=candidates,
        route_matrix=matrix,
        day_route_config=config,
        scenarios=scenarios,
    )


def _matrix(instance_id: str, points: dict[str, tuple[float, float]], spec: GapInstanceSpec) -> RouteMatrix:
    ids = tuple(sorted(points))
    cells = {}
    for origin in ids:
        for destination in ids:
            if origin == destination:
                continue
            km = math.dist(points[origin], points[destination]) * spec.detour_factor
            minutes = max(1, math.ceil(km / spec.speed_kmh * 60))
            cells[origin, destination] = RouteMatrixCell(
                origin_id=origin,
                destination_id=destination,
                distance_m=max(1.0, round(km * 1000.0, 1)),
                duration_s=minutes * 60.0,
                provider=SYNTHETIC_PROVIDER,
                road_validated=False,
            )
    return RouteMatrix(
        matrix_id=f"{instance_id}_matrix",
        context_snapshot_id=f"{instance_id}_context",
        entity_ids=ids,
        cells=cells,
    )


def _nearest_neighbour(start: str, stop_ids: list[str], points: dict[str, tuple[float, float]]) -> tuple[str, ...]:
    order, here, left = [], start, sorted(stop_ids)
    while left:
        nxt = min(left, key=lambda sid: (math.dist(points[here], points[sid]), sid))
        order.append(nxt)
        left.remove(nxt)
        here = nxt
    return tuple(order)


def _owned_constraints(
    rng: Random,
    stops: list[dict[str, Any]],
    hotels: dict[int, str],
    spec: GapInstanceSpec,
    removal_targets: set[str],
) -> tuple[dict[str, Any], ...]:
    records = []
    for stop in stops:
        draw = rng.random()
        if stop["stop_id"] in removal_targets and draw < spec.locked_stop_rate + spec.booked_stop_rate:
            draw = spec.locked_stop_rate + spec.booked_stop_rate  # demote to the soft tier
        if draw < spec.locked_stop_rate:
            strength, origin, policy = "locked", "user", "never"
        elif draw < spec.locked_stop_rate + spec.booked_stop_rate:
            strength, origin, policy = "booked", "user_booking", "explicit_only"
        elif draw < spec.locked_stop_rate + spec.booked_stop_rate + spec.soft_stop_rate:
            strength, origin, policy = "soft", "user", "auto_with_penalty"
        else:
            continue
        records.append(
            OwnedConstraint(
                constraint_id=f"{strength}_{stop['stop_id']}",
                origin=origin,
                strength=strength,
                scope="stop",
                target_id=stop["stop_id"],
                relation="must_keep",  # existence ownership, priced by PlanDiff per tier
                value=True,
                confirmed=True,
                relaxation_policy=policy,
            ).to_record()
        )
    for day, hotel in hotels.items():
        if rng.random() < spec.booked_lodging_rate:
            records.append(
                OwnedConstraint(
                    constraint_id=f"booked_lodging_{day}",
                    origin="booking",
                    strength="booked",
                    scope="lodging",
                    target_id=hotel,
                    relation="protect",
                    value=True,
                    confirmed=True,
                    relaxation_policy="explicit_only",
                ).to_record()
            )
    return tuple(records)


def _merge_candidates(
    existing: tuple[dict[str, Any], ...], pool: tuple[dict[str, Any], ...]
) -> tuple[dict[str, Any], ...]:
    seen, merged = set(), []
    for candidate in (*existing, *pool):
        if candidate["stop_id"] not in seen:
            seen.add(candidate["stop_id"])
            merged.append(dict(candidate))
    return tuple(merged)


def _lat_lon(x_km: float, y_km: float) -> tuple[float, float]:
    """Place the synthetic plane near 36.5 N, 121.9 W (only used for nearest-candidate picks)."""
    latitude = 36.5 + y_km / 111.0
    return round(latitude, 6), round(-121.9 + x_km / (111.0 * math.cos(math.radians(36.5))), 6)


def _clock(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"
