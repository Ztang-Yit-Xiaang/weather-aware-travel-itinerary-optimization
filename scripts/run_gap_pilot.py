"""Pilot: progressive repair versus the certified preservation-first MILP on generated trips.

For every generated instance and disruption family, run both methods on identical inputs
with the same accept-all evaluator, then score both children with one shared function:
the FULL_REOPTIMIZATION master model's lexicographic components (the MILP's own objective)
plus travel minutes, and PlanDiff's weighted edit cost. Writes one JSONL row per run and a
summary JSON.

    python scripts/run_gap_pilot.py --seeds 0-9 --out gap_runs/pilot_v1
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from itinerary_system.benchmark.gap_instances import generate_gap_instance  # noqa: E402
from itinerary_system.plans import compute_plan_diff  # noqa: E402
from itinerary_system.plans.repository import PlanRepository  # noqa: E402
from itinerary_system.repair.context import PlannerContextMode  # noqa: E402
from itinerary_system.repair.day_route_solver import evaluate_route_sequence  # noqa: E402
from itinerary_system.repair.exact_baselines import _route_ids_for_sequences, _stop_lookup  # noqa: E402
from itinerary_system.repair.exact_preservation_milp import plan_exact_preservation_first_repair  # noqa: E402
from itinerary_system.repair.master_model import RepairSolution, build_repair_master_model  # noqa: E402
from itinerary_system.repair.neighborhood import (  # noqa: E402
    REPAIR_RADIUS_ORDER,
    RepairRadius,
    build_repair_neighborhood,
)
from itinerary_system.repair.progressive import repair_progressively  # noqa: E402

TOL = 1e-6


class AcceptAllEvaluator:
    """Both methods already check route feasibility; this gate accepts every child."""

    def evaluate(self, child_plan):
        return {
            "evaluation_id": f"accept_{child_plan.plan_id}",
            "eligible": True,
            "comparison_eligibility": "eligible",
            "evaluation_status": "PASSED",
            "reason": "pilot_accept_all",
        }


def score(parent, request, matrix, config, child):
    """Shared scoring of a child plan under the full-radius master model."""
    neighborhood = build_repair_neighborhood(parent, request, RepairRadius.FULL_REOPTIMIZATION)
    model = build_repair_master_model(
        parent, request, neighborhood, matrix, planner_context_mode=PlannerContextMode.AWARE
    )
    days = tuple(sorted(neighborhood.editable_days))
    sequences = {
        str(day): tuple(sid for sid in child.sequence if int(child.day_assignments.get(sid, -1)) == day) for day in days
    }
    routes = _route_ids_for_sequences(
        model, matrix, sequences, closed_route_ids=set(model.metadata.get("context_closed_route_ids", ()))
    )
    solution = RepairSolution(
        selected_stop_ids=tuple(child.sequence),
        day_assignments={sid: int(day) for sid, day in child.day_assignments.items() if sid in set(child.sequence)},
        lodging_assignments={str(k): v for k, v in child.lodging_assignments.items()},
        route_ids_by_day=routes,
        metadata={"day_sequences": sequences},
    )
    values = model.variable_values(solution)
    components = sorted(model.objective_components, key=lambda c: c.priority)
    vector = [float(c.evaluate(values)) for c in components]
    lookup = tuple(_stop_lookup(model).values())
    travel, violations = 0.0, []
    for day in days:
        ev = evaluate_route_sequence(
            matrix, day=day, stop_sequence=sequences[str(day)], stop_records=lookup, config=config
        )
        travel += ev.travel_minutes
        violations.extend(ev.violations)
    violations.extend(model.validate_solution(solution))
    diff = compute_plan_diff(parent, child)
    return {
        "component_names": [c.name for c in components],
        "vector": vector + [round(travel, 6)],
        "plan_diff_weighted_edit_cost": float(diff.weighted_edit_cost),
        "shared_check_violations": list(violations),
    }


def lex_compare(a, b):
    for x, y in zip(a, b, strict=True):
        if x < y - TOL:
            return -1
        if x > y + TOL:
            return 1
    return 0


def run_one(instance, scenario, time_limit_s):
    parent, matrix, config = instance.parent, instance.route_matrix, instance.day_route_config
    request = scenario.request
    evaluator = AcceptAllEvaluator()
    row = {
        "instance_id": instance.instance_id,
        "seed": instance.seed,
        "family": scenario.family.value,
        "affected_days": list(scenario.affected_days),
    }
    with tempfile.TemporaryDirectory() as tmp:
        repo = PlanRepository(Path(tmp) / "plans")
        repo.save(parent)
        started = monotonic()
        outcome = repair_progressively(request, repo, evaluator, route_matrix=matrix, day_route_config=config)
        row["progressive"] = {
            "status": outcome.status,
            "accepted_radius": outcome.accepted_radius.value if outcome.accepted_radius else None,
            "attempted_radii": [a.radius.value for a in outcome.attempts],
            "seconds": round(monotonic() - started, 3),
        }
        if outcome.child_plan is not None:
            row["progressive"].update(score(parent, request, matrix, config, outcome.child_plan))
    started = monotonic()
    exact = plan_exact_preservation_first_repair(
        parent, request, matrix, day_route_config=config, evaluator=evaluator, time_limit_s=time_limit_s
    )
    row["exact"] = {
        "status": exact.status,
        "certification": exact.planner_run.solver_certification,
        "solver_status_raw": exact.planner_run.solver_status_raw,
        "failure_reasons": list(exact.failure_reasons),
        "seconds": round(monotonic() - started, 3),
    }
    if exact.child_plan is not None:
        row["exact"].update(score(parent, request, matrix, config, exact.child_plan))
    # Certified optimum inside each radius: separates pool loss (progressive vs exact at the
    # accepted radius) from stopping loss (exact at that radius vs global exact).
    row["exact_by_radius"] = {}
    for radius in REPAIR_RADIUS_ORDER:
        result = plan_exact_preservation_first_repair(
            parent,
            request,
            matrix,
            day_route_config=config,
            evaluator=evaluator,
            time_limit_s=time_limit_s,
            radius=radius,
        )
        row["exact_by_radius"][radius.value] = {
            "status": result.status,
            "certification": result.planner_run.solver_certification,
            "vector": score(parent, request, matrix, config, result.child_plan)["vector"]
            if result.child_plan
            else None,
        }
    row["comparison"] = classify(row)
    return row


def classify(row):
    p, e = row["progressive"], row["exact"]
    certified = e["certification"] == "OPTIMALITY_CERTIFIED"
    if "vector" not in p and "vector" not in e:
        return {"outcome": "both_failed" if not certified else "unexpected"}
    if "vector" not in p:
        return {"outcome": "progressive_failed_exact_found" if certified else "progressive_failed_exact_uncertified"}
    if "vector" not in e:
        return {"outcome": "exact_failed_" + ("infeasible_certified" if not e["failure_reasons"] else "uncertified")}
    order = lex_compare(p["vector"], e["vector"])
    first = next((i for i, (x, y) in enumerate(zip(p["vector"], e["vector"], strict=True)) if abs(x - y) > TOL), None)
    gaps = [round(x - y, 6) for x, y in zip(p["vector"], e["vector"], strict=True)]
    outcome = {0: "equal", 1: "progressive_worse", -1: "exact_worse_CHECK"}[order]
    return {
        "outcome": outcome,
        "first_differing_component": first,
        "component_gaps": gaps,
        "plan_diff_gap": round(p["plan_diff_weighted_edit_cost"] - e["plan_diff_weighted_edit_cost"], 6),
    }


def parse_seeds(text):
    seeds = []
    for part in text.split(","):
        lo, _, hi = part.partition("-")
        seeds.extend(range(int(lo), int(hi or lo) + 1))
    return seeds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0-9")
    parser.add_argument("--out", default="gap_runs/pilot_v1")
    parser.add_argument("--time-limit", type=float, default=120.0)
    args = parser.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "rows.jsonl"
    counts, rows = {}, []
    with rows_path.open("w", encoding="utf-8") as handle:
        for seed in parse_seeds(args.seeds):
            instance = generate_gap_instance(seed)
            (out / f"{instance.instance_id}_summary.json").write_text(json.dumps(instance.summary(), indent=2))
            for scenario in instance.scenarios:
                try:
                    row = run_one(instance, scenario, args.time_limit)
                except Exception as exc:  # retained, never hidden
                    row = {
                        "instance_id": instance.instance_id,
                        "family": scenario.family.value,
                        "comparison": {"outcome": "harness_error"},
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                rows.append(row)
                handle.write(json.dumps(row) + "\n")
                handle.flush()
                outcome = row["comparison"]["outcome"]
                counts[outcome] = counts.get(outcome, 0) + 1
                print(
                    instance.instance_id,
                    row["family"],
                    outcome,
                    row.get("progressive", {}).get("seconds"),
                    row.get("exact", {}).get("seconds"),
                    flush=True,
                )
    summary = {"seeds": args.seeds, "time_limit_s": args.time_limit, "row_count": len(rows), "outcomes": counts}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
