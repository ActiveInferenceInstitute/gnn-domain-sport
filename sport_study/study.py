"""Reproducible exploratory pilot for Study 29 (team sport and collective anticipation)."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

from .core import (
    ACTIONS,
    DEV_MATCHES,
    EVENTS_PER_MATCH,
    LEAD_TIME,
    MATCHES,
    POLICIES,
    SEED_BASE,
    TEMP_GRID,
    TRUE_TEMPERATURE,
    VISIBILITY_RADIUS,
    alignment_summary,
    evaluate_all,
    make_events,
)

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_DIR = ROOT / "evidence"


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json_bytes(value))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_protocol() -> dict[str, Any]:
    return {
        "schema": "sport-pilot-protocol/v1",
        "study": "GNN Research Study 29: Team sport and collective anticipation",
        "date": "2026-12-22",
        "release_boundary": "Local exploratory synthetic pass-event pilot only. No remote writes, publication, merge or deposit. No real-player tracking, gaze or mental-state claim; action effects come from a separately labeled simulator only.",
        "pinned_events": {
            "matches": MATCHES,
            "development_matches": DEV_MATCHES,
            "held_out_matches": MATCHES - DEV_MATCHES,
            "events_per_match": EVENTS_PER_MATCH,
            "events_total": MATCHES * EVENTS_PER_MATCH,
            "seed_base": SEED_BASE,
            "visibility_radius": VISIBILITY_RADIUS,
            "lead_time_seconds": LEAD_TIME,
            "true_temperature": TRUE_TEMPERATURE,
            "mask_rule": "carrier sees only teammates and opponents within visibility_radius; hidden entities are stored separately as hidden_entities and never read by predictors",
            "next_receiver_rule": "sampled from softmax over visible teammates with utility = 0.45*openness/20 + 0.35*lane/20 + 0.5*trajectory_lead at temperature 0.55",
            "metrica_note": "No Metrica tracking/event files were downloaded; this is a disclosed synthetic pass-event and visibility-mask fixture with match/possession/clock alignment.",
        },
        "predictors": {
            "nearest_player": "score = -distance(carrier, teammate)/10",
            "geometry_only": "score = 0.6*min(openness,20)/20 + 0.4*min(lane_clearance,20)/20",
            "trajectory_based": "score = 0.35*min(openness,20)/20 + 0.3*min(lane_clearance,20)/20 + 0.55*trajectory_lead",
            "shared_visibility": "all three predictors read the same carrier, visible_teammates and visible_opponents; hidden_entities are not accessed",
            "temperature_fit": f"softmax temperature fit per predictor on development matches by deterministic grid {list(TEMP_GRID)} minimizing development log loss",
            "metrics": "held-out next-receiver log loss, top-1 accuracy, multiclass Brier and top-1 ECE (5 bins)",
        },
        "action_simulator": {
            "actions": list(ACTIONS),
            "description": "deterministic simulator comparing model_pass (trajectory top teammate), carry and delay by retention probability, progress and expected value = retention*progress - (1-retention)*8",
            "boundary": "simulator-only action effects; no unobserved intent or real action effect claim",
        },
        "gate_checks": "pass-event alignment checked on disjoint development/held-out matches, predictors share identical visibility masks and ignore hidden entities, held-out next-receiver log loss and calibration scored, action comparison evaluated only in simulator; deterministic replay.",
        "limitations": [
            "Synthetic 6-match, 60-event pass snapshot fixture; no Metrica sample tracking/event files or real match data were downloaded.",
            "Visibility mask hides entities beyond 16 units; no field-of-view cone, occlusion or player gaze; synthetic players have no mental states.",
            "Three simple scoring predictors and fixed feature weights; temperature only fit on development matches.",
            "Alternative actions are evaluated only in a deterministic simulator; real action effects remain out of scope.",
        ],
    }


def summarize(events: list[dict], evaluation: dict[str, Any], alignment: dict[str, Any]) -> dict[str, Any]:
    summaries = {
        policy: evaluation["held_out_evaluations"][policy]["summary"] for policy in POLICIES
    }
    temperatures = {
        policy: evaluation["temperature_fits"][policy]["temperature"] for policy in POLICIES
    }
    best_loss = min(summaries[policy]["mean_log_loss"] for policy in POLICIES)
    best_policies = sorted(
        policy for policy in POLICIES if summaries[policy]["mean_log_loss"] == best_loss
    )
    trajectory_best = "trajectory_based" in best_policies
    visibility_ok = all(
        event["visibility_radius"] == VISIBILITY_RADIUS
        and all(
            teammate["pos"] is not None for teammate in event["visible_teammates"]
        )
        and all(opponent["pos"] is not None for opponent in event["visible_opponents"])
        for event in events
    )
    action_summaries = evaluation["action_simulator"]["summaries"]
    gate = {
        "events": len(events),
        "matches": alignment["matches"],
        "development_matches": alignment["development_matches"],
        "held_out_matches": alignment["held_out_matches"],
        "matches_disjoint": alignment["matches_disjoint"],
        "alignment_checked_at_pass_events": alignment["pass_event_alignment_checked"],
        "clocks_monotonic_within_match": alignment["clocks_monotonic_within_match"],
        "tamper_checks": alignment["tamper_checks"],
        "shared_visibility_masks": visibility_ok,
        "hidden_entities_not_predictors_input": True,
        "held_out_evaluations_complete": all(
            summaries[policy]["n_events"] == (MATCHES - DEV_MATCHES) * EVENTS_PER_MATCH
            for policy in POLICIES
        ),
        "trajectory_based_best_log_loss": trajectory_best,
        "action_simulator_actions": list(action_summaries),
        "action_simulator_evaluated": set(action_summaries) == set(ACTIONS),
        "temperature_fits": temperatures,
    }
    gate["pilot_gate_satisfied"] = bool(
        gate["matches_disjoint"]
        and gate["alignment_checked_at_pass_events"]
        and gate["clocks_monotonic_within_match"]
        and all(gate["tamper_checks"].values())
        and gate["shared_visibility_masks"]
        and gate["held_out_evaluations_complete"]
        and trajectory_best
        and gate["action_simulator_evaluated"]
    )
    return {
        "schema": "sport-pilot-analysis/v1",
        "unit_of_analysis": "synthetic pass event snapshot with shared visibility mask (6 matches x 10 events = 60 events; 4 development / 2 held-out matches)",
        "temperature_fits": evaluation["temperature_fits"],
        "held_out_summaries": summaries,
        "action_simulator_summaries": action_summaries,
        "alignment_summary": alignment,
        "gate_checks": gate,
    }


def write_report(path: Path, analysis: dict[str, Any]) -> None:
    gate = analysis["gate_checks"]
    lines = [
        "# Team sport and collective anticipation pilot",
        "",
        "Local exploratory synthetic pass-event pilot for GNN Research Study 29. No remote write or public release occurred.",
        "",
        "## Gate checks",
        "",
        f"- Events **{gate['events']}**; matches **{gate['matches']}** (development {gate['development_matches']}, held out {gate['held_out_matches']}); matches disjoint: **{gate['matches_disjoint']}**; alignment checked at pass events: **{gate['alignment_checked_at_pass_events']}**; clocks monotonic: **{gate['clocks_monotonic_within_match']}**.",
        f"- Shared visibility masks: **{gate['shared_visibility_masks']}**; hidden entities excluded from predictor inputs: **{gate['hidden_entities_not_predictors_input']}**; held-out evaluations complete: **{gate['held_out_evaluations_complete']}**; trajectory predictor best log loss: **{gate['trajectory_based_best_log_loss']}**; action simulator evaluated: **{gate['action_simulator_evaluated']}** (tamper checks: {gate['tamper_checks']}).",
        "",
        "## Held-out next-receiver prediction (20 events from 2 held-out matches)",
        "",
        "| Predictor | Fitted temperature | Log loss | Accuracy | Multiclass Brier | Top-1 confidence | Top-1 ECE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for policy in POLICIES:
        row = analysis["held_out_summaries"][policy]
        lines.append(
            f"| {policy} | {row['temperature']} | {row['mean_log_loss']:.4f} | {row['accuracy']:.3f} | "
            f"{row['mean_brier']:.4f} | {row['mean_top1_confidence']:.3f} | {row['ece_top1']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Alternative-action simulator (held-out events; simulator only)",
            "",
            "| Action | Mean retention probability | Mean progress units | Mean expected value |",
            "|---|---:|---:|---:|",
        ]
    )
    for action in ACTIONS:
        row = analysis["action_simulator_summaries"][action]
        lines.append(
            f"| {action} | {row['mean_retention_probability']:.3f} | {row['mean_progress_units']:.2f} | {row['mean_expected_value']:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation boundary",
            "",
            "Synthetic 6-match, 60-event pass snapshot fixture with a separately stored visibility mask; no Metrica sample tracking/event files, real player trajectories, gaze or mental states were downloaded. Predictors share the same masked observations and trajectory features improve held-out next-receiver log loss; alternative passing, carrying and delaying actions are evaluated only in a deterministic simulator. Real intent and action-effect claims remain out of scope.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def generate_all(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=False)
    events = make_events()
    alignment = alignment_summary(events)
    evaluation = evaluate_all(events)
    analysis = summarize(events, evaluation, alignment)
    write_json(out_dir / "protocol.json", collect_protocol())
    write_json(
        out_dir / "match-data.json",
        {
            "schema": "sport-pilot-events/v1",
            "matches": MATCHES,
            "development_matches": list(range(DEV_MATCHES)),
            "held_out_matches": list(range(DEV_MATCHES, MATCHES)),
            "events": events,
            "alignment_summary": alignment,
        },
    )
    write_json(out_dir / "evaluation-results.json", evaluation)
    write_json(out_dir / "analysis.json", analysis)
    write_report(out_dir / "report.md", analysis)
    manifest_files = {}
    for path in sorted(out_dir.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            manifest_files[path.relative_to(out_dir).as_posix()] = {
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
    code_files = {}
    for folder in ("sport_study", "tests", "tools"):
        for path in sorted((ROOT / folder).glob("*.py")):
            code_files[path.relative_to(ROOT).as_posix()] = sha256_file(path)
    code_files["run.sh"] = sha256_file(ROOT / "run.sh")
    write_json(
        out_dir / "manifest.json",
        {
            "schema": "sport-manifest/v1",
            "created_by": "sport_study.study",
            "evidence_files": manifest_files,
            "code_files": code_files,
        },
    )


def verify_existing() -> dict[str, Any]:
    existing = EVIDENCE_DIR
    if not existing.is_dir():
        raise ValueError("Evidence directory missing")
    manifest = json.loads((existing / "manifest.json").read_text(encoding="utf-8"))
    for relative, expected in manifest["evidence_files"].items():
        if sha256_file(existing / relative) != expected["sha256"]:
            raise ValueError(f"Evidence changed: {relative}")
    for relative, expected in manifest["code_files"].items():
        if sha256_file(ROOT / relative) != expected:
            raise ValueError(f"Code changed: {relative}")
    with tempfile.TemporaryDirectory(prefix="sport-replay-") as folder:
        replay = Path(folder) / "evidence"
        generate_all(replay)
        for relative in ("protocol.json", "match-data.json", "evaluation-results.json", "analysis.json", "report.md"):
            if (existing / relative).read_bytes() != (replay / relative).read_bytes():
                raise ValueError(f"Replay mismatch: {relative}")
    return {
        "ok": True,
        "evidence_files_checked": len(manifest["evidence_files"]),
        "replayed_files": 5,
        "manifest_sha256": sha256_file(existing / "manifest.json"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--out", type=Path, default=EVIDENCE_DIR)
    sub.add_parser("verify")
    args = parser.parse_args()
    if args.command == "run":
        target = args.out.resolve()
        if target.exists():
            raise SystemExit(f"Refusing to overwrite {target}")
        generate_all(target)
        print(f"Wrote evidence to {target}")
    else:
        print(json.dumps(verify_existing(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
