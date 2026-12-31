"""Synthetic pass-event snapshots, visibility masks and receiver predictors for Study 29."""

from __future__ import annotations

import math
import random
import statistics

SEED_BASE = 29000
MATCHES = 6
DEV_MATCHES = 4
EVENTS_PER_MATCH = 10
POSITION_DECIMALS = 9
VISIBILITY_RADIUS = 16.0
LEAD_TIME = 1.5
TRUE_TEMPERATURE = 0.55
TEMP_GRID = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)
POLICIES = ("nearest_player", "geometry_only", "trajectory_based")
ACTIONS = ("model_pass", "carry", "delay")


def pinned_position(x: float, lower: float, upper: float) -> float:
    """Clamp a pitch coordinate and round it so serialized evidence is platform-independent.

    ``math.cos`` and ``math.sin`` may differ in the last bit across C libraries, so
    coordinates are pinned to ``POSITION_DECIMALS`` decimals before they are stored,
    compared or hashed. Downstream computation then sees identical inputs on every
    platform.
    """
    return round(max(lower, min(upper, x)), POSITION_DECIMALS)


def distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def segment_point_distance(a: tuple[float, float], b: tuple[float, float], p: tuple[float, float]) -> float:
    ax, ay = a
    bx, by = b
    px, py = p
    dx, dy = bx - ax, by - ay
    length_squared = dx * dx + dy * dy
    if length_squared == 0.0:
        return distance(a, p)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length_squared))
    projection = (ax + t * dx, ay + t * dy)
    return distance(projection, p)


def make_events() -> list[dict]:
    rng = random.Random(SEED_BASE)
    events = []
    for match in range(MATCHES):
        for event_index in range(EVENTS_PER_MATCH):
            carrier = (
                pinned_position(rng.uniform(25, 75), 25.0, 75.0),
                pinned_position(rng.uniform(15, 45), 15.0, 45.0),
            )
            mates = []
            for k in range(4):
                angle = rng.uniform(0, 2 * math.pi)
                radius = rng.uniform(4, 14)
                pos = (
                    pinned_position(carrier[0] + radius * math.cos(angle), 0.0, 100.0),
                    pinned_position(carrier[1] + radius * math.sin(angle), 0.0, 60.0),
                )
                vel = (rng.uniform(-3, 3), rng.uniform(-3, 3))
                mates.append({"id": f"T{k + 1}", "pos": pos, "vel": vel})
            hidden_teammate = {
                "id": "T5",
                "kind": "teammate",
                "pos": (
                    pinned_position(carrier[0] + (30.0 if carrier[0] < 50 else -30.0), 0.0, 100.0),
                    carrier[1],
                ),
                "vel": (0.0, 0.0),
            }
            mates.append(hidden_teammate)
            opponents = []
            for k in range(5):
                angle = rng.uniform(0, 2 * math.pi)
                radius = rng.uniform(3, 24)
                pos = (
                    pinned_position(carrier[0] + radius * math.cos(angle), 0.0, 100.0),
                    pinned_position(carrier[1] + radius * math.sin(angle), 0.0, 60.0),
                )
                opponents.append({"id": f"O{k + 1}", "pos": pos, "vel": (rng.uniform(-2, 2), rng.uniform(-2, 2))})
            hidden_opponent = {
                "id": "O6",
                "kind": "opponent",
                "pos": (
                    pinned_position(carrier[0] + (40.0 if carrier[0] < 50 else -40.0), 0.0, 100.0),
                    carrier[1],
                ),
                "vel": (0.0, 0.0),
            }
            opponents.append(hidden_opponent)
            visible_teammates = [tm for tm in mates if distance(carrier, tm["pos"]) <= VISIBILITY_RADIUS]
            if len(visible_teammates) < 2:
                visible_teammates = sorted(mates, key=lambda tm: distance(carrier, tm["pos"]))[:2]
            visible_opponents = [op for op in opponents if distance(carrier, op["pos"]) <= VISIBILITY_RADIUS]
            utilities = []
            for teammate in visible_teammates:
                feat = teammate_features(carrier, teammate, visible_opponents)
                utility = (
                    0.45 * min(feat["openness"], 20.0) / 20.0
                    + 0.35 * min(feat["lane_clearance"], 20.0) / 20.0
                    + 0.5 * feat["trajectory_lead"]
                )
                utilities.append(utility)
            exponential = [math.exp(value / TRUE_TEMPERATURE) for value in utilities]
            total = sum(exponential)
            probabilities = [value / total for value in exponential]
            draw = rng.random()
            cumulative = 0.0
            chosen_index = len(probabilities) - 1
            for index, probability in enumerate(probabilities):
                cumulative += probability
                if draw <= cumulative:
                    chosen_index = index
                    break
            hidden_entities = [hidden_teammate, hidden_opponent]
            events.append(
                {
                    "event_id": match * 100 + event_index,
                    "match_id": match,
                    "split": "development" if match < DEV_MATCHES else "held_out",
                    "possession_id": f"M{match}-P{event_index}",
                    "clock_seconds": round(10.0 + event_index * 47.3, 1),
                    "carrier": carrier,
                    "visible_teammates": visible_teammates,
                    "visible_opponents": visible_opponents,
                    "hidden_entities": hidden_entities,
                    "next_receiver": visible_teammates[chosen_index]["id"],
                    "visibility_radius": VISIBILITY_RADIUS,
                }
            )
    return events


def teammate_features(
    carrier: tuple[float, float], teammate: dict, opponents: list[dict]
) -> dict:
    pos = teammate["pos"]
    velocity = teammate["vel"]
    next_pos = (pos[0] + LEAD_TIME * velocity[0], pos[1] + LEAD_TIME * velocity[1])
    openness = min((distance(next_pos, opponent["pos"]) for opponent in opponents), default=40.0)
    lane_clearance = min(
        (segment_point_distance(carrier, next_pos, opponent["pos"]) for opponent in opponents),
        default=40.0,
    )
    dx, dy = next_pos[0] - carrier[0], next_pos[1] - carrier[1]
    pass_norm = math.hypot(dx, dy) or 1.0
    velocity_norm = math.hypot(velocity[0], velocity[1]) or 1.0
    trajectory_lead = (dx / pass_norm) * (velocity[0] / velocity_norm) + (dy / pass_norm) * (
        velocity[1] / velocity_norm
    )
    return {
        "distance": distance(carrier, pos),
        "openness": openness,
        "lane_clearance": lane_clearance,
        "trajectory_lead": trajectory_lead,
        "next_pos": next_pos,
    }


def score_to_distribution(scores: list[float], temperature: float) -> list[float]:
    scaled = [score / temperature for score in scores]
    maximum = max(scaled)
    exponential = [math.exp(value - maximum) for value in scaled]
    total = sum(exponential)
    return [value / total for value in exponential]


def event_features(event: dict) -> list[dict]:
    """Features are computed only from carrier and visible entities; hidden_entities is not read."""
    carrier = event["carrier"]
    return [
        teammate_features(carrier, teammate, event["visible_opponents"])
        for teammate in event["visible_teammates"]
    ]


def policy_scores(policy: str, features: list[dict]) -> list[float]:
    if policy == "nearest_player":
        return [-feat["distance"] / 10.0 for feat in features]
    if policy == "geometry_only":
        return [
            0.6 * min(feat["openness"], 20.0) / 20.0
            + 0.4 * min(feat["lane_clearance"], 20.0) / 20.0
            for feat in features
        ]
    if policy == "trajectory_based":
        return [
            0.35 * min(feat["openness"], 20.0) / 20.0
            + 0.3 * min(feat["lane_clearance"], 20.0) / 20.0
            + 0.55 * feat["trajectory_lead"]
            for feat in features
        ]
    raise ValueError(f"Unknown policy {policy}")


def predict_probabilities(event: dict, policy: str, temperature: float) -> dict:
    features = event_features(event)
    probabilities = score_to_distribution(policy_scores(policy, features), temperature)
    ids = [teammate["id"] for teammate in event["visible_teammates"]]
    return {"ids": ids, "probabilities": probabilities, "features": features}


def validate_event(event: dict) -> bool:
    if event["match_id"] not in range(MATCHES):
        return False
    if event["split"] != ("development" if event["match_id"] < DEV_MATCHES else "held_out"):
        return False
    if not event["possession_id"] or event["clock_seconds"] <= 0.0:
        return False
    cx, cy = event["carrier"]
    if not (0.0 <= cx <= 100.0 and 0.0 <= cy <= 60.0):
        return False
    teammates = event["visible_teammates"]
    if len(teammates) < 2 or len({tm["id"] for tm in teammates}) != len(teammates):
        return False
    for teammate in teammates:
        if distance(event["carrier"], teammate["pos"]) > event["visibility_radius"] + 1e-9:
            return False
    if len({op["id"] for op in event["visible_opponents"]}) != len(event["visible_opponents"]):
        return False
    for opponent in event["visible_opponents"]:
        if distance(event["carrier"], opponent["pos"]) > event["visibility_radius"] + 1e-9:
            return False
    for hidden in event["hidden_entities"]:
        if distance(event["carrier"], hidden["pos"]) <= event["visibility_radius"]:
            return False
    if event["next_receiver"] not in {tm["id"] for tm in teammates}:
        return False
    return True


def alignment_summary(events: list[dict]) -> dict:
    matches = sorted({event["match_id"] for event in events})
    dev_matches = sorted({event["match_id"] for event in events if event["split"] == "development"})
    held_matches = sorted({event["match_id"] for event in events if event["split"] == "held_out"})
    clocks_monotonic = True
    for match in matches:
        match_events = [event for event in events if event["match_id"] == match]
        clocks = [event["clock_seconds"] for event in match_events]
        if any(b <= a for a, b in zip(clocks, clocks[1:])):
            clocks_monotonic = False
    all_valid = all(validate_event(event) for event in events)
    sample = events[0]
    bad_receiver = {**sample, "next_receiver": "HIDDEN"}
    bad_clock = {**sample, "clock_seconds": 0.0}
    return {
        "events": len(events),
        "matches": len(matches),
        "development_matches": dev_matches,
        "held_out_matches": held_matches,
        "matches_disjoint": set(dev_matches).isdisjoint(set(held_matches))
        and len(dev_matches) + len(held_matches) == MATCHES,
        "all_events_valid": all_valid,
        "clocks_monotonic_within_match": clocks_monotonic,
        "pass_event_alignment_checked": all_valid and clocks_monotonic,
        "tamper_checks": {
            "rejects_nonvisible_receiver": not validate_event(bad_receiver),
            "rejects_nonpositive_clock": not validate_event(bad_clock),
        },
    }


def _log_loss(probabilities: list[float], actual_index: int) -> float:
    return -math.log(max(1e-12, probabilities[actual_index]))


def fit_temperature(events: list[dict], policy: str) -> dict:
    best = None
    for temperature in TEMP_GRID:
        losses = []
        for event in events:
            result = predict_probabilities(event, policy, temperature)
            actual_index = result["ids"].index(event["next_receiver"])
            losses.append(_log_loss(result["probabilities"], actual_index))
        mean_loss = statistics.fmean(losses)
        if best is None or mean_loss < best[0]:
            best = (mean_loss, temperature)
    assert best is not None
    return {"policy": policy, "temperature": best[1], "development_log_loss": round(best[0], 9)}


def calibration_error(confidences: list[float], correct: list[int], bins: int = 5) -> float:
    total = len(confidences)
    error = 0.0
    for bin_index in range(bins):
        low = bin_index / bins
        high = (bin_index + 1) / bins
        members = [
            index
            for index, confidence in enumerate(confidences)
            if (low <= confidence < high) or (bin_index == bins - 1 and confidence == 1.0)
        ]
        if not members:
            continue
        mean_conf = statistics.fmean(confidences[index] for index in members)
        accuracy = statistics.fmean(correct[index] for index in members)
        error += len(members) / total * abs(accuracy - mean_conf)
    return error


def score_predictions(events: list[dict], policy: str, temperature: float) -> dict:
    rows = []
    for event in events:
        result = predict_probabilities(event, policy, temperature)
        ids = result["ids"]
        actual_index = ids.index(event["next_receiver"])
        probabilities = result["probabilities"]
        predicted_index = max(range(len(probabilities)), key=lambda index: (probabilities[index], -index))
        probabilities_rounded = [round(value, 12) for value in probabilities]
        brier = sum(
            (probabilities[index] - (1.0 if index == actual_index else 0.0)) ** 2
            for index in range(len(probabilities))
        )
        rows.append(
            {
                "event_id": event["event_id"],
                "match_id": event["match_id"],
                "possession_id": event["possession_id"],
                "policy": policy,
                "candidate_ids": ids,
                "probabilities": probabilities_rounded,
                "predicted_receiver": ids[predicted_index],
                "actual_receiver": event["next_receiver"],
                "correct": int(predicted_index == actual_index),
                "top1_confidence": round(probabilities[predicted_index], 12),
                "log_loss": round(_log_loss(probabilities, actual_index), 12),
                "brier": round(brier, 12),
            }
        )
    confidences = [row["top1_confidence"] for row in rows]
    correct = [row["correct"] for row in rows]
    summary = {
        "n_events": len(rows),
        "mean_log_loss": round(statistics.fmean(row["log_loss"] for row in rows), 9),
        "accuracy": round(statistics.fmean(correct), 9),
        "mean_brier": round(statistics.fmean(row["brier"] for row in rows), 9),
        "mean_top1_confidence": round(statistics.fmean(confidences), 9),
        "ece_top1": round(calibration_error(confidences, correct), 9),
        "policy": policy,
        "temperature": temperature,
    }
    return {"rows": rows, "summary": summary}


def sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, value))))


def evaluate_actions(events: list[dict], model_temperature: float) -> dict:
    action_rows = []
    for event in events:
        carrier = event["carrier"]
        features = event_features(event)
        scores = policy_scores("trajectory_based", features)
        probabilities = score_to_distribution(scores, model_temperature)
        chosen_index = max(range(len(probabilities)), key=lambda index: (probabilities[index], -index))
        chosen_features = features[chosen_index]
        next_pos = chosen_features["next_pos"]
        pass_pressure = min(
            (distance(next_pos, opp["pos"]) for opp in event["visible_opponents"]),
            default=40.0,
        )
        pass_retention = sigmoid((pass_pressure - 5.0) / 3.0 + (chosen_features["lane_clearance"] - 4.0) / 6.0)
        pass_progress = next_pos[0] - carrier[0]
        carry_pressure = min(
            (distance(carrier, opp["pos"]) for opp in event["visible_opponents"]),
            default=40.0,
        )
        carry_retention = sigmoid((carry_pressure - 3.5) / 2.5)
        carry_progress = 2.5
        delay_retention = sigmoid((carry_pressure - 1.5) / 2.5)
        delay_progress = -1.0
        action_rows.append(
            {
                "event_id": event["event_id"],
                "match_id": event["match_id"],
                "model_pass": {
                    "receiver": event["visible_teammates"][chosen_index]["id"],
                    "retention_probability": round(pass_retention, 9),
                    "progress_units": round(pass_progress, 9),
                    "expected_value": round(pass_retention * pass_progress - (1.0 - pass_retention) * 8.0, 9),
                },
                "carry": {
                    "retention_probability": round(carry_retention, 9),
                    "progress_units": carry_progress,
                    "expected_value": round(carry_retention * carry_progress - (1.0 - carry_retention) * 8.0, 9),
                },
                "delay": {
                    "retention_probability": round(delay_retention, 9),
                    "progress_units": delay_progress,
                    "expected_value": round(delay_retention * delay_progress - (1.0 - delay_retention) * 8.0, 9),
                },
            }
        )
    summaries = {}
    for action in ACTIONS:
        summaries[action] = {
            "mean_retention_probability": round(
                statistics.fmean(row[action]["retention_probability"] for row in action_rows), 9
            ),
            "mean_progress_units": round(
                statistics.fmean(row[action]["progress_units"] for row in action_rows), 9
            ),
            "mean_expected_value": round(
                statistics.fmean(row[action]["expected_value"] for row in action_rows), 9
            ),
        }
    return {"simulator_note": "action outcomes are a deterministic simulator only; no real tracking data", "summaries": summaries, "rows": action_rows}


def evaluate_all(events: list[dict]) -> dict:
    development = [event for event in events if event["split"] == "development"]
    held_out = [event for event in events if event["split"] == "held_out"]
    fits = {policy: fit_temperature(development, policy) for policy in POLICIES}
    evaluations = {}
    for policy in POLICIES:
        temperature = fits[policy]["temperature"]
        evaluations[policy] = score_predictions(held_out, policy, temperature)
    actions = evaluate_actions(held_out, fits["trajectory_based"]["temperature"])
    return {
        "schema": "sport-pilot-evaluation/v1",
        "temperature_fits": fits,
        "held_out_evaluations": evaluations,
        "action_simulator": actions,
    }
