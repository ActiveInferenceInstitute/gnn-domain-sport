import copy
import math
import unittest
from unittest import mock

from sport_study.core import (
    ACTIONS,
    DEV_MATCHES,
    EVENTS_PER_MATCH,
    MATCHES,
    POLICIES,
    POSITION_DECIMALS,
    VISIBILITY_RADIUS,
    alignment_summary,
    evaluate_all,
    event_features,
    fit_temperature,
    make_events,
    predict_probabilities,
    validate_event,
)


class SportCoreTests(unittest.TestCase):
    def test_events_pinned_disjoint_and_aligned(self):
        first = make_events()
        second = make_events()
        self.assertEqual(first, second)
        self.assertEqual(len(first), MATCHES * EVENTS_PER_MATCH)
        self.assertTrue(all(validate_event(event) for event in first))
        alignment = alignment_summary(first)
        self.assertTrue(alignment["matches_disjoint"])
        self.assertTrue(alignment["pass_event_alignment_checked"])
        self.assertTrue(alignment["clocks_monotonic_within_match"])
        self.assertTrue(all(alignment["tamper_checks"].values()))
        for event in first:
            self.assertEqual(event["split"], "development" if event["match_id"] < DEV_MATCHES else "held_out")
            self.assertEqual(event["visibility_radius"], VISIBILITY_RADIUS)
            visible_ids = {tm["id"] for tm in event["visible_teammates"]}
            self.assertIn(event["next_receiver"], visible_ids)
            self.assertGreaterEqual(len(visible_ids), 2)
        broken = copy.deepcopy(first[0])
        broken["next_receiver"] = "HIDDEN"
        self.assertFalse(validate_event(broken))
        broken_clock = copy.deepcopy(first[0])
        broken_clock["clock_seconds"] = 0.0
        self.assertFalse(validate_event(broken_clock))

    def test_coordinates_are_pinned_against_libm_last_bit_drift(self):
        baseline = make_events()
        original_cos, original_sin = math.cos, math.sin

        def drift(function, value, direction):
            return math.nextafter(function(value), direction)

        # glibc and macOS libm differ in the last bit of cos/sin; the pinned
        # coordinates must absorb that drift so replay stays byte-exact.
        with (
            mock.patch("math.cos", lambda value: drift(original_cos, value, math.inf)),
            mock.patch("math.sin", lambda value: drift(original_sin, value, -math.inf)),
        ):
            drifted = make_events()
        self.assertEqual(baseline, drifted)
        for event in baseline:
            coordinates = [event["carrier"]]
            for group in ("visible_teammates", "visible_opponents", "hidden_entities"):
                coordinates.extend(entity["pos"] for entity in event[group])
            for x, y in coordinates:
                self.assertEqual(x, round(x, POSITION_DECIMALS))
                self.assertEqual(y, round(y, POSITION_DECIMALS))

    def test_visibility_mask_invariance(self):
        event = make_events()[0]
        baseline_features = event_features(event)
        baseline = {
            policy: predict_probabilities(event, policy, 1.0)["probabilities"]
            for policy in POLICIES
        }
        tampered = copy.deepcopy(event)
        for hidden in tampered["hidden_entities"]:
            hidden["pos"] = [0.0, 0.0]
            hidden["vel"] = [99.0, -99.0]
        tampered_features = event_features(tampered)
        self.assertEqual(baseline_features, tampered_features)
        for policy in POLICIES:
            self.assertEqual(
                baseline[policy],
                predict_probabilities(tampered, policy, 1.0)["probabilities"],
            )

    def test_probabilities_and_temperature_fit(self):
        events = make_events()
        development = [event for event in events if event["split"] == "development"]
        fits = {policy: fit_temperature(development, policy) for policy in POLICIES}
        for policy, fit in fits.items():
            self.assertIn(fit["temperature"], (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0))
            result = predict_probabilities(development[0], policy, fit["temperature"])
            self.assertEqual(len(result["ids"]), len(result["probabilities"]))
            self.assertAlmostEqual(sum(result["probabilities"]), 1.0, places=9)
            self.assertTrue(all(math.isfinite(value) and value > 0 for value in result["probabilities"]))
        self.assertEqual(fits, {policy: fit_temperature(development, policy) for policy in POLICIES})
        self.assertLess(
            fits["trajectory_based"]["development_log_loss"],
            fits["nearest_player"]["development_log_loss"],
        )

    def test_held_out_evaluation_and_action_simulator(self):
        events = make_events()
        evaluation = evaluate_all(events)
        self.assertEqual(set(evaluation["held_out_evaluations"]), set(POLICIES))
        for policy in POLICIES:
            summary = evaluation["held_out_evaluations"][policy]["summary"]
            self.assertEqual(summary["n_events"], (MATCHES - DEV_MATCHES) * EVENTS_PER_MATCH)
            self.assertTrue(math.isfinite(summary["mean_log_loss"]))
            self.assertGreaterEqual(summary["mean_brier"], 0.0)
            self.assertTrue(0.0 <= summary["ece_top1"] <= 1.0)
            self.assertTrue(0.0 <= summary["accuracy"] <= 1.0)
        summaries = evaluation["held_out_evaluations"]
        self.assertLess(
            summaries["trajectory_based"]["summary"]["mean_log_loss"],
            summaries["nearest_player"]["summary"]["mean_log_loss"],
        )
        actions = evaluation["action_simulator"]
        self.assertEqual(set(actions["summaries"]), set(ACTIONS))
        for action in ACTIONS:
            row = actions["summaries"][action]
            self.assertTrue(0.0 <= row["mean_retention_probability"] <= 1.0)
            self.assertTrue(math.isfinite(row["mean_progress_units"]))
            self.assertTrue(math.isfinite(row["mean_expected_value"]))
        self.assertEqual(len(actions["rows"]), (MATCHES - DEV_MATCHES) * EVENTS_PER_MATCH)

    def test_softmax_temperature_limits(self):
        from sport_study.core import score_to_distribution

        uniform = score_to_distribution([1.0, 1.0, 1.0], 1.0)
        self.assertTrue(all(abs(value - 1 / 3) < 1e-12 for value in uniform))
        sharp = score_to_distribution([5.0, 1.0], 0.1)
        self.assertGreater(sharp[0], 0.99)
        flat = score_to_distribution([5.0, 1.0], 100.0)
        self.assertLess(flat[0], flat[1] + 0.1)


if __name__ == "__main__":
    unittest.main()
