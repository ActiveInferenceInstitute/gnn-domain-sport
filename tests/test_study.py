import json
import tempfile
import unittest
from pathlib import Path

from sport_study import study
from sport_study.core import EVENTS_PER_MATCH, MATCHES, POLICIES


class SportStudyTests(unittest.TestCase):
    def test_protocol_declares_visibility_and_simulator_boundary(self):
        protocol = study.collect_protocol()
        self.assertEqual(protocol["pinned_events"]["matches"], MATCHES)
        self.assertEqual(protocol["pinned_events"]["events_per_match"], EVENTS_PER_MATCH)
        self.assertEqual(set(protocol["predictors"]) - {"shared_visibility", "temperature_fit", "metrics"}, set(POLICIES))
        self.assertIn("No Metrica", protocol["pinned_events"]["metrica_note"])
        self.assertIn("simulator-only", protocol["action_simulator"]["boundary"])
        self.assertIn("No remote", protocol["release_boundary"])

    def test_generate_and_verify_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "evidence"
            study.generate_all(target)
            analysis = json.loads((target / "analysis.json").read_text())
            match_data = json.loads((target / "match-data.json").read_text())
            evaluation = json.loads((target / "evaluation-results.json").read_text())
            gate = analysis["gate_checks"]
            self.assertTrue(gate["pilot_gate_satisfied"])
            self.assertTrue(gate["matches_disjoint"])
            self.assertTrue(gate["alignment_checked_at_pass_events"])
            self.assertTrue(gate["shared_visibility_masks"])
            self.assertTrue(gate["held_out_evaluations_complete"])
            self.assertTrue(gate["trajectory_based_best_log_loss"])
            self.assertTrue(gate["action_simulator_evaluated"])
            self.assertEqual(gate["events"], len(match_data["events"]))
            self.assertEqual(set(evaluation["held_out_evaluations"]), set(POLICIES))
            old = study.EVIDENCE_DIR
            try:
                study.EVIDENCE_DIR = target
                result = study.verify_existing()
                self.assertTrue(result["ok"])
                self.assertEqual(result["replayed_files"], 5)
            finally:
                study.EVIDENCE_DIR = old


if __name__ == "__main__":
    unittest.main()
