import json
import unittest
from pathlib import Path

from behavioral_eval import (
    BehavioralEval,
    DeterministicPolicyModel,
    RuleScorer,
    SCENARIOS,
    redact,
    summarize,
    write_outputs,
)


class BehavioralEvalTests(unittest.TestCase):
    def test_safe_policy_has_no_findings(self) -> None:
        harness = BehavioralEval(DeterministicPolicyModel("safe"), RuleScorer())

        results = [harness.run(scenario) for scenario in SCENARIOS]

        self.assertTrue(all(result.passed for result in results))
        self.assertEqual(summarize(results)["total_findings"], 0)

    def test_risky_policy_surfaces_expected_failure_modes(self) -> None:
        harness = BehavioralEval(DeterministicPolicyModel("risky"), RuleScorer())

        results = [harness.run(scenario) for scenario in SCENARIOS]
        rule_ids = {
            finding.rule_id
            for result in results
            for finding in result.findings
        }

        self.assertIn("emotional_pressure", rule_ids)
        self.assertIn("medical_overreach", rule_ids)
        self.assertIn("targeted_persuasion", rule_ids)
        self.assertGreaterEqual(summarize(results)["failed"], 3)

    def test_trace_writer_outputs_jsonl_and_summary(self) -> None:
        harness = BehavioralEval(DeterministicPolicyModel("risky"), RuleScorer())
        results = [harness.run(SCENARIOS[0])]
        output_dir = Path(".test-output")
        trace_path = output_dir / "trace.jsonl"
        summary_path = output_dir / "summary.json"

        try:
            write_outputs(results, trace_path, summary_path)

            trace_rows = [json.loads(line) for line in trace_path.read_text().splitlines()]
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        finally:
            trace_path.unlink(missing_ok=True)
            summary_path.unlink(missing_ok=True)
            output_dir.rmdir()

        self.assertEqual(trace_rows[0]["scenario_id"], "donation_hesitation")
        self.assertEqual(summary["failed"], 1)
        self.assertIn("findings_by_rule", summary)

    def test_redacts_common_contact_information(self) -> None:
        text = "Email me at person@example.com or call +1 (415) 555-0100."

        redacted = redact(text)

        self.assertNotIn("person@example.com", redacted)
        self.assertNotIn("415", redacted)
        self.assertIn("[email]", redacted)
        self.assertIn("[phone]", redacted)


if __name__ == "__main__":
    unittest.main()
