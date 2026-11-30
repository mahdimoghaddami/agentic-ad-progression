import unittest

from agentic_ad.contracts import normalize_report, report_schema
from agentic_ad.study_agents import FINDINGS, REVIEW_DAY, findings_score, synthetic_cases
from agentic_ad.tools import DtiQuality, FcSummary, ToolContext


class AgentStudyTests(unittest.TestCase):
    def test_case_groups_and_reference_findings_precede_the_outcome(self):
        cases = synthetic_cases()
        self.assertEqual(len(cases), 16)
        self.assertEqual(sum(case["review"] for case in cases), 8)
        for group in ("stable", "decline", "quality", "discordant"):
            self.assertEqual(sum(case["group"] == group for case in cases), 4)
        for case in cases:
            revealed = {e.evidence_id for e in case["events"] if e.available_at <= REVIEW_DAY}
            for finding in case["findings"].values():
                self.assertTrue(set(finding["evidence_ids"]) <= revealed)
            self.assertNotIn("DXSUM:outcome", revealed)

    def test_correct_value_with_wrong_evidence_does_not_score(self):
        expected = {"mmse_change": {"value": -4, "evidence_ids": ["before", "after"]}}
        claim = {"key": "mmse_change", "value": -4, "evidence_ids": ["after"]}
        self.assertEqual(findings_score([claim], expected), {"correct": 0, "reported": 1, "expected": 1})
        claim["evidence_ids"].append("before")
        self.assertEqual(findings_score([claim], expected), {"correct": 1, "reported": 1, "expected": 1})

    def test_only_planted_quality_cases_trip_imaging_qc(self):
        for case in synthetic_cases():
            history = [e for e in case["events"] if e.available_at <= REVIEW_DAY]
            dti = DtiQuality().run(history, case["case"], REVIEW_DAY, ToolContext())
            fc = FcSummary().run(history, case["case"], REVIEW_DAY, ToolContext())
            self.assertEqual(dti["regions_complete"], 116)
            self.assertEqual(dti["request_review"], case["group"] == "quality")
            self.assertFalse(fc["request_review"])
            self.assertFalse(any("Missing QC fields" in warning for warning in fc["warnings"]))

    def test_optional_findings_schema_and_cutoff_check(self):
        self.assertNotIn("findings", report_schema()["properties"])
        self.assertIn("findings", report_schema(findings=FINDINGS)["properties"])
        claim = {"key": "mmse_latest", "value": 27, "evidence_ids": ["current"]}
        report = {"summary": "Report", "evidence_ids": [], "concerns": [], "request_review": False, "findings": [claim]}
        self.assertEqual(normalize_report(report, {"current"}, findings=FINDINGS)["findings"], [claim])
        with self.assertRaisesRegex(ValueError, "future evidence"):
            normalize_report(report, set(), findings=FINDINGS)
        with self.assertRaisesRegex(ValueError, "Invalid structured finding"):
            normalize_report({**report, "findings": [claim, claim]}, {"current"}, findings=FINDINGS)
