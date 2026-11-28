import json
import unittest
from unittest.mock import patch
from agentic_ad.providers import OllamaProvider

class ProviderTests(unittest.TestCase):
    def test_truncated_json_gets_one_bounded_retry(self):
        good = {"summary": "ok", "evidence_ids": [], "concerns": [], "request_review": False}
        with patch("agentic_ad.providers.post", side_effect=[
            {"message": {"content": '{"summary":"truncated'}, "done_reason": "length"},
            {"message": {"content": json.dumps(good)}, "done_reason": "stop"}
        ]) as mocked:
            report, usage = OllamaProvider().report("lead", {"evidence": []})
        self.assertEqual(report, good)
        self.assertEqual(mocked.call_count, 2)
        self.assertEqual(len(usage["attempts"]), 2)

    def test_second_invalid_response_raises(self):
        with patch("agentic_ad.providers.post", return_value={"message": {"content": "{"}}) as mocked:
            with self.assertRaises(json.JSONDecodeError): OllamaProvider().report("lead", {"evidence": []})
        self.assertEqual(mocked.call_count, 2)
