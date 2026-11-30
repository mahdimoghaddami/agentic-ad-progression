import unittest

from agentic_ad.contracts import Event
from agentic_ad.predictors import NumericBranch
from agentic_ad.study import matching_snapshots


def observed(day, evidence_id, modality, values, kind="assessment"):
    return Event("participant", evidence_id, day, day, modality, kind, values, "synthetic")


class MatchedScheduleTests(unittest.TestCase):
    def test_both_models_share_last_day_and_target_batch_stays_hidden(self):
        events = [
            observed("2020-01-01", "dx0", "clinical", {"diagnosis": "CN"}, "diagnosis"),
            observed("2020-01-01", "mmse0", "clinical", {"score": 29}),
            observed("2020-01-02", "dti", "dti", {"fa": .4}),
            observed("2020-01-02", "smri", "smri", {"volume": 25}),
            observed("2020-01-03", "fc", "fc", {"connectivity": .5}),
            observed("2020-01-04", "dx1", "clinical", {"diagnosis": "MCI"}, "diagnosis"),
            observed("2020-01-04", "mmse1", "clinical", {"score": 12}),
        ]
        models = {"clinical": [NumericBranch("clinical")],
                  "full": [NumericBranch(m) for m in ("clinical", "dti", "smri", "fc")]}
        (episode, snapshots), = list(matching_snapshots(reversed(events), models))
        self.assertEqual((episode.forecast_day, episode.outcome_day, episode.prior, episode.outcome),
                         ("2020-01-03", "2020-01-04", "CN", "MCI"))
        self.assertEqual(snapshots["clinical"]["clinical.score"], 29)
        self.assertEqual(snapshots["clinical"]["clinical.score.age_days"], 2)
        self.assertEqual(snapshots["full"]["clinical.score.age_days"], 2)
        self.assertEqual(snapshots["full"]["fc.connectivity"], .5)
        self.assertNotIn("fc.connectivity", snapshots["clinical"])
        self.assertEqual(list(matching_snapshots(events[:4] + events[5:], {})), [])

    def test_future_imaging_cannot_establish_eligibility(self):
        events = [
            observed("2020-01-01", "dx0", "clinical", {"diagnosis": "CN"}, "diagnosis"),
            observed("2020-01-01", "mmse0", "clinical", {"score": 29}),
            observed("2020-01-02", "dti", "dti", {"fa": .4}),
            observed("2020-01-02", "smri", "smri", {"volume": 25}),
            observed("2020-01-03", "fc", "fc", {"connectivity": .5}),
            observed("2020-01-03", "dx1", "clinical", {"diagnosis": "MCI"}, "diagnosis"),
        ]
        self.assertEqual(list(matching_snapshots(events, {})), [])
