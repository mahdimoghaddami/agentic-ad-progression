import importlib.util
import tempfile
from pathlib import Path
import unittest
from agentic_ad.contracts import Event
from agentic_ad.predictors import train, NumericBranch, SklearnPredictor

@unittest.skipUnless(importlib.util.find_spec("sklearn"), "Requires optional train dependencies")
class TrainingTests(unittest.TestCase):
    def test_train_calibrate_and_predict_three_classes(self):
        events = []
        split = {"train": [], "validation": [], "test": []}
        for i in range(18):
            patient = f"synthetic-{i:03d}"
            split[("train", "validation", "test")[i//6]].append(patient)
            dx = ("CN", "MCI", "AD")[i % 3]
            events.extend([
                Event(patient, "assessment", "2020-01-01", "2020-01-01", "clinical", "assessment", {"score": 30-8*(i%3)}, "synthetic"),
                Event(patient, "outcome", "2021-01-01", "2021-01-01", "clinical", "diagnosis", {"diagnosis": dx}, "synthetic")])
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)/"model.joblib"
            info = train(events, [NumericBranch("clinical")], split, out)
            p = SklearnPredictor(out).predict({"clinical.score": 30, "clinical.score.age_days": 0})
            self.assertEqual(len(p), 3)
            self.assertAlmostEqual(sum(p), 1)
            self.assertEqual(info["counts"], {"train": 6, "validation": 6, "test": 6})
            split["test"].append(split["train"][0])
            with self.assertRaises(ValueError): train(events, [NumericBranch("clinical")], split, Path(temp)/"bad.joblib")
