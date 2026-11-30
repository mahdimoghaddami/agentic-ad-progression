import tempfile
import unittest
from pathlib import Path

from agentic_ad.contracts import Event
from agentic_ad.predictors import GroupedBranch
from agentic_ad.study import matching_snapshots, participant_split, select_agent_subset
from agentic_ad.transformer import build_episode_sequences, train_and_evaluate_transformer


def _synthetic_timeline(pid, dx_seq, base_mmse, step_delta):
    events = []
    dates = ["2020-01-01", "2021-01-01", "2022-01-01"]
    for idx, (day, dx) in enumerate(zip(dates, dx_seq)):
        events.append(Event(pid, f"dx{idx}", day, day, "clinical", "diagnosis", {"diagnosis": dx}, "test"))
        events.append(Event(pid, f"mmse{idx}", day, day, "clinical", "assessment", {"MMSE.MMSCORE": float(base_mmse + idx * step_delta)}, "test"))
        events.append(Event(pid, f"smri{idx}", day, day, "smri", "derived_smri", {
            "global.eTIV": 1500000.0,
            "global.Left-Hippocampus_Volume_mm3": float(3500 - idx * (200 if step_delta < 0 else 10)),
            "global.Right-Hippocampus_Volume_mm3": float(3500 - idx * (200 if step_delta < 0 else 10)),
            "global.lh_MeanThickness": float(2.5 - idx * 0.05),
            "global.rh_MeanThickness": float(2.5 - idx * 0.05),
        }, "test"))
        events.append(Event(pid, f"dti{idx}", day, day, "dti", "derived_dti", {
            f"roi.{r:03d}.FA": float(0.44 - idx * (0.03 if step_delta < 0 else 0.0)) for r in range(1, 117)
        }, "test"))
        events.append(Event(pid, f"fc{idx}", day, day, "fc", "derived_fc", {
            "pearson_fc.mean": 0.25, "qc.valid_regions": 214, "qc.total_regions": 214,
            "qc.mean_fd": 0.1, "qc.pct_fd_gt_0_5mm": 2.0,
        }, "test"))
    return events


class TransformerTests(unittest.TestCase):
    def test_sequence_causality_and_fit(self):
        events = []
        for i in range(30):
            pid = f"p{i:02d}"
            if i % 3 == 0:
                events.extend(_synthetic_timeline(pid, ("CN", "CN", "CN"), 29, 0))
            elif i % 3 == 1:
                events.extend(_synthetic_timeline(pid, ("CN", "MCI", "MCI"), 27, -2))
            else:
                events.extend(_synthetic_timeline(pid, ("MCI", "AD", "AD"), 22, -3))

        branches = [GroupedBranch(m) for m in ("clinical", "dti", "fc", "smri")]
        episodes = [ep for ep, _ in matching_snapshots(events, {})]
        split = participant_split(episodes, seed=77)
        seqs = build_episode_sequences(events, episodes, branches)
        for ep in episodes:
            seq = seqs[(ep.patient, ep.forecast_day, ep.outcome_day)]
            self.assertTrue(all(step["day"] <= ep.forecast_day for step in seq))
            self.assertTrue(all(step["day"] < ep.outcome_day for step in seq))

        # Imaging-only intermediate days must not create extra steps in clinical-only sequences.
        clin_events = list(events) + [
            Event("p00", "smri_extra", "2020-06-15", "2020-06-15", "smri", "derived_smri", {"global.eTIV": 1500000.0}, "test")
        ]
        clin_seqs = build_episode_sequences(clin_events, [ep for ep in episodes if ep.patient == "p00"], [GroupedBranch("clinical")])
        for seq in clin_seqs.values():
            self.assertFalse(any(step["day"] == "2020-06-15" for step in seq))

        out = train_and_evaluate_transformer(episodes, seqs, split, ("clinical", "dti", "fc", "smri"), epochs=10, seed=77)
        self.assertEqual(len(out["test_probabilities"]), len(out["test_episodes"]))
        for p in out["test_probabilities"]:
            self.assertAlmostEqual(sum(p), 1.0, places=5)

    def test_select_agent_subset_stratified_and_disjoint(self):
        events = []
        for i in range(30):
            pid = f"p{i:02d}"
            if i % 3 == 0:
                events.extend(_synthetic_timeline(pid, ("CN", "CN", "CN"), 29, 0))
            elif i % 3 == 1:
                events.extend(_synthetic_timeline(pid, ("CN", "MCI", "MCI"), 27, -2))
            else:
                events.extend(_synthetic_timeline(pid, ("MCI", "AD", "AD"), 22, -3))
        episodes = [ep for ep, _ in matching_snapshots(events, {})]
        split = participant_split(episodes, seed=77)
        subset = select_agent_subset(events, episodes, split, n_prog=2, n_nonprog=2, seed=77)
        self.assertEqual(len(subset), 4)
        self.assertTrue(set(subset) <= set(split["test"]))


if __name__ == "__main__":
    unittest.main()
