"""Fixed cases and deterministic scoring for the Project 2 agent comparison."""
from math import isclose

from .contracts import Event


FINDINGS = {
    "mmse_latest": "The most recent recorded MMSE total in points. Cite that MMSE record.",
    "mmse_change": "Latest minus previous MMSE total in points, with sign. Cite both MMSE records.",
    "faq_latest": "The most recent recorded FAQ total in points. Cite that FAQ record.",
}
REVIEW_DAY = "2020-06-01"


def synthetic_cases():
    """Return 16 fixed trajectories; expected values are never given to agents."""
    cases = []
    for number in range(1, 5):
        for group in ("decline", "stable", "quality", "discordant"):
            patient = f"synthetic-{group}-{number}"
            date0, date1, date2 = "2020-01-01", REVIEW_DAY, "2020-09-01"
            events = []

            def add(day, key, modality, values, kind="assessment"):
                events.append(Event(patient, key, day, day, modality, kind, values, "synthetic-project2"))

            baseline = 30 - number
            delta = {"stable": number % 2, "decline": -3 - number, "quality": -1, "discordant": -4 - number}[group]
            latest = baseline + delta
            faq_baseline = 8 + number if group == "discordant" else number
            faq = {"stable": faq_baseline, "decline": faq_baseline + 5,
                   "quality": faq_baseline, "discordant": faq_baseline - 5}[group]
            add(date0, "DXSUM:baseline", "clinical", {"diagnosis": "CN"}, "diagnosis")
            add(date0, "MMSE:baseline", "clinical", {"MMSE.MMSCORE": baseline})
            add(date0, "FAQ:baseline", "clinical", {"FAQ.FAQTOTAL": faq_baseline})
            add(date0, "DTI:baseline", "dti", {"roi.001.FA": .43, "qc.tract_available": 1}, "derived_dti")
            add(date0, "sMRI:baseline", "smri", {"global.eTIV": 1500000, "global.lh_MeanThickness": 2.5}, "derived_smri")
            add(date0, "FC:baseline", "fc", {"global.pearson_mean_abs": .3, "qc.mean_fd": .12, "qc.valid_roi_fraction": .99}, "derived_fc")

            missing_mmse = group == "quality" and number % 2 == 0
            if not missing_mmse:
                add(date1, "MMSE:followup", "clinical", {"MMSE.MMSCORE": latest})
            add(date1, "FAQ:followup", "clinical", {"FAQ.FAQTOTAL": faq})
            dti = {"roi.001.FA": .39 if group == "decline" else .43, "qc.tract_available": int(group != "quality")}
            add(date1, "DTI:followup", "dti", dti, "derived_dti")
            thickness = {"stable": 2.5, "decline": 2.36, "quality": 2.5, "discordant": 2.62}[group]
            add(date1, "sMRI:followup", "smri", {"global.eTIV": 1500000, "global.lh_MeanThickness": thickness}, "derived_smri")
            add(date2, "DXSUM:outcome", "clinical", {"diagnosis": "MCI" if group == "decline" else "CN"}, "diagnosis")
            truth = {
                "mmse_latest": {"value": baseline if missing_mmse else latest,
                                "evidence_ids": ["MMSE:baseline" if missing_mmse else "MMSE:followup"]},
                "faq_latest": {"value": faq, "evidence_ids": ["FAQ:followup"]},
            }
            if not missing_mmse:
                truth["mmse_change"] = {"value": delta, "evidence_ids": ["MMSE:baseline", "MMSE:followup"]}
            cases.append({"case": patient, "group": group, "day": date1, "events": events, "findings": truth,
                          "review": group in ("quality", "discordant")})
    return cases


def findings_score(claims, expected):
    correct = 0
    for item in claims:
        truth = expected.get(item["key"])
        if (truth is not None and isclose(item["value"], truth["value"], abs_tol=1e-8)
                and set(item["evidence_ids"]) == set(truth["evidence_ids"])):
            correct += 1
    return {"correct": correct, "reported": len(claims), "expected": len(expected)}


def synthetic_score(case, forecast):
    """A claim is correct only if both the value and the complete provenance match."""
    return {**findings_score(forecast["lead_report"].get("findings", []), case["findings"]),
            "review": forecast["abstained"], "review_expected": case["review"]}
