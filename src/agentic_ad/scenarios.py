"""Synthetic scenarios for execution checks, never estimates of ADNI performance."""
from .contracts import Event

def scenario(name):
    from .cli import demo_events
    if name == "basic": return demo_events()
    if name == "missing_dti":
        return [e for e in demo_events() if e.modality != "dti"]
    if name != "changing": raise ValueError(name)
    def event(eid, day, modality, kind, values):
        return Event("synthetic-changing", eid, day, day, modality, kind, values, "synthetic")
    return [
        event("dx0", "2020-01-01", "clinical", "diagnosis", {"diagnosis": "CN"}),
        event("mmse0", "2020-01-01", "clinical", "assessment", {"MMSE.MMSCORE": 29}),
        event("dti0", "2020-01-01", "dti", "derived_dti", {"roi.001.FA": .42, "qc.tract_available": 1}),
        event("mmse1", "2020-06-01", "clinical", "assessment", {"MMSE.MMSCORE": 25}),
        event("dti1", "2020-06-01", "dti", "derived_dti", {"roi.001.FA": .38, "qc.tract_available": 0}),
        event("dx1", "2020-12-01", "clinical", "diagnosis", {"diagnosis": "MCI"})]
