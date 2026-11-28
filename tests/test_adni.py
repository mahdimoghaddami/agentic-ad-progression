import tempfile
from pathlib import Path
import unittest
from agentic_ad.adni import import_clinical, TABLES
from agentic_ad.contracts import read_events

class ImportTests(unittest.TestCase):
    def test_dementia_does_not_automatically_mean_ad(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root/"DXSUM_test.csv"
            path.write_text("PTID,EXAMDATE,DIAGNOSIS,DXDDUE,PHASE\np,2020-01-01,3,2,ADNI3\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                import_clinical(root, root/"bad.jsonl", tables={"DXSUM": TABLES["DXSUM"]})
            self.assertFalse((root/"bad.jsonl").exists())
            path.write_text("PTID,EXAMDATE,DIAGNOSIS,DXDDUE,PHASE\np,2020-01-01,3,1,ADNI3\n", encoding="utf-8")
            import_clinical(root, root/"good.jsonl", tables={"DXSUM": TABLES["DXSUM"]})
            self.assertEqual(read_events(root/"good.jsonl")[0].values, {"diagnosis": "AD"})

    def test_no_converter_or_target_interval_import(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/"MMSE_test.csv").write_text(
                "PTID,VISDATE,MMSCORE,converter,target_interval\np,2020-01-01,27,1,365\n", encoding="utf-8")
            import_clinical(root, root/"events.jsonl", tables={"MMSE": TABLES["MMSE"]})
            self.assertEqual(read_events(root/"events.jsonl")[0].values, {"MMSE.MMSCORE": 27.0})
