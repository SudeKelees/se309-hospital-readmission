import tempfile
import unittest
from pathlib import Path
from src.preprocessing import prepare, split_inputs


class PreparationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / "data.csv"
        self.mapping = Path(tmp.name) / "mapping.csv"
        self.mapping.write_text("admission_type_id,description\n1,Expired\n"
                                "discharge_disposition_id,description\n1,Home\n"
                                "11,Expired\n13,Hospice home\n14,Hospice facility\n"
                                "19,Expired A\n20,Expired B\n21,Expired C\n"
                                "admission_source_id,description\n2,Expired\n")
        self.rows = ("encounter_id,patient_nbr,discharge_disposition_id,readmitted,A1Cresult,max_glu_serum,diag_1\n"
                     "1,42,1,<30,None,None,001\n2,42,1,>30,Norm,?,?\n3,7,1,NO,?,Norm,250.00\n")
        self.data.write_text(self.rows)

    def test_cohort(self):
        self.data.write_text(self.rows + "".join(
            f"{i},8,{i},NO,None,None,250\n" for i in (11,13,14,19,20,21)))
        df, audit = prepare(self.data, self.mapping)
        self.assertEqual(audit["excluded"], 6)
        self.assertEqual(audit["patients"], 2)
        self.assertEqual(df.target.tolist(), [1,0,0])
        self.assertEqual(df.diag_1.iloc[0], "001")
        self.assertEqual(df.A1Cresult.iloc[0], "Not_Measured")
        self.assertEqual(df.max_glu_serum.iloc[0], "Not_Measured")
        self.assertEqual(audit["missing"]["max_glu_serum"], 1)
        X, y, groups = split_inputs(df)
        self.assertFalse(set(X) & {"target","readmitted","encounter_id","patient_nbr"})
        self.assertEqual(groups.tolist(), [42,42,7])

    def test_mapping_change(self):
        self.mapping.write_text(self.mapping.read_text().replace("11,Expired", "11,Home"))
        with self.assertRaisesRegex(ValueError, "mapping"):
            prepare(self.data, self.mapping)

    def test_duplicate(self):
        self.data.write_text(self.rows + self.rows.splitlines()[1])
        with self.assertRaisesRegex(ValueError, "Repeated"):
            prepare(self.data, self.mapping)

    def test_label(self):
        self.data.write_text(self.rows.replace("<30", "unknown"))
        with self.assertRaisesRegex(ValueError, "label"):
            prepare(self.data, self.mapping)
