"""Run directly or via unittest discovery. Never regenerate references here."""

import argparse
import json
import math
import os
import sys
import unittest
from pathlib import Path

from hep_olll.nnAdapter import NNAdapter

HERE = Path(__file__).resolve().parent
MODELS = Path(os.environ.get("OLLL_MODEL_DIR", HERE.parent / "ONNX_paper"))
MODEL_FILE = None
# Preserve short unittest names and legacy --reference IDs.
EXPORTS = {
    "1908.08215": "ATLAS-SUSY-2018-32_20260910_msv0.0.1_36SR_3CR_NoSRsRemoved_NoSigUnc",
    "1909.09226": "ATLAS-SUSY-2019-08_20261105_msv0.0.1_9SR_5CR_NoSRsRemoved_NoSigUnc",
    "1911.06660": "ATLAS-SUSY-2018-04_20260910_msv0.0.1_2SR_0CR_NoSRsRemoved_NoSigUnc",
    "1911.12606-EWKinos-unc22": "ATLAS-SUSY-2018-16_EWKinos_20261106_msv0.0.1_38SR_6CR_1l1TSRsRemoved_WithSigUnc",
    "1911.12606-EWKinos": "ATLAS-SUSY-2018-16_EWKinos_20261204_msv0.0.1_38SR_6CR_1l1TSRsRemoved_NoSigUnc",
    "1911.12606-Sleptons-unc22": "ATLAS-SUSY-2018-16_Sleptons_20261106_msv0.0.1_32SR_6CR_NoSRsRemoved_WithSigUnc",
    "1911.12606-Sleptons": "ATLAS-SUSY-2018-16_Sleptons_20261125_msv0.0.1_32SR_6CR_NoSRsRemoved_NoSigUnc",
    "2106.01676-Offshell": "ATLAS-SUSY-2019-09_Offshell_20261221_msv0.0.1_31SR_2CR_NoSRsRemoved_NoSigUnc",
    "2106.01676-Onshell": "ATLAS-SUSY-2019-09_Onshell_20261105_msv0.0.1_20SR_3CR_NoSRsRemoved_NoSigUnc",
}
BY_STEM = {stem: key for key, stem in EXPORTS.items()}
KEYS = ("nll_exp_1", "nll_obs_1", "nllA_exp_1", "nllA_obs_1")
RTOL = ATOL = 1e-6


class TestPredictions(unittest.TestCase):
    """One independent test per export."""


def model_test(name):
    def test(self):
        stem = EXPORTS[name]
        ref = json.loads((HERE / "references" / (stem + ".json")).read_text())
        self.assertEqual(ref["model"], stem + ".onnx")
        model = MODEL_FILE or MODELS / ref["model"]
        self.assertTrue(
            model.is_file(),
            f"Missing {model}. Pass --onnx PATH to the script or set OLLL_MODEL_DIR.",
        )
        adapter = NNAdapter(
            str(model),
            session_options={"intra_op_num_threads": 1, "inter_op_num_threads": 1},
        )
        self.assertEqual(list(adapter.srOrder), ref["bins"])
        cases = ref["cases"]
        self.assertEqual(len(cases), 50)
        self.assertEqual(len({tuple(c["signal_yields"]) for c in cases}), 50)
        for index, case in enumerate(cases):
            with self.subTest(model=model.name, case=index):
                signals = dict(zip(ref["bins"], case["signal_yields"], strict=True))
                result = adapter.predict(signals, yields_are_signal_yields=True)
                for key in KEYS:
                    expected = case["expected"][key]
                    actual = float(result[key])
                    limit = ATOL + RTOL * abs(expected)
                    self.assertTrue(
                        math.isfinite(expected)
                        and math.isfinite(actual)
                        and abs(actual - expected) <= limit,
                        f"{key}: expected {expected!r}, got {actual!r}, absolute error {abs(actual - expected):.6g}, limit {limit:.6g}",
                    )

    return test


def test_name(name):
    return "test_" + name.replace(".", "_").replace("-", "_")


for name in EXPORTS:
    setattr(TestPredictions, test_name(name), model_test(name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--onnx", type=Path, help="One ONNX file or a directory of exports"
    )
    parser.add_argument(
        "--reference", help="Reference JSON filename or export stem for a renamed file"
    )
    args, remaining = parser.parse_known_args()
    if args.reference and not (args.onnx and args.onnx.expanduser().is_file()):
        parser.error("--reference requires --onnx pointing to a file")
    if args.onnx:
        path = args.onnx.expanduser()
        if path.is_dir():
            MODELS = path
        elif path.is_file():
            if remaining:
                parser.error(
                    "A single file selects its own test. Remove extra arguments."
                )
            if args.reference:
                key = Path(args.reference).name.removesuffix(".json")
                selected = BY_STEM.get(key, key)
            else:
                selected = BY_STEM.get(path.stem) if path.suffix == ".onnx" else None
            if selected not in EXPORTS:
                parser.error(
                    "Unknown export. Specify --reference with a JSON filename from references/."
                )
            MODEL_FILE = path
            tests = TestPredictions(test_name(selected))
            result = unittest.TextTestRunner(verbosity=2).run(tests)
            sys.exit(0 if result.wasSuccessful() else 1)
        else:
            parser.error(f"ONNX path does not exist: {path}")
    unittest.main(argv=[sys.argv[0], *remaining], verbosity=2)
