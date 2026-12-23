"""Regression tests for the public metadata validation and decoding APIs."""

import json
import unittest
from importlib.resources import files

from onnx import StringStringEntryProto

from hep_olll import olllValidator as validator


class MetadataTests(unittest.TestCase):
    def setUp(self):
        self.package = files("hep_olll")
        self.data = json.loads(
            (self.package / "olll_schema_v0.1_template.json").read_text()
        )
        self.report = validator.Report("test")

    def test_shipped_templates_validate(self):
        for extension in ("json", "yaml"):
            with self.subTest(extension=extension):
                path = self.package / f"olll_schema_v0.1_template.{extension}"
                report = validator.Report(str(path))
                data, _ = validator.load_input(path, report)
                validator.validate(data, report)
                self.assertEqual(report.as_dict()["errors"], 0, report.issues)

    def assert_error(self, code):
        validator.validate(self.data, self.report)
        errors = [i["code"] for i in self.report.issues if i["severity"] == "ERROR"]
        self.assertIn(code, errors)

    def test_missing_likelihood_baseline(self):
        del self.data["nLL_exp_mu0"]
        self.assert_error("MISSING_REQUIRED")

    def test_unsupported_version(self):
        self.data["olll_schema_version"] = "unsupported"
        self.assert_error("VERSION")

    def test_zero_standard_deviation(self):
        self.data["standardization"]["nLLs_std"][0][1] = 0
        self.assert_error("STANDARDIZATION")

    def test_conflicting_losses(self):
        self.data["model_parameters"]["loss"] = "MSE"
        self.data["run_config"]["training"] = {"loss": "HETEROSC"}
        self.assert_error("OUTPUT_CONVENTION")

    def test_legacy_yaml_loss_fallback(self):
        entry = StringStringEntryProto(key="run_config", value="training:\n  loss: MSE")
        data = validator.decode_metadata([entry], self.report)
        self.assertEqual(self.report.as_dict()["errors"], 0)
        self.assertEqual(validator.expected_outputs(data), 4)
