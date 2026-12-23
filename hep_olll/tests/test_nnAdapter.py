"""Exercise NNAdapter with a deterministic, in-memory ONNX model."""

import json
import unittest
from importlib.resources import files

from onnx import TensorProto, helper

from hep_olll.nnAdapter import NNAdapter


def make_model(loss, width):
    # Gather selected inputs as deltas, then (for eight outputs) as sigmas.
    indices = [0, 1, 2, 0, 2, 1, 0, 2][:width]
    graph = helper.make_graph(
        [helper.make_node("Gather", ["features", "indices"], ["output"], axis=1)],
        "adapter_test",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [None, 3])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [None, width])],
        [helper.make_tensor("indices", TensorProto.INT64, [width], indices)],
    )
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 13)])
    template = files("hep_olll") / "olll_schema_v0.1_template.json"
    data = json.loads(template.read_text())
    data["model_parameters"]["loss"] = loss
    data["run_config"] = {
        "training": {"loss": loss},
        "data": {"trafos": {"fvs_standardized": ["standardization"]},
                 "nLL_trafos": ["standardization"]},
    }
    data["preprocessing"] = {"features_pipeline": ["standardization"],
                             "nLLs_pipeline": ["standardization"]}
    data["x_min"], data["x_max"] = [0.] * 3, [200.] * 3
    data["standardization"] = {
        "features_mean": [[0., 0., 0.]], "features_std": [[1., 2., 3.]],
        "nLLs_mean": [[0.] * 4], "nLLs_std": [[1., 2., 3., 4.]],
    }
    for key, baseline in zip(("nLL_exp", "nLL_obs", "nLLA_exp", "nLLA_obs"), (10., 20., 30., 40.)):
        data[key + "_mu0"] = baseline
    helper.set_model_props(model, {
        k: v if isinstance(v, str) else json.dumps(v) for k, v in data.items()
    })
    return model.SerializeToString()


class AdapterTests(unittest.TestCase):
    # Reverse insertion order to check that the adapter follows metadata bin order.
    totals = {"EXAMPLE_VR-0": 9., "EXAMPLE_CR-0": 4., "EXAMPLE_SR-0": 1.}

    def test_mse_reconstructs_likelihoods_without_sigmas(self):
        adapter = NNAdapter(make_model("MSE", 4))
        result = adapter.predict(self.totals, yields_are_signal_yields=False)
        for name, expected in zip(("nll_exp", "nll_obs", "nllA_exp", "nllA_obs"),
                                  (11., 24., 39., 44.)):
            self.assertAlmostEqual(result[name + "_1"], expected)
        self.assertFalse(any(k.startswith("sigma_") for k in result))

    def test_heterosc_returns_rescaled_uncertainties(self):
        adapter = NNAdapter(make_model("HETEROSC", 8))
        result = adapter.predict(self.totals, yields_are_signal_yields=False)
        for key, expected in zip(("sigma_exp", "sigma_obs", "sigma_expA", "sigma_obsA"),
                                 (3., 4., 3., 12.)):
            self.assertAlmostEqual(result[key], expected)

    def test_signal_yields_include_background(self):
        adapter = NNAdapter(make_model("MSE", 4))
        signals = {"EXAMPLE_SR-0": 0.8, "EXAMPLE_CR-0": 1., "EXAMPLE_VR-0": 1.}
        totals = {"EXAMPLE_SR-0": 5., "EXAMPLE_CR-0": 116., "EXAMPLE_VR-0": 48.}
        self.assertEqual(adapter.predict(signals),
                         adapter.predict(totals, yields_are_signal_yields=False))

    def test_incompatible_graph_rejected_at_load_time(self):
        with self.assertRaisesRegex(ValueError, "GRAPH_DIM"):
            NNAdapter(make_model("MSE", 8))
