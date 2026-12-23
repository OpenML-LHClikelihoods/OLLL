"""Known numerical results for the transforms used in ONNX inference."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from hep_olll.nnPreprocessing import (
    postprocess_nLLs,
    postprocess_nLLs_errors,
    preprocess_features,
)


class PreprocessingTests(unittest.TestCase):
    def test_single_and_batch_features(self):
        raw = np.array([[-3., 0., 1.], [0., 2., -1.]])
        original = raw.copy()
        pipeline = {"fvs_standardized": ["log_w_negatives", "standardization"]}
        mean = np.array([1., 0., -1.])
        std = np.array([2., 1., 3.])
        expected = (np.array([[-np.log(4), 0, np.log(2)],
                              [0, np.log(3), -np.log(2)]]) - mean) / std
        batch, _, _ = preprocess_features(raw, pipeline, mean, std)
        assert_allclose(batch, expected)
        for row, target in zip(raw, expected):
            single, _, _ = preprocess_features(row, pipeline, mean, std)
            assert_allclose(single, target)
        np.testing.assert_array_equal(raw, original)

    def test_reverse_transform_order(self):
        mean = np.array([1., 2., 3., 4.])
        std = np.array([2., 3., 4., 5.])
        scaled = (np.array([-np.log(4), 0., np.log(2), np.log(5)]) - mean) / std
        result = postprocess_nLLs(scaled, mean, std, ["log_w_negatives", "standardization"])
        assert_allclose(result, [-3., 0., 1., 4.], atol=1e-12)

    def test_distinct_per_output_transforms(self):
        spec = {"per_output": [["asinh"], ["log"], ["standardization"], []],
                "asinh_scale": 2.0}
        scaled = np.array([np.arcsinh(-3.), np.log(4.), 2., 7.])
        result = postprocess_nLLs(scaled, np.ones(4), np.full(4, 3.), spec)
        assert_allclose(result, [-6., 4., 7., 7.])

    def test_error_propagation_matches_analytic_derivative(self):
        scaled = np.array([-1., -0.5, 0.5, 1.])
        errors = np.array([0.1, 0.2, 0.3, 0.4])
        std = np.array([2., 1., 1., 2.])
        result = postprocess_nLLs_errors(
            errors, scaled, np.zeros(4), std, ["log_w_negatives", "standardization"]
        )
        assert_allclose(result, errors * std * np.exp(np.abs(scaled * std)), rtol=1e-7)

    def test_unknown_transform_is_rejected(self):
        with self.assertRaises(ValueError):
            preprocess_features(np.ones(2), {"fvs_standardized": ["unknown"]})
