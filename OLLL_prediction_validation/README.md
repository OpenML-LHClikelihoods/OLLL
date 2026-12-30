# Check the nine OLLL paper models

Use Python 3.10 or newer with the OLLL adapter installed. If needed, run
`python -m pip install -e /path/to/OLLL` with your local OLLL checkout.
From the directory containing this file, pass a directory for all nine tests
or a single file for one test. Relative paths start at the working directory.

```bash
python test_predictions.py --onnx /path/to/models
python test_predictions.py --onnx /path/to/models/ATLAS-SUSY-2018-04_20260910_msv0.0.1_2SR_0CR_NoSRsRemoved_NoSigUnc.onnx
python test_predictions.py --onnx /path/to/renamed-stau.onnx --reference ATLAS-SUSY-2018-04_20260910_msv0.0.1_2SR_0CR_NoSRsRemoved_NoSigUnc.json
```

Each JSON in `references/` has the same base name as its ONNX export.
For example, `model.onnx` uses `references/model.json`. For renamed files,
pass the original JSON filename or its stem to `--reference`. Short IDs
such as `1911.06660` still work. Directory mode expects the original filenames.
To select just
2018-04 from a directory, append `TestPredictions.test_1911_06660`.

Without `--onnx`, the script and unittest discovery use `OLLL_MODEL_DIR`
if set, falling back to the repository's `ONNX_paper/` directory.
Set `OLLL_MODEL_DIR` for the Python snippet below as well.

Each JSON file has the model filename, ordered bin names and 50 input/output pairs.
To reproduce the first nonzero example directly, run this Python snippet
from the same directory.

```python
import json
from test_predictions import HERE, MODELS, NNAdapter

ref = json.loads((HERE / "references/ATLAS-SUSY-2018-04_20260910_msv0.0.1_2SR_0CR_NoSRsRemoved_NoSigUnc.json").read_text())
case = ref["cases"][1]
signals = dict(zip(ref["bins"], case["signal_yields"], strict=True))
model = NNAdapter(str(MODELS / ref["model"]))
prediction = model.predict(signals, yields_are_signal_yields=True)
for key, expected in case["expected"].items():
    print(key, expected, prediction[key])
```

## What is checked

Each model has one zero vector and 49 distinct synthetic nonnegative vectors.
Control-region signals are zero. The adapter adds backgrounds and uses its
default control-region observations. For reproducibility, each model used
NumPy default_rng(1804). For case i from 0 through 49 we drew one uniform
value in [0.05, 1) per bin in order, multiplied by i/20 and the square root of
one plus the bin background, zeroed control regions and rounded to eight decimals.

References are saved predictions from hep-olll 0.1.2 with ONNX Runtime 1.30.0
on CPU. Tests read these unchanged and check all four central NLLs at μ = 1.
They check inference reproducibility. They do not measure agreement with pyhf
or test uncertainty estimates. No training datasets or pyhf fits are needed.

Each value must be finite and satisfy
`abs(actual - expected) <= 1e-6 + 1e-6 * abs(expected)`.
The relative term allows small float32 rounding differences and the absolute
term covers values near zero. A failure identifies the model, zero-based case,
output key, expected and actual values, error and allowed difference.
Check the export filename, bin order and runtime versions before changing
any reference. A replacement model needs independently reviewed predictions.
