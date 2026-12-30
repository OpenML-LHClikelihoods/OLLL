# Open library of learned likelihoods from LHC experiments

The release of full statistical models from LHC analyses is a major milestone in the
LHC’s legacy. They encapsulate the full information of an analysis, including the likeli-
hood given data. Thus, full releases enable collider phenomenology to be performed at full
statistical precision. However, this comes with a significant enlargement of computational
costs. For most reinterpretation processes, we are interested in the profiled likelihood,
which is slow to extract from the statistical model, particularly for analyses with mul-
tiple signal regions. To mitigate this, we present OLLL, an Open Library of Learned
Likelihoods from LHC experiments. OLLL is composed of profiled likelihood functions
modelled with Neural Networks (NNs). We show, through five examples of increasing
complexity, that such functions can be well described with simple NNs, published in the
ONNX format, and easily used by different reinterpretation tools without compromising
statistical precision.

## Example usage (taken from ATLAS-SUSY-2018-04):

```python
from nnAdapter import NNAdapter
# currently, download is not automatic
onnxFile = "ATLAS-SUSY-2018-04_V1_20260910.onnx"

adapter = NNAdapter ( onnxFile, session_options = {} )

bkg_yields = adapter.onnxMeta["bkg_yields"]
ret = adapter.predict ( bkg_yields, yields_are_signal_yields = False )
print ( "predicting for total yields:" )
print ( "\n".join( f"{key:10s}: {value:.1f}" for key,value in ret.items()) )

sig_yields = { k: 0. for k in bkg_yields }
ret = adapter.predict ( sig_yields, yields_are_signal_yields = True )

print ( )
print ( f"predicting for signal yields:" )
print ( "\n".join( f"{key:10s}: {value:.1f}" for key,value in ret.items()) )
print ( )
```

This produces as output:

```
predicting for total yields:
nll_exp_0 : 99.0
nll_exp_1 : 99.0
nll_obs_0 : 99.6
nll_obs_1 : 99.6
nllA_exp_0: 99.0
nllA_exp_1: 99.0
nllA_obs_0: 99.1
nllA_obs_1: 99.1
nll_obs_max: 99.3
sigma_exp : 0.0
sigma_obs : 0.0
sigma_expA: 0.0
sigma_obsA: 0.0

predicting for signal yields:
nll_exp_0 : 99.0
nll_exp_1 : 99.0
nll_obs_0 : 99.6
nll_obs_1 : 99.6
nllA_exp_0: 99.0
nllA_exp_1: 99.0
nllA_obs_0: 99.1
nllA_obs_1: 99.1
nll_obs_max: 99.3
sigma_exp : 0.0
sigma_obs : 0.0
sigma_expA: 0.0
sigma_obsA: 0.0
```

The NNAdapter can also be installed via

```
pip install hep_olll
```

## Shared regression tests

With the OLLL editable installation active, run the suite from either
repository. It uses synthetic ONNX graphs and requires no training data.

```bash
python -m unittest discover -s hep_olll.tests -v
```

The tests live in `OLLL/hep_olll/tests/`. To run only the metadata checks,
use `python -m unittest hep_olll.tests.test_metadata -v`.

## Validate predictions for the paper models

From the OLLL repository root, pass a directory containing all nine exports
or the path to one ONNX file.

```bash
python OLLL_prediction_validation/test_predictions.py --onnx /path/to/models
python OLLL_prediction_validation/test_predictions.py --onnx /path/to/renamed-stau.onnx --reference ATLAS-SUSY-2018-04_20260910_msv0.0.1_2SR_0CR_NoSRsRemoved_NoSigUnc.json
```

Each test checks four NLLs for 50 signal yield vectors. See the
[prediction validation guide](OLLL_prediction_validation/README.md)
for filename matching, example inputs and numerical tolerances.
