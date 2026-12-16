# Proposed System – iLTM
**Contributor:** Rukonuzzaman Rukon

The Integrated Large Tabular Model (iLTM) is a pretrained tabular foundation model. In this project, it is applied to predict students’ self-reported social-media-addiction score from the encoded tabular features. Unlike a model trained entirely from scratch for this dataset, iLTM uses a pretrained checkpoint and is evaluated on the project's train/test split.

The repository implements iLTM in `scripts/05_iltm_xgboost.py`. The implementation uses `iLTMRegressor` with the `xgbrconcat` checkpoint and selects CUDA when available, otherwise CPU. It evaluates three configurations:

1. **Project-encoded features:** iLTM is fitted on the encoded training features and evaluated on the encoded test features.
2. **Without Country:** the Country feature is removed to examine how the model's result changes without that feature.
3. **iLTM's own preprocessing:** the model is fitted on the raw columns with categorical feature indices and `realmlp_td_s_v0` preprocessing.

For each configuration, the script calculates regression metrics, records the results and saves test predictions. The model is optional in the repository: install the `iltm` package to run it. If the package is unavailable, the script skips the iLTM experiments while continuing with the other parts of the script.

In the final report, the iLTM pretrained model achieved **R² = 0.9730, MAE = 0.1796 and MSE = 0.0675** on the held-out test set. These values are the results reported in the project's existing report; they should not be described as a newly reproduced run unless the experiment is rerun.

## Reproducing the experiment

From the repository root:

```bash
pip install iltm
python scripts/01_preprocess.py
python scripts/05_iltm_xgboost.py
```

The repository's `requirements.txt` lists `iltm` as optional, so installing it separately is necessary.

**Implementation note:** The code for iLTM already exists in `scripts/05_iltm_xgboost.py`; this file documents the existing implementation and report contribution rather than adding a duplicate model implementation.
