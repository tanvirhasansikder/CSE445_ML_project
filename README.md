# Social Media Addiction Prediction Among University Students

📄 **Project report:** [CSE445_Final_Report_Fall2026.pdf](report/CSE445_Final_Report_Fall2026.pdf)

CSE445 (Machine Learning) course project, Department of Electrical and Computer
Engineering, North South University, **Fall 2026**.

We predict a student's **Addicted_Score** (2 to 9) from survey answers about
social media use, sleep, mental health and academics. We compare classical
models and ensembles, XGBoost, the pretrained iLTM, two attention-based networks
(our proposed **StablePFN** and TabSRALinear), and text models (TF-IDF + Logistic
Regression, BiLSTM, DistilBERT, ELECTRA-small) that read each student as a sentence.

## Team

| Name | Student ID |
|---|---|
| Md. Tanvir Hasan Sikder | 2212649042 |
| Aryan Sami | 2231407042 |
| Md. Sabbir Hossain Tamim | 2222037042 |
| Rukonuzzaman Rukon | 2212082042 |

**Faculty:** Dr. Mohammad Shifat-E-Rabbi, Assistant Professor, ECE Department

## Key results

All numbers are from the final report (141-record held-out test set, 70/10/20 split with seed 42).

**Regression (Addicted_Score)**

| Model | R² | MAE | MSE |
|---|---|---|---|
| Random Forest (Base) | **0.9888** | 0.0552 | 0.0279 |
| Blending (DT+RF+GB, Ridge) | 0.9872 | 0.0890 | 0.0322 |
| Random Forest (Tuned) | 0.9868 | 0.0862 | 0.0329 |
| XGBoost | 0.9867 | 0.0615 | 0.0334 |
| Voting (RF+GB+LR) | 0.9856 | 0.1223 | 0.0360 |
| Gradient Boosting (Tuned) | 0.9850 | 0.0720 | 0.0375 |
| iLTM (pretrained) | 0.9730 | 0.1796 | 0.0675 |
| Linear Regression (Base) | 0.9713 | 0.2102 | 0.0718 |
| TabSRALinear | 0.9357 | 0.2966 | 0.1609 |
| StablePFN (proposed, notebook run) | 0.7896 | 0.5117 | 0.5264 |

- **Repeated 5-fold CV** (5 repeats, all 705 records): Random Forest R² = 0.981 ± 0.010,
  Gradient Boosting R² = 0.983 ± 0.007. The two are statistically tied.
- **Binary view** (addicted if score ≥ 6): Random Forest (Base) and Decision Tree (Tuned)
  classified all 141 test records correctly. Under repeated CV, Random Forest F1 = 0.982 ± 0.015.
- **Text models** (Low / Medium / High, macro F1): BiLSTM 0.9937, TF-IDF + LogReg 0.9613,
  DistilBERT 0.8674, ELECTRA-small 0.5475. The small models beat the large transformers.
- **StablePFN** rises from R² ≈ 0.79 to **0.976 ± 0.002** once its checkpoint selection,
  loss and input scaling are corrected (see `scripts/review/stablepfn_ablation.py`).
- **Most important features:** mental health score and conflicts over social media,
  followed by daily usage hours, sleep hours and the effect on academic performance.

See the [report](report/CSE445_Final_Report_Fall2026.pdf) for the full tables,
figures, explainable-AI analysis, ablation studies and limitations.

## Project structure

```
.
├── data/
│   ├── raw/Students-Social-Media-Addiction-1.csv   # original dataset (705 rows)
│   └── processed/                                  # created by 01_preprocess.py (git-ignored)
├── report/
│   └── CSE445_Final_Report_Fall2026.pdf            # final project report
├── notebooks/
│   ├── 01_eda_preprocessing.ipynb                  # plots and data checks
│   └── 02_stablepfn_and_baselines.ipynb            # the full Colab notebook, cleaned for local use
├── src/                                            # reusable code imported by the scripts
│   ├── config.py                                   # paths, seed, split sizes, thresholds
│   ├── preprocessing.py                            # encoding + 70/10/20 split
│   ├── text_data.py                                # row -> sentence for the NLP models
│   ├── utils.py                                    # metrics, seeding, saving outputs
│   └── models/
│       ├── stablepfn.py                            # StablePFN model, loss, training loop
│       ├── tabsra.py                               # TabSRALinear
│       └── ensembles.py                            # Stacking / Blending regressors
├── scripts/                                        # run these, in order
│   ├── 00_eda.py
│   ├── 01_preprocess.py
│   ├── 02_train_stablepfn.py
│   ├── 03_train_tabsra.py
│   ├── 04_train_ml_baselines.py
│   ├── 05_iltm_xgboost.py
│   ├── 06_smote_classification.py
│   ├── 07_nlp_bilstm.py
│   ├── 08_nlp_distilbert.py
│   ├── 09_evaluate_all_models.py
│   └── review/                                     # extra checks (cross-validation, StablePFN ablation)
├── outputs/                                        # models, figures, tables (git-ignored, created on run)
├── run_all.py                                      # runs scripts 00-09 in order
└── requirements.txt
```

## Setup (VS Code)

1. Open this folder in VS Code (**File > Open Folder**).
2. Open a terminal (**Terminal > New Terminal**) and create a virtual environment:

   **Windows**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

   **macOS / Linux**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. Press `Ctrl+Shift+P` → **Python: Select Interpreter** → pick `.venv`.

Python 3.10 or newer is recommended. If you have an NVIDIA GPU, install the
CUDA build of PyTorch from <https://pytorch.org/get-started/locally/> first;
everything also runs on CPU.

## How to run

Run any script with the ▶ button in VS Code, or from the terminal at the project root:

```bash
python scripts/01_preprocess.py          # builds data/processed/sma10_processed.npz
python scripts/02_train_stablepfn.py     # StablePFN (add --epochs 5 for a quick test)
python scripts/04_train_ml_baselines.py  # DT, SVM, LR, RF, GB, AdaBoost, Voting, Stacking, Blending
python scripts/09_evaluate_all_models.py # compares every model that has been run
```

Or run everything except DistilBERT in one go:

```bash
python run_all.py              # add --with-bert to include DistilBERT
```

Every model script loads the processed data itself (and creates it if it is
missing), so the scripts can also be run on their own.

| Script | What it does | Main outputs |
|---|---|---|
| `00_eda.py` | Plots, duplicates, missing values, IQR outliers | `outputs/figures/eda_*.png` |
| `01_preprocess.py` | Encoding + 70/10/20 split (493/71/141 rows) | `data/processed/sma10_processed.npz` |
| `02_train_stablepfn.py` | Trains StablePFN, test metrics, Markov-boundary scores, masking | `outputs/models/best_stablepfn.pt`, figures |
| `03_train_tabsra.py` | TabSRALinear + exact feature contributions | `tabsra_feature_importance.csv` |
| `04_train_ml_baselines.py` | Base + tuned classic models, ensembles | `traditional_ml_comparison.csv` |
| `05_iltm_xgboost.py` | XGBoost, linear regression, correlations, iLTM (optional) | `xgb_iltm_results.csv` |
| `06_smote_classification.py` | Binary classifiers (score ≥ 6) on SMOTE data | `models_smote_augmented_results.csv` |
| `07_nlp_bilstm.py` | BiLSTM on the text version (Low/Medium/High) | `bilstm_results.csv` |
| `08_nlp_distilbert.py` | DistilBERT fine-tuning, word-ablation XAI, ablation study | `distilbert_*.csv/png` |
| `09_evaluate_all_models.py` | Regression, binary and multiclass tables for all models | `all_models_*.csv` |

Notes:

- **iLTM** is optional: `pip install iltm`. It downloads a pre-trained checkpoint on first use. Without it, `05_iltm_xgboost.py` skips the iLTM part.
- **DistilBERT** downloads `distilbert-base-uncased` on first run and is slow without a GPU.
- To build the combined NLP table with the teammates' models, put `electra_results.csv` and `tfidf_results.csv` in `outputs/results/` before running `08_nlp_distilbert.py`.

## Notebooks

`notebooks/02_stablepfn_and_baselines.ipynb` is the original Colab notebook
with the Google Drive / file-upload cells removed and paths pointed at
`data/`. It keeps the outputs from the Colab run. Select the `.venv` kernel
in VS Code and run it from top to bottom.

## Dataset

`Students-Social-Media-Addiction-1.csv`: 705 students, 13 columns (age, gender,
academic level, country, daily usage hours, most used platform, academic impact,
sleep hours, mental health score, relationship status, conflicts over social
media, Addicted_Score). No missing values.
