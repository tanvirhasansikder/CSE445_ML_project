"""Run the whole tabular pipeline in order (EDA -> preprocessing -> models -> comparison).

    python run_all.py            # everything except DistilBERT
    python run_all.py --with-bert  # also fine-tune DistilBERT (slow without a GPU)
"""
import argparse
import runpy
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent / "scripts"
sys.path.insert(0, str(SCRIPTS))  # so the scripts can import _bootstrap
STEPS = [
    "00_eda.py",
    "01_preprocess.py",
    "02_train_stablepfn.py",
    "03_train_tabsra.py",
    "04_train_ml_baselines.py",
    "05_iltm_xgboost.py",
    "06_smote_classification.py",
    "07_nlp_bilstm.py",
    "09_evaluate_all_models.py",
]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-bert", action="store_true", help="also run 08_nlp_distilbert.py")
    args = parser.parse_args()
    steps = STEPS[:-1] + (["08_nlp_distilbert.py"] if args.with_bert else []) + STEPS[-1:]
    for step in steps:
        print("\n" + "#" * 80 + f"\n# {step}\n" + "#" * 80)
        sys.argv = [step]  # scripts use their default settings
        runpy.run_path(str(SCRIPTS / step), run_name="__main__")
