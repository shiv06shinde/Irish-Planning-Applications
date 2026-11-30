
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             f1_score, mean_absolute_error, mean_squared_error,
                             r2_score, roc_auc_score)

SEED = 23
DATA_PATH = Path("../data/processed/irish_planning_clean_dataset.csv.gz")
OUTPUTS_DIR = Path("../outputs")
FIGURES_DIR = Path("../figures")

DATE_COLS = ["received_date", "decision_date", "fi_request_date", "fi_received_date"]


def load_clean_data(path=DATA_PATH):
    """Load the shared clean dataset (with the date columns parsed)."""
    cols = pd.read_csv(path, nrows=0).columns
    parse = [c for c in DATE_COLS if c in cols]
    return pd.read_csv(path, parse_dates=parse, low_memory=False)


def get_train_test(df):
    """Return the shared train and test frames, using the 'split' column from Step 1."""
    return df[df["split"] == "train"].copy(), df[df["split"] == "test"].copy()


def save_figure(fig, name, figures_dir=FIGURES_DIR):
    """Save a figure with the owner's name in the file name, e.g. sahil_units_hist."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(figures_dir / f"{name}.png", dpi=150, bbox_inches="tight")


# ---------------------------------------------------------------- regression
def regression_metrics(y_true, y_pred):
    """RMSE, MAE and R2 (all on whatever scale y_true is on, e.g. log scale)."""
    return {"RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "MAE": float(mean_absolute_error(y_true, y_pred)),
            "R2": float(r2_score(y_true, y_pred))}


def median_baseline_regression(y_train, y_test):
    """Baseline from the proposal: always predict the training median."""
    pred = np.full(len(y_test), np.median(y_train))
    return regression_metrics(y_test, pred)


# ------------------------------------------------------------ classification
def classification_metrics(y_true, y_pred, y_prob=None, average="binary"):
    """F1, balanced accuracy and (if probabilities are given) ROC-AUC and PR-AUC."""
    out = {"F1": float(f1_score(y_true, y_pred, average=average)),
           "BalancedAccuracy": float(balanced_accuracy_score(y_true, y_pred))}
    if y_prob is not None:
        out["ROC_AUC"] = float(roc_auc_score(y_true, y_prob))
        out["PR_AUC"] = float(average_precision_score(y_true, y_prob))
    return out


def majority_baseline_classification(y_train, y_test):
    """Baseline: always predict the most common training class (AUCs = chance)."""
    majority = pd.Series(y_train).mode()[0]
    pred = np.full(len(y_test), majority)
    out = classification_metrics(y_test, pred)
    out["ROC_AUC"] = 0.5
    out["PR_AUC"] = float(np.mean(np.asarray(y_test) == 1))
    return out


# ------------------------------------------------------------ results table
def save_metrics(owner, task, model, metrics, split="test", notes=""):
    """Add one row to outputs/<owner>_metrics.csv (replaces an older row for the same task+model).

    Every person writes only to their own file, so the files never conflict in Git.
    """
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUTS_DIR / f"{owner}_metrics.csv"
    row = {"owner": owner, "task": task, "model": model, "split": split, "notes": notes}
    row.update({k: round(v, 4) for k, v in metrics.items()})
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        old = old[~((old["task"] == task) & (old["model"] == model) & (old["split"] == split))]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
    return new
