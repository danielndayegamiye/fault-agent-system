"""
Held-out evaluation over several random train/test splits.

Run from the project root:

    python experiments/evaluate_seeds.py

For each seed, both datasets are split 80/20 (stratified) with the same
loader the pipeline uses, the agents are trained on the training split, and
metrics are computed on the held-out split. Logistic regression and a
majority-class predictor are trained on the same splits for reference.
Results are printed as mean ± standard deviation across seeds.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.agents.detection_agent import DetectionAgent  # noqa: E402
from src.agents.diagnostic_agent import FAULT_BITS, DiagnosticAgent  # noqa: E402
from src.data.loader import load_data  # noqa: E402


def mean_std(values: list[float]) -> str:
    return f"{np.mean(values):.4f} ± {np.std(values):.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--detection", default=str(ROOT / "data/detect_dataset.csv"))
    parser.add_argument("--diagnostic", default=str(ROOT / "data/classData.csv"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    args = parser.parse_args()

    logging.disable(logging.CRITICAL)
    config = {"n_estimators": args.n_estimators, "learning_rate": args.learning_rate}

    det = {"accuracy": [], "f1": [], "roc_auc": [], "logreg_accuracy": [], "majority_accuracy": []}
    diag = {"exact_match": [], "macro_f1": [], "logreg_exact_match": [], "majority_exact_match": []}
    diag.update({f"bit_{b}_accuracy": [] for b in FAULT_BITS})
    last_confusion = None

    for seed in args.seeds:
        # --- detection ---------------------------------------------------
        d = load_data(args.detection, task="detection", random_state=seed)
        agent = DetectionAgent(config={**config, "random_state": seed})
        agent.train(d["X_train"], d["y_train"], feature_names=d["feature_names"])
        pred = agent.predict(d["X_test"])
        det["accuracy"].append(accuracy_score(d["y_test"], pred))
        det["f1"].append(f1_score(d["y_test"], pred))
        det["roc_auc"].append(roc_auc_score(d["y_test"], agent.predict_proba(d["X_test"])[:, 1]))
        logreg = LogisticRegression(max_iter=2000).fit(d["X_train"], d["y_train"])
        det["logreg_accuracy"].append(accuracy_score(d["y_test"], logreg.predict(d["X_test"])))
        majority = DummyClassifier().fit(d["X_train"], d["y_train"])
        det["majority_accuracy"].append(accuracy_score(d["y_test"], majority.predict(d["X_test"])))

        # --- diagnosis ---------------------------------------------------
        m = load_data(args.diagnostic, task="multiclass", random_state=seed)
        encoder = m["label_encoder"]
        agent = DiagnosticAgent(config={**config, "random_state": seed})
        agent.train(m["X_train"], m["y_train"], feature_names=m["feature_names"], label_encoder=encoder)
        true = encoder.inverse_transform(m["y_test"])
        pred = agent.predict_labels(m["X_test"])
        diag["exact_match"].append(accuracy_score(true, pred))
        diag["macro_f1"].append(f1_score(true, pred, average="macro", zero_division=0))
        for i, bit in enumerate(FAULT_BITS):
            diag[f"bit_{bit}_accuracy"].append(
                accuracy_score([c[i] for c in true], [c[i] for c in pred])
            )
        logreg = LogisticRegression(max_iter=5000).fit(m["X_train"], m["y_train"])
        diag["logreg_exact_match"].append(accuracy_score(m["y_test"], logreg.predict(m["X_test"])))
        majority = DummyClassifier().fit(m["X_train"], m["y_train"])
        diag["majority_exact_match"].append(accuracy_score(m["y_test"], majority.predict(m["X_test"])))
        labels = list(encoder.classes_)
        last_confusion = (labels, confusion_matrix(true, pred, labels=labels))

    print(f"Seeds: {args.seeds}")
    print(f"Detection test rows per split: {len(d['y_test'])}")
    print(f"Diagnosis test rows per split: {len(m['y_test'])}\n")
    print("Detection")
    for name, values in det.items():
        print(f"  {name:<22} {mean_std(values)}")
    print("\nDiagnosis (fault code G C B A)")
    for name, values in diag.items():
        print(f"  {name:<22} {mean_std(values)}")

    labels, cm = last_confusion
    print(f"\nDiagnosis confusion matrix, seed {args.seeds[-1]} (rows = true, columns = predicted)")
    print("        " + " ".join(f"{l:>5}" for l in labels))
    for label, row in zip(labels, cm):
        print(f"  {label}  " + " ".join(f"{v:>5}" for v in row))


if __name__ == "__main__":
    main()
