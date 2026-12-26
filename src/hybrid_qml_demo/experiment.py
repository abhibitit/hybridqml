"""Train and compare a hybrid quantum classifier with logistic regression."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pennylane as qml
import torch
import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from torch import nn


N_FEATURES = 4
N_LAYERS = 2
LIMITATIONS = (
    "This small synthetic-data experiment uses an analytic state-vector simulator. "
    "Its results do not demonstrate quantum advantage or predict QPU performance."
)


@dataclass(frozen=True)
class ExperimentConfig:
    """Reproducible settings for the small tabular classification experiment."""

    n_samples: int = 120
    test_size: float = 0.25
    epochs: int = 20
    seed: int = 42

    def __post_init__(self) -> None:
        if self.n_samples < 20:
            raise ValueError("n_samples must be at least 20 for a stratified split.")
        if not 0.1 <= self.test_size <= 0.5:
            raise ValueError("test_size must be between 0.1 and 0.5.")
        if self.epochs < 1:
            raise ValueError("epochs must be at least 1.")


def make_dataset_split(
    config: ExperimentConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate deterministic binary data and return a shared stratified split."""
    features, labels = make_classification(
        n_samples=config.n_samples,
        n_features=N_FEATURES,
        n_informative=3,
        n_redundant=0,
        n_classes=2,
        class_sep=1.2,
        random_state=config.seed,
    )
    return train_test_split(
        features,
        labels,
        test_size=config.test_size,
        random_state=config.seed,
        stratify=labels,
    )


def _confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> list[list[int]]:
    return confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()


def _classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
    }


def _build_hybrid_model() -> tuple[nn.Module, qml.QNode]:
    device = qml.device("default.qubit", wires=N_FEATURES)

    @qml.qnode(device, interface="torch", diff_method="backprop")
    def circuit(inputs: torch.Tensor, weights: torch.Tensor) -> list[torch.Tensor]:
        qml.AngleEmbedding(inputs, wires=range(N_FEATURES), rotation="Y")
        qml.StronglyEntanglingLayers(weights, wires=range(N_FEATURES))
        return [qml.expval(qml.PauliZ(wire)) for wire in range(N_FEATURES)]

    quantum_layer = qml.qnn.TorchLayer(
        circuit,
        weight_shapes={"weights": (N_LAYERS, N_FEATURES, 3)},
    )
    return nn.Sequential(quantum_layer, nn.Linear(N_FEATURES, 1)), circuit


def _fit_hybrid_classifier(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    config: ExperimentConfig,
) -> tuple[np.ndarray, float, float, list[dict[str, float]], str]:
    started = time.perf_counter()
    scaler = MinMaxScaler(feature_range=(-np.pi, np.pi))
    x_train_scaled = scaler.fit_transform(x_train).astype(np.float32)
    train_features = torch.from_numpy(x_train_scaled)
    train_labels = torch.from_numpy(y_train.astype(np.float32))

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config.seed)
        model, circuit = _build_hybrid_model()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
        circuit_diagram = qml.draw(circuit)(
            torch.zeros(N_FEATURES), torch.zeros(N_LAYERS, N_FEATURES, 3)
        )

        history: list[dict[str, float]] = []
        model.train()
        for epoch in range(1, config.epochs + 1):
            optimizer.zero_grad()
            logits = model(train_features).squeeze(-1)
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, train_labels
            )
            loss.backward()
            optimizer.step()
            train_accuracy = ((logits.detach() >= 0) == (train_labels == 1)).float().mean()
            history.append(
                {
                    "epoch": epoch,
                    "loss": float(loss.item()),
                    "train_accuracy": float(train_accuracy),
                }
            )
        training_seconds = time.perf_counter() - started

        started = time.perf_counter()
        x_test_scaled = scaler.transform(x_test).astype(np.float32)
        test_features = torch.from_numpy(x_test_scaled)
        model.eval()
        with torch.no_grad():
            test_logits = model(test_features).squeeze(-1)
            probabilities = torch.sigmoid(test_logits).numpy()
        prediction_seconds = time.perf_counter() - started

    return probabilities, training_seconds, prediction_seconds, history, circuit_diagram


def run_experiment(config: ExperimentConfig | None = None) -> dict[str, Any]:
    """Run both classifiers on the same held-out split and return JSON-ready results."""
    config = config or ExperimentConfig()
    x_train, x_test, y_train, y_test = make_dataset_split(config)
    results: dict[str, Any] = {
        "configuration": asdict(config),
        "dataset": {
            "source": "synthetic (scikit-learn make_classification)",
            "features": N_FEATURES,
            "train_samples": int(len(y_train)),
            "test_samples": int(len(y_test)),
        },
        "execution_target": "PennyLane default.qubit analytic simulator",
        "limitations": LIMITATIONS,
        "models": {},
    }

    baseline = make_pipeline(
        StandardScaler(),
        LogisticRegression(random_state=config.seed, max_iter=1000),
    )
    started = time.perf_counter()
    baseline.fit(x_train, y_train)
    baseline_training_seconds = time.perf_counter() - started
    started = time.perf_counter()
    baseline_scores = baseline.predict_proba(x_test)[:, 1]
    baseline_prediction_seconds = time.perf_counter() - started
    baseline_predictions = (baseline_scores >= 0.5).astype(int)
    results["models"]["logistic_regression"] = {
        "metrics": _classification_metrics(y_test, baseline_predictions, baseline_scores),
        "confusion_matrix": _confusion_matrix(y_test, baseline_predictions),
        "training_seconds": baseline_training_seconds,
        "prediction_seconds": baseline_prediction_seconds,
    }

    (
        hybrid_scores,
        hybrid_training_seconds,
        hybrid_prediction_seconds,
        training_history,
        circuit_diagram,
    ) = _fit_hybrid_classifier(x_train, y_train, x_test, config)
    hybrid_predictions = (hybrid_scores >= 0.5).astype(int)
    results["models"]["hybrid_qml"] = {
        "metrics": _classification_metrics(y_test, hybrid_predictions, hybrid_scores),
        "confusion_matrix": _confusion_matrix(y_test, hybrid_predictions),
        "training_seconds": hybrid_training_seconds,
        "prediction_seconds": hybrid_prediction_seconds,
        "training_history": training_history,
    }
    results["circuit_diagram"] = circuit_diagram
    return results


def format_report(results: dict[str, Any], log_every: int = 10) -> str:
    """Render a human-readable experiment report."""
    dataset = results["dataset"]
    config = results["configuration"]
    hybrid = results["models"]["hybrid_qml"]
    baseline = results["models"]["logistic_regression"]
    history = hybrid["training_history"]
    lines = [
        "Experiment: Hybrid QML vs logistic regression (binary classification)",
        f"Training samples: {dataset['train_samples']} | "
        f"Test samples: {dataset['test_samples']}",
        f"Features: {dataset['features']} synthetic | Qubits: {dataset['features']} | "
        f"Seed: {config['seed']}",
        f"Execution target: {results['execution_target']}",
        "",
        "Hybrid circuit:",
        results["circuit_diagram"],
        "",
        "Hybrid QML training:",
    ]
    for entry in history:
        if entry["epoch"] == 1 or entry["epoch"] % log_every == 0 or entry is history[-1]:
            lines.append(
                f"Epoch {entry['epoch']:02d} | loss={entry['loss']:.4f} | "
                f"train accuracy={entry['train_accuracy']:.3f}"
            )

    for label, model in (("Hybrid QML", hybrid), ("Logistic regression", baseline)):
        correct = sum(model["confusion_matrix"][i][i] for i in range(2))
        metrics = model["metrics"]
        lines += [
            "",
            f"{label} test results:",
            f"Final test accuracy: {metrics['accuracy']:.3f} "
            f"({correct}/{dataset['test_samples']})",
            f"Precision={metrics['precision']:.3f} Recall={metrics['recall']:.3f} "
            f"F1={metrics['f1']:.3f} ROC AUC={metrics['roc_auc']:.3f}",
            f"Training time: {model['training_seconds']:.4f}s | "
            f"Prediction time: {model['prediction_seconds']:.4f}s",
            "Confusion matrix (rows=true, columns=predicted):",
        ]
        lines += [f"  {row}" for row in model["confusion_matrix"]]
    lines += ["", f"Note: {results['limitations']}"]
    return "\n".join(lines)


def save_results(results: dict[str, Any], output_dir: Path) -> Path:
    """Write the JSON results, training history CSV, and text report to a folder."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True), encoding="utf-8"
    )
    (output_dir / "report.txt").write_text(format_report(results) + "\n", encoding="utf-8")
    with (output_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "loss", "train_accuracy"])
        writer.writeheader()
        writer.writerows(results["models"]["hybrid_qml"]["training_history"])
    return output_dir.resolve()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=120, help="Synthetic dataset size.")
    parser.add_argument("--epochs", type=int, default=20, help="Hybrid model training epochs.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--json", action="store_true", help="Print raw JSON instead of the report.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("hybrid_qml_results"),
        help="Folder for results.json, report.txt and training_history.csv.",
    )
    parser.add_argument("--no-save", action="store_true", help="Do not write result files.")
    args = parser.parse_args(argv)
    config = ExperimentConfig(n_samples=args.samples, epochs=args.epochs, seed=args.seed)
    results = run_experiment(config)
    if args.json:
        print(json.dumps(results, indent=2, sort_keys=True))
    else:
        print(format_report(results))
    if not args.no_save:
        print(
            f"\nResults saved in: {save_results(results, args.output_dir)}",
            file=sys.stderr if args.json else sys.stdout,
        )


if __name__ == "__main__":
    main()
