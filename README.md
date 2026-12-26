# Hybrid QML Classification Demo

A small, reproducible hybrid quantum-classical workflow for binary
classification. It trains a PennyLane variational circuit on a local simulator
and compares it with a classical logistic-regression baseline.

## What it does

1. Generates a deterministic four-feature synthetic dataset.
2. Creates one stratified train/test split shared by both models.
3. Fits a standardized logistic-regression baseline.
4. Scales the quantum model's inputs to rotation angles, then trains a
   two-layer variational circuit with a classical linear output layer.
5. Prints a report with the circuit diagram, an epoch-by-epoch loss and
   training-accuracy log, and for both models the test accuracy, precision,
   recall, F1, ROC AUC, confusion matrix, and measured training and prediction
   time.
6. Saves `results.json`, `report.txt`, and `training_history.csv` to
   `hybrid_qml_results/` in the current directory.

Preprocessors are fitted on training data only. Both models use the same
held-out rows and decision threshold. A single run's timings are illustrative,
not a rigorous benchmark.

## Setup and run

Python 3.9 or newer is required. Dependency versions are constrained for
Python 3.9 compatibility (PennyLane 0.38 with `autoray` below 0.8); newer Python
versions may allow newer releases.

Run these commands from the repository root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e ".[dev]"
```

Run the default experiment:

```bash
.venv/bin/python -m hybrid_qml_demo.experiment
```

Adjust the experiment without changing its code:

```bash
.venv/bin/python -m hybrid_qml_demo.experiment --samples 160 --epochs 30 --seed 7
```

Use `--json` for raw JSON output, `--output-dir PATH` to choose the results
folder, and `--no-save` to skip writing files:

```bash
# Print raw JSON (results are still saved to hybrid_qml_results/)
.venv/bin/python -m hybrid_qml_demo.experiment --json

# Save results to a custom folder
.venv/bin/python -m hybrid_qml_demo.experiment --epochs 50 --output-dir results/run1

# Print the report without writing any files
.venv/bin/python -m hybrid_qml_demo.experiment --no-save

# Raw JSON only, no files written
.venv/bin/python -m hybrid_qml_demo.experiment --json --no-save
```

Run the tests:

```bash
.venv/bin/python -m pytest -q
```

The installed console script is also available as `.venv/bin/hybrid-qml-demo`.

## Interpreting the comparison

- The classical baseline is scikit-learn logistic regression with
  `StandardScaler`.
- The hybrid model uses four qubits on PennyLane's `default.qubit` analytic
  state-vector simulator, angle embedding, a variational circuit, and a
  classical linear head.
- Results are for one fixed synthetic dataset/split and seed. They are useful
  for understanding the hybrid data and training loop, not for estimating
  generalization to real data.
- Training and prediction times depend on the machine, software stack, and
  simulator. They are not QPU measurements and do not account for hardware
  queueing, noise, shots, or data-transfer overhead.
- This experiment does not establish quantum advantage. A tuned classical
  model, repeated splits, statistical uncertainty, and realistic operational
  costs would be needed for a meaningful application benchmark.

## Architecture

![Hybrid QML workflow](docs/architecture.png)

The diagram source is in [`docs/architecture.puml`](docs/architecture.puml).

## Credit

The hybrid pattern (angle encoding, trainable circuit, classical output layer)
follows the Iris example in
[PennyLane: Building A Bridge Between Machine Learning And Qubits](https://www.opensourceforu.com/2026/11/pennylane-building-a-bridge-between-machine-learning-and-qubits/)
(Open Source For You). This project uses synthetic data, a larger circuit, and a
classical baseline comparison.

## License

MIT. See [LICENSE](LICENSE).
