import numpy as np
import pytest

from hybrid_qml_demo.experiment import (
    ExperimentConfig,
    format_report,
    make_dataset_split,
    run_experiment,
    save_results,
)


def test_dataset_split_is_reproducible_and_stratified() -> None:
    config = ExperimentConfig(n_samples=80)
    first = make_dataset_split(config)
    second = make_dataset_split(config)

    for first_array, second_array in zip(first, second):
        np.testing.assert_array_equal(first_array, second_array)
    assert first[0].shape == (60, 4)
    assert first[1].shape == (20, 4)
    assert set(first[2]) == {0, 1}
    assert set(first[3]) == {0, 1}


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"n_samples": 19}, "n_samples"),
        ({"test_size": 0.05}, "test_size"),
        ({"epochs": 0}, "epochs"),
    ],
)
def test_config_rejects_invalid_values(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ExperimentConfig(**kwargs)


def test_experiment_compares_both_models_on_same_holdout() -> None:
    config = ExperimentConfig(n_samples=40, epochs=1)
    results = run_experiment(config)
    repeated_results = run_experiment(config)

    assert results["dataset"]["train_samples"] == 30
    assert results["dataset"]["test_samples"] == 10
    assert set(results["models"]) == {"logistic_regression", "hybrid_qml"}
    for model_result in results["models"].values():
        assert set(model_result["metrics"]) == {
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
        }
        assert all(0.0 <= score <= 1.0 for score in model_result["metrics"].values())
        assert model_result["training_seconds"] >= 0.0
        assert model_result["prediction_seconds"] >= 0.0
    for model_name, model_result in results["models"].items():
        assert model_result["metrics"] == repeated_results["models"][model_name]["metrics"]
    assert "do not demonstrate quantum advantage" in results["limitations"]


def test_report_and_saved_results(tmp_path) -> None:
    results = run_experiment(ExperimentConfig(n_samples=40, epochs=2))
    hybrid = results["models"]["hybrid_qml"]

    assert [entry["epoch"] for entry in hybrid["training_history"]] == [1, 2]
    for model in results["models"].values():
        assert sum(sum(row) for row in model["confusion_matrix"]) == 10

    report = format_report(results)
    assert "Epoch 01 | loss=" in report
    assert "Confusion matrix" in report
    assert "AngleEmbedding" in results["circuit_diagram"]

    output_dir = save_results(results, tmp_path / "out")
    assert {path.name for path in output_dir.iterdir()} == {
        "results.json",
        "report.txt",
        "training_history.csv",
    }
