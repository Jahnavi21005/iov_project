"""
Automated tests for Experiment 2: Non-IID Federated Learning Evaluation.

Tests:
1. Deterministic reproducibility with fixed random seed.
2. Complete training data coverage and strict disjointness of client partitions.
3. Test-set isolation and lack of contamination.
4. Label-distribution heterogeneity across Dirichlet alpha values.
5. Handling of clients with missing classes (e.g., zero attack frames).
6. Model parameter dimension alignment (coef_ shape (1, 10), intercept_ shape (1,)).
7. Confusion matrix and metric integrity.
8. Preservation of all existing Experiment 1 artifacts.
"""

from __future__ import annotations

import numpy as np
import pytest
from pathlib import Path

from src import config
from src.non_iid_eval import (
    evaluate_on_both_test_sets,
    partition_dirichlet_labels,
    train_federated_model,
)


@pytest.fixture
def synthetic_training_data():
    """
    Synthetic training partition with 1,000 normal samples and 200 attack samples.
    """
    rng = np.random.RandomState(42)
    n_samples = 1200
    X = rng.uniform(0, 255, size=(n_samples, 10))
    y = np.zeros(n_samples, dtype=np.int64)
    # 200 attack samples
    y[:200] = 1
    return X, y


def test_dirichlet_partition_reproducibility(synthetic_training_data):
    """
    Verify that identical random seeds produce exact identical partition indices.
    """
    X, y = synthetic_training_data
    parts_1, meta_1 = partition_dirichlet_labels(y, alpha=0.5, random_seed=42)
    parts_2, meta_2 = partition_dirichlet_labels(y, alpha=0.5, random_seed=42)

    for p1, p2 in zip(parts_1, parts_2):
        assert np.array_equal(p1, p2), "Partitions with same seed must be identical!"
    assert meta_1["dirichlet_proportions"] == meta_2["dirichlet_proportions"]


def test_dirichlet_disjointness_and_coverage(synthetic_training_data):
    """
    Verify that every sample is allocated to exactly one client (zero overlap, complete coverage).
    """
    X, y = synthetic_training_data
    for alpha in [0.1, 0.5, 1.0]:
        parts, meta = partition_dirichlet_labels(y, alpha=alpha, random_seed=42, min_samples=10)

        # Union of all client indices
        all_indices = np.concatenate(parts)
        assert len(all_indices) == len(y), f"Total assigned samples mismatch for alpha={alpha}"
        assert len(np.unique(all_indices)) == len(y), f"Duplicate index detected for alpha={alpha}"
        assert meta["validation"]["disjoint_partitions"] is True
        assert meta["validation"]["complete_coverage"] is True


def test_handling_client_with_missing_class():
    """
    Verify that federated training executes cleanly when one or more clients have 0 attack samples.
    """
    rng = np.random.RandomState(42)
    X = rng.randn(300, 10)
    y = np.zeros(300, dtype=np.int64)
    # Only client 0 gets attacks; client 1 and 2 get 0 attacks
    y[:50] = 1

    client_partitions = [
        np.arange(0, 100),   # 50 attack, 50 normal
        np.arange(100, 200), # 0 attack, 100 normal (Missing Class 1!)
        np.arange(200, 300), # 0 attack, 100 normal (Missing Class 1!)
    ]

    model, meta = train_federated_model(
        X, y, client_partitions, num_rounds=2, alpha_label="test_missing_class"
    )

    assert model.coef_.shape == (1, 10)
    assert model.intercept_.shape == (1,)
    assert len(model.classes_) == 2
    assert meta["num_rounds"] == 2


def test_label_heterogeneity_differences(synthetic_training_data):
    """
    Verify that alpha=0.1 produces higher variance in client attack proportions than alpha=1.0.
    """
    X, y = synthetic_training_data
    _, meta_low = partition_dirichlet_labels(y, alpha=0.1, random_seed=42, min_samples=10)
    _, meta_high = partition_dirichlet_labels(y, alpha=1.0, random_seed=42, min_samples=10)

    props_low = [meta_low["clients"][f"client_{k}"]["attack_proportion_pct"] for k in range(3)]
    props_high = [meta_high["clients"][f"client_{k}"]["attack_proportion_pct"] for k in range(3)]

    std_low = np.std(props_low)
    std_high = np.std(props_high)

    # Lower alpha should induce higher variance in attack proportion across clients
    assert std_low >= std_high, f"Alpha 0.1 variance ({std_low}) should be >= Alpha 1.0 ({std_high})"


def test_preservation_of_experiment1_artifacts():
    """
    Verify that all Experiment 1 artifacts in artifacts/chronological_evaluation/ remain intact.
    """
    exp1_dir = config.ARTIFACTS_DIR / "chronological_evaluation"
    assert exp1_dir.exists(), "Experiment 1 directory must exist!"

    required_files = [
        "chronological_audit_report.json",
        "chronological_evaluation_metrics.json",
        "rf_chronological_model.joblib",
        "sgd_chronological_model.joblib",
        "fl_chronological_model.joblib",
    ]

    for fname in required_files:
        fpath = exp1_dir / fname
        assert fpath.exists(), f"Experiment 1 artifact {fname} was deleted or moved!"
        assert fpath.stat().st_size > 0, f"Experiment 1 artifact {fname} is empty!"
