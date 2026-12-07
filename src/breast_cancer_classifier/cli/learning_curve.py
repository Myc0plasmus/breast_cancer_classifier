from jsonargparse import CLI

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.model_selection import StratifiedKFold

from breast_cancer_classifier.utils import (
    DatasetLoader,
    get_figure_path,
    get_stratified_subset,
)
from breast_cancer_classifier.models import RandomForestWrapped

from breast_cancer_classifier.schemas import (
    LearningCurveConfig,
    StratifiedKFoldConfig,
    RandomForestConfig,
    DatasetConfig,
    TrainingConfig,
)
from breast_cancer_classifier.analysis import calculate_metrics, METRIC_NAMES


def generate_learning_curve(learning_curve_config: LearningCurveConfig):
    stratified_kfold_config: StratifiedKFoldConfig = (
        learning_curve_config.stratified_kfold_config
    )
    training_config: TrainingConfig = stratified_kfold_config.training_config
    data_config: DatasetConfig = training_config.dataset_config
    rf_config: RandomForestConfig = training_config.random_forest_config

    # Validate training sizes
    if any(size <= 0 or size > 1 for size in learning_curve_config.train_sizes):
        raise ValueError("Training sizes must be greater than 0 and at most 1.")

    if len(set(learning_curve_config.train_sizes)) != len(
        learning_curve_config.train_sizes
    ):
        raise ValueError("Training sizes must be unique.")

    train_sizes = sorted(learning_curve_config.train_sizes)

    # Load training dataset
    loader = DatasetLoader(dataset_type=data_config.dataset_type)
    dataset = loader.load_train()

    if data_config.target_column not in dataset.columns:
        raise ValueError(f"Target column '{data_config.target_column}' not found.")

    X = dataset.drop(columns=[data_config.target_column])
    y = dataset[data_config.target_column]

    if X.empty or len(y) == 0:
        raise ValueError("Training dataset is empty.")

    if y.isna().any():
        raise ValueError("Target column contains missing values.")

    if y.value_counts().min() < stratified_kfold_config.n_splits:
        raise ValueError(
            f"Each class must have at least {stratified_kfold_config.n_splits} samples."
        )

    # Initialize cross-validation
    skf = StratifiedKFold(
        n_splits=stratified_kfold_config.n_splits,
        shuffle=True,
        random_state=rf_config.random_state,
    )

    # Initialize wrapper
    rf = RandomForestWrapped(rf_config)

    results = []

    print("\nGenerating Learning Curve")
    print("=" * 65)

    for size in train_sizes:
        print(f"\nTraining size: {size:.0%}")

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
            X_fold_train = X.iloc[train_idx]
            y_fold_train = y.iloc[train_idx]

            X_val = X.iloc[val_idx]
            y_val = y.iloc[val_idx]

            # Select stratified subset
            X_train, y_train = get_stratified_subset(
                X_fold_train, y_fold_train, size, rf_config.random_state + fold
            )

            # Train fresh model
            rf.train(X_train, y_train, overwrite_model=True)

            # Calculate training metrics
            train_predictions = rf.predict(X_train)
            train_probs = rf.predict_proba(X_train)
            train_metrics = calculate_metrics(y_train, train_predictions, train_probs)

            # Calculate validation metrics
            val_predictions = rf.predict(X_val)
            val_probs = rf.predict_proba(X_val)
            val_metrics = calculate_metrics(y_val, val_predictions, val_probs)

            results.append(
                {
                    "train_size": size,
                    "fold": fold,
                    "n_samples": len(X_train),
                    **{
                        f"train_{metric}": value
                        for metric, value in train_metrics.items()
                    },
                    **{f"val_{metric}": value for metric, value in val_metrics.items()},
                }
            )

            print(
                f"  Fold {fold}/{stratified_kfold_config.n_splits} completed ({len(X_train)} samples)"
            )

    # Aggregate results
    results_df = pd.DataFrame(results)

    summary = results_df.groupby("train_size").agg(
        {
            "n_samples": "mean",
            **{
                f"{prefix}_{metric}": ["mean", "std"]
                for prefix in ["train", "val"]
                for metric in METRIC_NAMES
            },
        }
    )

    # Create chart
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes = axes.flatten()

    x = summary["n_samples"]["mean"]

    for ax, metric in zip(axes, METRIC_NAMES):
        train_mean = summary[f"train_{metric}"]["mean"]
        train_std = summary[f"train_{metric}"]["std"].fillna(0)

        val_mean = summary[f"val_{metric}"]["mean"]
        val_std = summary[f"val_{metric}"]["std"].fillna(0)

        ax.plot(x, train_mean, marker="o", label="Training score")

        ax.fill_between(x, train_mean - train_std, train_mean + train_std, alpha=0.15)

        ax.plot(x, val_mean, marker="o", label="Validation score")

        ax.fill_between(x, val_mean - val_std, val_mean + val_std, alpha=0.15)

        ax.set_title(metric.capitalize())
        ax.set_xlabel("Number of training samples")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.suptitle("Random Forest Learning Curves", fontsize=15)

    fig.tight_layout()

    filename = f"{rf_config.model_name}_learning_curve.png"
    path = get_figure_path(filename)
    fig.savefig(path, dpi=300, bbox_inches="tight")

    print(f"\nLearning curve saved to: {path}")

    plt.show()


if __name__ == "__main__":
    CLI(generate_learning_curve)
