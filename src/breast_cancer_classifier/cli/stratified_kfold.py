from jsonargparse import CLI

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from breast_cancer_classifier.analysis import calculate_metrics
from breast_cancer_classifier.utils import DatasetLoader, get_tables_path
from breast_cancer_classifier.models import RandomForestWrapped

from breast_cancer_classifier.schemas import (
    StratifiedKFoldConfig,
    DatasetConfig,
    TrainingConfig,
    RandomForestConfig,
)


def run_cross_validations(stratified_kfold_config: StratifiedKFoldConfig):
    training_config: TrainingConfig = stratified_kfold_config.training_config
    data_config: DatasetConfig = training_config.dataset_config
    rf_config: RandomForestConfig = training_config.random_forest_config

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

    class_counts = y.value_counts()

    if class_counts.min() < stratified_kfold_config.n_splits:
        raise ValueError(
            f"Each class must have at least {stratified_kfold_config.n_splits} samples. "
            f"Smallest class has {class_counts.min()} samples."
        )

    skf = StratifiedKFold(
        n_splits=stratified_kfold_config.n_splits,
        shuffle=True,
        random_state=rf_config.random_state,
    )

    rf = RandomForestWrapped(rf_config)

    results = []

    print(f"\nStratified {stratified_kfold_config.n_splits}-Fold Cross-Validation")
    print("=" * 65)

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        X_train = X.iloc[train_idx]
        y_train = y.iloc[train_idx]

        X_val = X.iloc[val_idx]
        y_val = y.iloc[val_idx]

        rf.train(X_train, y_train, overwrite_model=True)

        y_pred = rf.predict(X_val)
        y_prob = rf.predict_proba(X_val)

        fold_metrics = calculate_metrics(y_val, y_pred, y_prob)
        results.append(fold_metrics)

        print(f"\nFold {fold}/{stratified_kfold_config.n_splits}")
        print("-" * 35)

        for metric, value in fold_metrics.items():
            print(f"{metric.capitalize():<15}: {value:.4f}")

    results_df = pd.DataFrame(results)
    filename = f"{rf_config.model_name}_cross_eval_results_all.csv"
    path = get_tables_path(filename)
    results_df.to_csv(path)

    print("\nCross-Validation Summary")
    print("=" * 65)

    metrics_table = {"Metric": [], "Mean": [], "STD": []}

    for metric in results_df.columns:
        mean = results_df[metric].mean()
        std = results_df[metric].std(ddof=1)

        metrics_table["Metric"].append(metric.capitalize())
        metrics_table["Mean"].append(mean)
        metrics_table["STD"].append(std)

        print(f"{metric.capitalize():<15}: {mean:.4f} ± {std:.4f}")

    print("=" * 65)

    df = pd.DataFrame(metrics_table)
    path = get_tables_path(f"{rf_config.model_name}_cross_eval_metrics.csv")
    df.to_csv(path)


if __name__ == "__main__":
    CLI(run_cross_validations)
