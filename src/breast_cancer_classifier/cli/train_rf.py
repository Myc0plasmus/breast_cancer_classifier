from jsonargparse import CLI


from breast_cancer_classifier.utils import DatasetLoader
from breast_cancer_classifier.models import RandomForestWrapped
from breast_cancer_classifier.schemas import (
    TrainingConfig,
    DatasetConfig,
    RandomForestConfig,
)


def train_rf(training_config: TrainingConfig):
    data_config: DatasetConfig = training_config.dataset_config
    rf_config: RandomForestConfig = training_config.random_forest_config

    # Load training dataset
    loader = DatasetLoader(dataset_type=data_config.dataset_type)
    train_dataset = loader.load_train()

    if data_config.target_column not in train_dataset.columns:
        raise ValueError(
            f"Target column '{data_config.target_column}' not found in training dataset."
        )

    # Separate features and target
    X_train = train_dataset.drop(columns=[data_config.target_column])
    y_train = train_dataset[data_config.target_column]

    if X_train.empty or len(y_train) == 0:
        raise ValueError("Training dataset is empty.")

    # Initialize wrapper
    rf = RandomForestWrapped(rf_config)

    # Train model
    rf.train(
        X_train,
        y_train,
        overwrite_model=training_config.overwrite_model,
    )

    # Save model
    rf.save_model()

    print(f"Model '{rf_config.model_name}' trained successfully.")
    print(f"Training samples: {len(X_train)}")
    print(f"Number of features: {X_train.shape[1]}")
    print(f"Number of estimators: {rf_config.n_estimators}")


if __name__ == "__main__":
    CLI(train_rf)
