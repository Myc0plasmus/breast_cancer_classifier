from dataclasses import dataclass
from pathlib import Path

from breast_cancer_classifier.utils import get_rf_models_path


@dataclass
class RandomForestConfig:
    """Configuration for a Random Forest classifier.

    Defines the model identification, storage location and hyperparameters
    used when creating and training a Random Forest classifier.

    Parameters
    ----------
    model_name : str, default="random_forest"
        Name identifying the Random Forest model. Used to determine the
        default model storage path.
    model_path_override : Path or None, default=None
        Optional custom path for storing or loading the model. When provided,
        this can be used in place of the default model path.
    n_estimators : int, default=100
        Number of decision trees in the forest.
    max_depth : int, default=25
        Maximum depth of each decision tree. Limits the complexity of
        individual trees to help control overfitting.
    random_state : int, default=42
        Random seed used to ensure reproducibility.
    n_jobs : int, default=-1
        Number of parallel jobs to run during training and prediction.
        ``-1`` uses all available processors.

    Attributes
    ----------
    model_path : Path
        Default model storage path derived from ``model_name``.
        This property is evaluated dynamically whenever accessed.

    Notes
    -----
    The ``model_path`` property always returns the default path derived
    from ``model_name``. It does not currently take
    ``model_path_override`` into account.
    """

    model_name: str = "random_forest"
    model_path_override: Path | None = None
    n_estimators: int = 100
    max_depth: int = 25
    random_state: int = 42
    n_jobs: int = -1

    @property
    def model_path(self) -> Path:
        if self.model_path_override is not None:
            return self.model_path_override

        return get_rf_models_path(self.model_name)
