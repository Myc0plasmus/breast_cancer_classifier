from dataclasses import dataclass

from .training_config import TrainingConfig


@dataclass
class StratifiedKFoldConfig:
    training_config: TrainingConfig
    n_splits: int = 5
