from dataclasses import dataclass

from .dataset_config import DatasetConfig
from .random_forest_config import RandomForestConfig


@dataclass
class TrainingConfig:
    dataset_config: DatasetConfig
    random_forest_config: RandomForestConfig
    overwrite_model: bool
