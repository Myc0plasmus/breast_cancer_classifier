from dataclasses import dataclass

from .stratified_kfold_config import StratifiedKFoldConfig


@dataclass
class LearningCurveConfig:
    stratified_kfold_config: StratifiedKFoldConfig
    train_sizes: list[float]
