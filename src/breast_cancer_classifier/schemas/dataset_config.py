from dataclasses import dataclass

from .enums import DatasetGroup, DatasetType


@dataclass
class DatasetConfig:
    dataset_type: DatasetType
    dataset_group: DatasetGroup
    target_column: str = "target"
