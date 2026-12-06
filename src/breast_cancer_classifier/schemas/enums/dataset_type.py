from enum import Enum


class DatasetType(str, Enum):
    RAW = "raw"
    INTERMEDIATE = "intermediate"
    PROCESSED = "processed"
