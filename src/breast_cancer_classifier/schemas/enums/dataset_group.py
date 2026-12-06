from enum import Enum


class DatasetGroup(str, Enum):
    TRAIN = "train"
    EVAL = "eval"
    TEST = "test"
