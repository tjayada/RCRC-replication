"""
Model implementations for paper replication.
"""

from .convolutional_reservoir import ConvolutionalReservoir
from .visual_model import VisualModel
from .dense_model import DenseModel

__all__ = ["ConvolutionalReservoir", "VisualModel", "DenseModel"]
