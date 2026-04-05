"""
Configuration parameters for the Predictive Maintenance project.
"""
from dataclasses import dataclass

@dataclass
class Config:
    sequence_length: int = 30
    batch_size: int = 64
    epochs: int = 50
    learning_rate: float = 0.001
