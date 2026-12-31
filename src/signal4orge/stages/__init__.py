"""Pipeline stages for the train job.

``ModelTrainer`` fits the goldmine logistic model. The score job loads the
champion from ``models/champion/`` and does not use a stage here.
"""

from signal4orge.stages.model_trainer import ModelTrainer

__all__ = ["ModelTrainer"]
