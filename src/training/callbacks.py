from transformers import EarlyStoppingCallback


def get_training_callbacks(patience: int = 2):
    return [EarlyStoppingCallback(early_stopping_patience=patience)]