from datasets import load_dataset


DATASET_ID = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"


def load_support_dataset(dataset_id: str = DATASET_ID):
    return load_dataset(dataset_id)