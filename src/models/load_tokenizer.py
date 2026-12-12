
from transformers import AutoTokenizer


def load_tokenizer(model_name: str):
    """
    Load the tokenizer associated with a Hugging Face model.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=False
    )

    # Qwen uses a padding token for batch processing.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer
