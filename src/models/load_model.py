
import torch
from transformers import AutoModelForCausalLM


def load_model(model_name: str):
    """
    Load a causal language model onto the available GPU.
    """
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=False
    )

    model.eval()

    return model
