import torch
from peft import LoraConfig, TaskType
from transformers import BitsAndBytesConfig

from src.utils.config import load_yaml


def build_qlora_configs(
    config_path: str = "configs/qlora_config.yaml",
) -> tuple[BitsAndBytesConfig, LoraConfig]:
    config = load_yaml(config_path)
    peft_config = config["peft"]
    quant_config = config["quantization"]

    compute_dtype = getattr(torch, quant_config["bnb_4bit_compute_dtype"])
    bitsandbytes_config = BitsAndBytesConfig(
        load_in_4bit=quant_config["load_in_4bit"],
        bnb_4bit_quant_type=quant_config["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=quant_config["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=compute_dtype,
    )

    lora_config = LoraConfig(
        r=peft_config["r"],
        lora_alpha=peft_config["lora_alpha"],
        lora_dropout=peft_config["lora_dropout"],
        target_modules=peft_config["target_modules"],
        bias=peft_config["bias"],
        task_type=TaskType[peft_config["task_type"]],
    )
    return bitsandbytes_config, lora_config