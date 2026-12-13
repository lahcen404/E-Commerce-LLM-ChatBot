from peft import LoraConfig, TaskType

from src.utils.config import load_yaml


def build_lora_config(config_path: str = "configs/lora_config.yaml") -> LoraConfig:
    config = load_yaml(config_path)
    task_type = TaskType[config.get("task_type", "CAUSAL_LM")]

    return LoraConfig(
        r=config["r"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"],
        target_modules=config["target_modules"],
        bias=config["bias"],
        task_type=task_type,
    )