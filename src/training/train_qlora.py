from pathlib import Path

import torch
from peft import get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from src.models.qlora_config import build_qlora_configs
from src.models.load_tokenizer import load_tokenizer
from src.utils.config import load_yaml


MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"


def train_qlora(
    train_dataset,
    validation_dataset=None,
    model_name: str = MODEL_NAME,
    config_path: str = "configs/training_config.yaml",
    output_dir: str | None = None,
):
    training_config = load_yaml(config_path)["qlora"]
    destination = Path(output_dir or training_config["output_dir"])

    tokenizer = load_tokenizer(model_name)
    quantization_config, lora_config = build_qlora_configs()
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=False,
    )
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    arguments = TrainingArguments(
        output_dir=str(destination),
        num_train_epochs=training_config["num_train_epochs"],
        per_device_train_batch_size=training_config["per_device_train_batch_size"],
        per_device_eval_batch_size=training_config["per_device_eval_batch_size"],
        gradient_accumulation_steps=training_config["gradient_accumulation_steps"],
        learning_rate=training_config["learning_rate"],
        warmup_ratio=training_config["warmup_ratio"],
        bf16=training_config["bf16"],
        fp16=training_config["fp16"],
        logging_steps=training_config["logging_steps"],
        save_strategy="epoch",
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )
    result = trainer.train()
    trainer.save_model(str(destination / "adapter"))
    tokenizer.save_pretrained(str(destination / "adapter"))
    return result