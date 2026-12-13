import json
from pathlib import Path

import pandas as pd

from src.utils.helpers import ensure_directory


SYSTEM_PROMPT = (
    "You are an e-commerce customer support assistant. Help customers with "
    "orders, payments, refunds, deliveries, subscriptions and account-related "
    "questions. Provide clear, polite and relevant answers. Do not invent "
    "customer information."
)


def prepare_conversations(input_path: str, output_path: str) -> int:
    input_path = Path(input_path)
    output_path = Path(output_path)
    ensure_directory(output_path.parent)

    data = pd.read_csv(input_path)
    if not {"instruction", "response"}.issubset(data.columns):
        raise ValueError("The dataset must contain instruction and response columns")

    count = 0
    with output_path.open("w", encoding="utf-8") as output_file:
        for _, row in data.iterrows():
            instruction = str(row["instruction"]).strip()
            response = str(row["response"]).strip()
            if not instruction or not response:
                continue

            conversation = {
                "instruction": instruction,
                "response": response,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": instruction},
                    {"role": "assistant", "content": response},
                ],
            }
            output_file.write(json.dumps(conversation, ensure_ascii=False) + "\n")
            count += 1

    return count