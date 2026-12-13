import json
from pathlib import Path

from sklearn.model_selection import train_test_split

from src.utils.helpers import ensure_directory, write_jsonl


def split_jsonl(
    input_path: str,
    output_dir: str,
    train_size: float = 0.8,
    validation_size: float = 0.1,
    random_state: int = 42,
) -> dict[str, int]:
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    ensure_directory(output_dir)

    rows = []
    with input_path.open("r", encoding="utf-8") as input_file:
        for line in input_file:
            if line.strip():
                rows.append(json.loads(line))

    if not rows:
        raise ValueError(f"No records found in {input_path}")

    train_rows, remaining = train_test_split(
        rows,
        train_size=train_size,
        random_state=random_state,
        shuffle=True,
    )
    remaining_size = 1.0 - train_size
    validation_fraction = validation_size / remaining_size
    validation_rows, test_rows = train_test_split(
        remaining,
        train_size=validation_fraction,
        random_state=random_state,
        shuffle=True,
    )

    counts = {
        "train": write_jsonl(output_dir / "train.jsonl", train_rows),
        "validation": write_jsonl(output_dir / "validation.jsonl", validation_rows),
        "test": write_jsonl(output_dir / "test.jsonl", test_rows),
    }
    return counts