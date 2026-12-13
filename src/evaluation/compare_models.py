import json
from pathlib import Path
from typing import Iterable


def load_responses(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as response_file:
        for line in response_file:
            if line.strip():
                row = json.loads(line)
                if isinstance(row, dict):
                    rows.append(row)
    return rows


def compare_response_files(paths: Iterable[str | Path]) -> list[dict]:
    models = []
    for path in paths:
        response_path = Path(path)
        rows = load_responses(response_path)
        models.append({"model": response_path.stem, "responses": len(rows)})
    return models