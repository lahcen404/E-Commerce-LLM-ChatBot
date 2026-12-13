import pandas as pd


def clean_support_dataset(input_path: str, output_path: str) -> pd.DataFrame:
    data = pd.read_csv(input_path)

    required_columns = {"instruction", "response"}
    missing = required_columns.difference(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    data = data.dropna(subset=["instruction", "response"]).copy()
    data["instruction"] = data["instruction"].astype(str).str.strip()
    data["response"] = data["response"].astype(str).str.strip()
    data = data[(data["instruction"] != "") & (data["response"] != "")]

    data.to_csv(output_path, index=False)
    return data