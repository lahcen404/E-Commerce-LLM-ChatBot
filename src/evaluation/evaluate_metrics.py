import pandas as pd


def summarize_metrics(input_path: str, output_path: str) -> pd.DataFrame:
    metrics = pd.read_csv(input_path)
    if "Model" not in metrics.columns:
        raise ValueError("Metrics CSV must contain a Model column")

    metrics.to_csv(output_path, index=False)
    return metrics