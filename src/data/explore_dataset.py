import pandas as pd


def dataset_summary(data: pd.DataFrame) -> dict:
    return {
        "rows": len(data),
        "columns": list(data.columns),
        "missing_values": data.isna().sum().to_dict(),
    }