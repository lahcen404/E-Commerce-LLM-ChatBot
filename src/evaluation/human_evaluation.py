import pandas as pd


RATING_COLUMNS = [
    "Human_Correctness",
    "Human_Relevance",
    "Human_Clarity",
    "Human_Helpfulness",
]


def human_evaluation_summary(input_path: str) -> pd.DataFrame:
    evaluations = pd.read_csv(input_path)
    missing = set(RATING_COLUMNS).difference(evaluations.columns)
    if missing:
        raise ValueError(f"Missing human rating columns: {', '.join(sorted(missing))}")

    return evaluations[RATING_COLUMNS].mean().to_frame(name="average_score")