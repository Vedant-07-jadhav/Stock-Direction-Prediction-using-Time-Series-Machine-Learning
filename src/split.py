import pandas as pd
from typing import Tuple, List


def time_based_split(
    df: pd.DataFrame, split_date: str
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split dataframe into train and test sets based on date.
    """
    train = df[df["Date"] < split_date].copy()
    test = df[df["Date"] >= split_date].copy()
    return train, test

def walk_forward_splits(
    df: pd.DataFrame,
    start_year: int,
    end_year: int,
    test_window: int = 1
) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Generate walk-forward train/test splits.

    Each split trains on data up to year Y
    and tests on the next `test_window` years.
    """
    splits = []

    for year in range(start_year, end_year):
        train = df[df["Date"].dt.year <= year]
        test = df[
            (df["Date"].dt.year > year) &
            (df["Date"].dt.year <= year + test_window)
        ]

        if len(test) == 0:
            continue

        splits.append((train.copy(), test.copy()))

    return splits