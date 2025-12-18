import pandas as pd


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create return, volatility, volume, and momentum features
    from OHLCV stock data.

    Assumes dataframe is sorted by Date.
    """
    df = df.copy()

    # Returns
    df["return_1d"] = df["Close"].pct_change()
    df["return_5d"] = df["Close"].pct_change(5)

    # Volatility
    df["volatility_5d"] = df["return_1d"].rolling(5).std()
    df["volatility_10d"] = df["return_1d"].rolling(10).std()

    # Volume
    df["volume_change"] = df["Volume"].pct_change()

    # Momentum
    df["momentum_10"] = df["Close"] - df["Close"].shift(10)

    return df
