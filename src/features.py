import pandas as pd

def add_rul(df):
    max_cycle = df.groupby("engine_id")["cycle"].max().reset_index()
    max_cycle.columns = ["engine_id", "max_cycle"]

    df = df.merge(max_cycle, on="engine_id")
    df["RUL"] = df["max_cycle"] - df["cycle"]
    df.drop("max_cycle", axis=1, inplace=True)

    return df


def get_sensor_cols(df):
    return [c for c in df.columns if "sensor" in c]


def create_features(df):
    sensor_cols = get_sensor_cols(df)

    for col in sensor_cols[:10]:
        df[f"{col}_mean"] = df.groupby("engine_id")[col].transform(
            lambda x: x.rolling(5).mean()
        )
        df[f"{col}_std"] = df.groupby("engine_id")[col].transform(
            lambda x: x.rolling(5).std()
        )

    return df.fillna(0)