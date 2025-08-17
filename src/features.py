import pandas as pd

def load_nhanes(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[(df["calories"] > 500) & (df["calories"] < 5000)].copy()
    df["height_m"] = df["height"] / 100.0
    df["bmi"] = df["weight"] / (df["height_m"] ** 2)
    if "gender" in df.columns:
        df = pd.get_dummies(df, columns=["gender"], drop_first=True)
    return df

def split_xy(df: pd.DataFrame):
    feats = ["age", "height", "weight", "bmi"] + [c for c in df.columns if c.startswith("gender_")]
    X = df[feats]
    y = df["calories"]
    return X, y 