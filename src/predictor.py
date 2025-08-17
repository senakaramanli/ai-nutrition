import joblib
import pandas as pd
from .trainer import CalorieRegressor

def load_model(path: str) -> CalorieRegressor:
    return joblib.load(path)

def build_feature_row(age: int, height: float, weight: float, gender: str | None = None) -> pd.DataFrame:
    height_m = height / 100.0
    bmi = weight / (height_m ** 2)
    row = {"age": age, "height": height, "weight": weight, "bmi": bmi}
    if gender:
        # Add gender_male column (drop_first=True means male=1, female=0)
        row["gender_male"] = 1 if gender.lower() == "male" else 0
    else:
        row["gender_male"] = 0
    return pd.DataFrame([row]).fillna(0) 