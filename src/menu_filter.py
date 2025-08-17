import pandas as pd

def load_food_db(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

def filter_menu(df: pd.DataFrame, target_cal: float, prefs: dict, tol: float = 0.12) -> pd.DataFrame:
    low = target_cal * (1 - tol)
    high = target_cal * (1 + tol)
    cur = df[(df["Calories"] >= low) & (df["Calories"] <= high)].copy()

    diet = (prefs or {}).get("diet")
    if diet:
        cur = cur[cur["Diet"].str.contains(diet, case=False, na=False)]

    for inc in (prefs.get("include") or []):
        cur = cur[cur.apply(lambda r: inc.lower() in str(r.values).lower(), axis=1)]
    for exc in (prefs.get("exclude") or []):
        cur = cur[~cur.apply(lambda r: exc.lower() in str(r.values).lower(), axis=1)]

    if "NutritionDensity" in cur.columns:
        cur["score"] = cur["NutritionDensity"]
    else:
        cur["score"] = -abs(cur["Calories"] - target_cal)
    return cur.sort_values("score", ascending=False).head(10) 