# calorie_model_analysis_v2.py — Focused Model for Calorie Prediction (Updated + Fixed Names + GBR)

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 📁 Create output folder
os.makedirs("figures", exist_ok=True)

# ⬆️ Load and clean dataset
df = pd.read_csv("nhanes_clean_dataset.csv")

# 🔍 Remove extreme outliers from target
calorie_filter = (df["calories"] > 500) & (df["calories"] < 5000)
df = df[calorie_filter].copy()

# ✨ Feature engineering: add BMI
df["height_m"] = df["height"] / 100
df["bmi"] = df["weight"] / (df["height_m"] ** 2)

# 💾 Save processed dataset
df.to_csv("nhanes_model_ready.csv", index=False)

# Define input features and target
X = df[["age", "height", "weight", "bmi"]]
y = df["calories"]

# Encode gender if available
if "gender" in df.columns:
    X = pd.concat([X, pd.get_dummies(df["gender"], prefix="gender", drop_first=True)], axis=1)

# Apply log transformation to target
y_log = np.log1p(y)

# Split and scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_log, test_size=0.2, random_state=42)

# Define models
models = {
    "Linear Regression V2": LinearRegression(),
    "Random Forest V2": RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting V2": GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred_log = model.predict(X_test)
    y_pred = np.expm1(y_pred_log)
    y_true = np.expm1(y_test)

    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    results.append({
        "Model": name,
        "R2": round(r2, 3),
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2)
    })

    # Clean file name
    filename = f"{name.lower().replace(' ', '_')}_calorie_pred_v2.png"

    # Plot predictions vs actual
    plt.figure(figsize=(6, 4))
    plt.scatter(y_true, y_pred, alpha=0.4)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
    plt.xlabel("Actual Calories")
    plt.ylabel("Predicted Calories")
    plt.title(f"{name} - Calorie Prediction")
    plt.tight_layout()
    plt.savefig(f"figures/{filename}")
    plt.close()

# Save results
results_df = pd.DataFrame(results)
print("\n📊 Updated Calorie Prediction Results:")
print(results_df)
results_df.to_csv("figures/calorie_model_results_v2.csv", index=False)

print("\n🚀 Done. New figures and results saved in /figures") 