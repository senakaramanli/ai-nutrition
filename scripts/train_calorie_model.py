import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from src.features import load_nhanes, split_xy
from src.trainer import CalorieRegressor, evaluate, save
from src.config import DATA_NHANES, MODEL_PATH, FIG_DIR

os.makedirs(FIG_DIR, exist_ok=True)
df = load_nhanes(DATA_NHANES)
X, y = split_xy(df)

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

model = CalorieRegressor().fit(X_tr, y_tr)
metrics = evaluate(model, X_te, y_te)
print("Metrics:", metrics)

y_pred = model.predict(X_te)
plt.figure(figsize=(6,4))
plt.scatter(y_te, y_pred, alpha=0.4)
m = [min(y_te.min(), y_pred.min()), max(y_te.max(), y_pred.max())]
plt.plot(m, m)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("GBR - Calorie Prediction")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/gbr_calorie_pred.png")
save(model, MODEL_PATH)
print(f"Saved model → {MODEL_PATH}") 