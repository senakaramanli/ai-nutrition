import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

class CalorieRegressor:
    """Pipeline: StandardScaler + GBR; log1p target transform."""
    def __init__(self):
        self.scaler = StandardScaler()
        self.model = GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42
        )
        self.fitted_ = False

    def fit(self, X, y):
        y_log = np.log1p(y.values)
        Xs = self.scaler.fit_transform(X)
        self.model.fit(Xs, y_log)
        self.fitted_ = True
        return self

    def predict(self, X):
        assert self.fitted_, "Model not fitted"
        Xs = self.scaler.transform(X)
        y_log = self.model.predict(Xs)
        return np.expm1(y_log)

def evaluate(model: CalorieRegressor, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    return {"R2": r2, "MAE": mae, "RMSE": rmse}

def save(model: CalorieRegressor, path: str):
    joblib.dump(model, path) 