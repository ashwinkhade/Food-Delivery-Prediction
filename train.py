"""
train.py
Trains Linear Regression and Random Forest models with cross-validation.
Selects the best model and saves it to /models.
"""

import os
import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def train_and_evaluate(X, y):
    """
    Benchmark Linear Regression vs Random Forest using 5-fold CV.
    Returns trained models, CV results, and test-set predictions.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest":     RandomForestRegressor(
                                 n_estimators=100,
                                 max_depth=15,
                                 min_samples_leaf=5,
                                 n_jobs=-1,
                                 random_state=42
                             ),
    }

    scoring   = ["neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"]
    cv_results = {}
    trained    = {}

    print("\n=== Cross-Validation Results (5-fold) ===")
    for name, model in models.items():
        cv = cross_validate(model, X_train, y_train, cv=5,
                            scoring=scoring, return_train_score=False)
        cv_results[name] = cv
        trained[name] = model.fit(X_train, y_train)

        mae  = -cv["test_neg_mean_absolute_error"].mean()
        rmse = -cv["test_neg_root_mean_squared_error"].mean()
        r2   =  cv["test_r2"].mean()
        print(f"\n{name}:")
        print(f"  MAE  = {mae:.2f} min")
        print(f"  RMSE = {rmse:.2f} min")
        print(f"  R²   = {r2:.4f}")

    # --- Test-set evaluation ---
    print("\n=== Test Set Evaluation ===")
    test_preds = {}
    for name, model in trained.items():
        preds = model.predict(X_test)
        test_preds[name] = preds
        mae  = mean_absolute_error(y_test, preds)
        rmse = mean_squared_error(y_test, preds, squared=False)
        r2   = r2_score(y_test, preds)
        print(f"\n{name}:")
        print(f"  MAE  = {mae:.2f} min")
        print(f"  RMSE = {rmse:.2f} min")
        print(f"  R²   = {r2:.4f}")

    return trained, cv_results, test_preds, X_test, y_test


def save_model(model, name="random_forest_model.pkl"):
    os.makedirs("models", exist_ok=True)
    path = os.path.join("models", name)
    joblib.dump(model, path)
    print(f"\nModel saved → {path}")


if __name__ == "__main__":
    import sys
    sys.path.append(".")
    from src.preprocess import preprocess_pipeline

    X, y, _ = preprocess_pipeline()
    trained, cv_results, test_preds, X_test, y_test = train_and_evaluate(X, y)
    save_model(trained["Random Forest"])
