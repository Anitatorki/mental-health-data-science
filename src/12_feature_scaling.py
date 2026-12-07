"""
Day 14: Feature scaling and standardization.

Compare K-nearest-neighbours models with no scaling, StandardScaler,
and MinMaxScaler. All preprocessing is fitted inside a Pipeline so each
cross-validation fold learns scaling parameters from its training data only.

Educational synthetic-data example; not a clinical tool.
"""

from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "mental_health_synthetic.csv"
FEATURES = ["sleep_hours", "exercise_days_per_week", "work_study_hours"]
TARGET = "wellbeing_score"


def rmse(actual, predicted):
    return mean_squared_error(actual, predicted) ** 0.5


def build_pipeline(scaler):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scaler is not None:
        steps.append(("scaler", scaler))
    steps.append(("model", KNeighborsRegressor(n_neighbors=5, weights="distance")))
    return Pipeline(steps)


def main():
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES]
    y = df[TARGET]

    # Reserve the final test set. Do not use it to choose preprocessing.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    candidates = {
        "No scaling": build_pipeline(None),
        "StandardScaler": build_pipeline(StandardScaler()),
        "MinMaxScaler": build_pipeline(MinMaxScaler()),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    rows = []

    for name, pipeline in candidates.items():
        scores = -cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="neg_root_mean_squared_error",
        )
        rows.append({"Preprocessing": name, "Mean CV RMSE": scores.mean(),
                     "CV RMSE std": scores.std()})

    results = pd.DataFrame(rows).sort_values("Mean CV RMSE")
    print("Five-fold CV results (lower RMSE is better):")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.3f}"))

    best_name = results.iloc[0]["Preprocessing"]
    best_model = candidates[best_name]
    best_model.fit(X_train, y_train)
    predictions = best_model.predict(X_test)

    print(f"\nSelected preprocessing: {best_name}")
    print(f"Held-out test RMSE: {rmse(y_test, predictions):.3f}")
    print(f"Held-out test MAE: {mean_absolute_error(y_test, predictions):.3f}")
    print("\nScaling changes feature units, not the underlying observations.")
    print("Fit scalers on training data only; the Pipeline prevents leakage.")
    print("Synthetic data: this exercise has no clinical interpretation.")


if __name__ == "__main__":
    main()
