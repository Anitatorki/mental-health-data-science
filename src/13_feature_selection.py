"""
Day 15: Feature selection with SelectKBest.

Compare a LinearRegression baseline using all predictors with pipelines
that select the top 2, 3, or 4 predictors using f_regression.
Imputation and selection stay inside each cross-validation fold.

Educational synthetic-data example; not a clinical tool.
"""

from pathlib import Path

import pandas as pd
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "mental_health_synthetic.csv"
)
FEATURES = [
    "age",
    "sleep_hours",
    "stress_score",
    "exercise_days_per_week",
    "work_study_hours",
]
TARGET = "wellbeing_score"


def rmse(actual, predicted):
    return mean_squared_error(actual, predicted) ** 0.5


def build_pipeline(k):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if k is not None:
        steps.append(("selection", SelectKBest(score_func=f_regression, k=k)))
    steps.append(("model", LinearRegression()))
    return Pipeline(steps)


def main():
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    # Descriptive univariate scores, calculated on training data only.
    imputer = SimpleImputer(strategy="median")
    X_train_imputed = imputer.fit_transform(X_train)
    selector = SelectKBest(score_func=f_regression, k="all")
    selector.fit(X_train_imputed, y_train)

    ranking = pd.DataFrame(
        {
            "Feature": FEATURES,
            "F-score": selector.scores_,
            "p-value": selector.pvalues_,
        }
    ).sort_values("F-score", ascending=False)

    print("Univariate feature ranking (training data only):")
    print(ranking.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    candidates = {
        "All features": build_pipeline(None),
        "Top 2 features": build_pipeline(2),
        "Top 3 features": build_pipeline(3),
        "Top 4 features": build_pipeline(4),
    }

    cv = KFold(n_splits=4, shuffle=True, random_state=42)
    rows = []

    for name, pipeline in candidates.items():
        scores = -cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="neg_root_mean_squared_error",
        )
        rows.append(
            {
                "Model": name,
                "Mean CV RMSE": scores.mean(),
                "CV RMSE std": scores.std(),
            }
        )

    results = pd.DataFrame(rows).sort_values("Mean CV RMSE")
    print("\nCross-validation results (lower RMSE is better):")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.3f}"))

    best_name = results.iloc[0]["Model"]
    best_model = candidates[best_name]
    best_model.fit(X_train, y_train)
    predictions = best_model.predict(X_test)

    print(f"\nSelected option: {best_name}")
    print(f"Held-out test RMSE: {rmse(y_test, predictions):.3f}")
    print(f"Held-out test MAE: {mean_absolute_error(y_test, predictions):.3f}")

    if "selection" in best_model.named_steps:
        selected_mask = best_model.named_steps["selection"].get_support()
        selected_features = [
            feature for feature, keep in zip(FEATURES, selected_mask) if keep
        ]
        print(f"Selected features: {selected_features}")
    else:
        print(f"Selected features: {FEATURES}")

    print("\nA high F-score is an association measure, not evidence of causation.")
    print("The dataset is small and synthetic; do not draw clinical conclusions.")


if __name__ == "__main__":
    main()
