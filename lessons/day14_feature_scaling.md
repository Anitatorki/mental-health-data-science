# Day 14 — Feature Scaling and Standardization

## Learning objectives
By the end of this lesson, you should be able to:
- Explain why features measured on different scales can distort distance-based models.
- Distinguish standardization from min-max scaling.
- Apply `StandardScaler` and `MinMaxScaler` safely.
- Avoid data leakage by fitting preprocessing only on training data.

## 1. Why scaling matters

Imagine a dataset with:
- sleep hours: roughly 4–10
- exercise days per week: 0–7
- work/study hours: roughly 0–60

A distance-based algorithm such as K-nearest neighbours calculates distances between rows. A feature with a much larger numeric range can dominate those distances. Scaling puts features on comparable numeric ranges.

Scaling is especially important for KNN, K-means, SVMs, and many gradient-based models. It is usually less important for decision trees and random forests.

## 2. Standardization

`StandardScaler` transforms each feature using:

`z = (x - mean) / standard_deviation`

The transformed feature has a mean near 0 and standard deviation near 1, based on the data used to fit the scaler. It does not force values into a fixed range.

## 3. Min-max scaling

`MinMaxScaler` typically maps each feature to the range 0–1:

`x_scaled = (x - minimum) / (maximum - minimum)`

It is sensitive to extreme values because the minimum and maximum determine the transformation.

## 4. Avoid data leakage

Never fit a scaler on the full dataset before splitting. That would allow information from the test set to influence preprocessing.

Use a scikit-learn `Pipeline`. During cross-validation, each fold fits its own imputer and scaler using only that fold's training portion.

## 5. Run the exercise

From the repository root:

```bash
python src/12_feature_scaling.py
```

The script compares KNN with no scaling, standardization, and min-max scaling using five-fold cross-validation. It then evaluates the selected approach on a held-out test set.

## 6. Interpretation

- Lower RMSE indicates lower prediction error for this regression task.
- Scaling may improve KNN, but it is not guaranteed to do so on every dataset.
- Compare cross-validation results, then use the untouched test set once for a final estimate.
- The example uses synthetic wellbeing data and is for learning only. It is not a clinical tool and does not support causal or clinical conclusions.

## Practice questions

1. Why might work/study hours dominate KNN distances if features are not scaled?
2. What is the key difference between `StandardScaler` and `MinMaxScaler`?
3. Why must the scaler be fitted only on training data?
4. Which model families are generally less sensitive to feature scaling?
5. If scaling makes the test score worse, should you automatically keep it? Explain.

## Mini-challenge

Change `n_neighbors=5` to 3 and then 9. Compare the CV RMSE for all three preprocessing choices. Record which combination performs best and explain why the result is specific to this dataset and split.
