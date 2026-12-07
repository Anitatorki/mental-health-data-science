# Mental Health & Wellbeing Data Science

A practical data science project focused on mental health and wellbeing data.

## Goal

Build a portfolio-quality healthcare and psychology data science workflow from data preparation through analysis, visualization, and machine learning.

## Learning Path

1. Python and data preparation
2. Data cleaning and validation
3. Exploratory data analysis (EDA)
4. Descriptive and inferential statistics
5. Data visualization
6. Feature engineering
7. Machine learning
8. Model evaluation
9. Healthcare and psychology-focused interpretation
10. Reproducible reporting

## Project Principles

- Use public, synthetic, or appropriately de-identified datasets only.
- Do not include private patient information.
- Separate statistical findings from clinical interpretation.
- Document assumptions, limitations, and reproducibility steps.

## Tools

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- SciPy
- Scikit-learn
- Jupyter
- Git/GitHub

## Status

**Day 14 — Feature Scaling and Standardization**

Completed model reliability, cross-validation, and hyperparameter tuning. Day 14 compares K-nearest-neighbours regression with no scaling, `StandardScaler`, and `MinMaxScaler`. Preprocessing is kept inside a scikit-learn Pipeline to prevent data leakage during cross-validation.

Run the lesson with:

```bash
python src/12_feature_scaling.py
```

The dataset is synthetic. Results are for learning only; they do not establish causation or provide clinical conclusions.

Next: feature selection and reducing unnecessary predictors.
