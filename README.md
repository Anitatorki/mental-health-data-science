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

**Day 15 — Feature Selection**

Day 15 introduces univariate feature ranking with `SelectKBest` and `f_regression`. It compares a linear regression model using all predictors with pipelines selecting the top 2, 3, or 4 features. Imputation and feature selection are fitted inside each cross-validation fold to avoid data leakage.

Run the lesson with:

```bash
python src/13_feature_selection.py
```

The dataset is synthetic and contains only 20 rows. Results are for learning the workflow; they are not clinical evidence or conclusions about real people.

Next: regularization with Ridge and Lasso regression.
