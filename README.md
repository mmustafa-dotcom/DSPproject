# California Housing Price Prediction

Final Data Science Project. Predicts median house value of California districts (1990 census) and tests three hypotheses.

## Data
- Source: 1990 U.S. Census, via `sklearn.datasets.fetch_california_housing` (downloaded automatically).
- 20,640 districts, 8 predictors + target `MedHouseVal` (in $100,000).

## Hypotheses
- **H1:** Median income is positively associated with house value.
- **H2:** Districts closer to major coastal cities have higher house values.
- **H3:** Non-linear ensemble models achieve significantly lower RMSE than linear regression.

## Pipeline
1. Data acquisition and metadata inspection
2. EDA (distributions, correlations, geographic map)
3. Processing: remove censored target ($500k cap), IQR outlier removal, feature engineering (haversine distances to LA/SF/San Diego/San Jose, bedroom ratio, log transforms)
4. Hypothesis tests: Spearman correlation, Welch t-test, paired t-test on CV folds
5. Models: Linear Regression, Ridge, Random Forest, Gradient Boosting (+ GridSearchCV)
6. Evaluation: 5-fold CV, hold-out test (RMSE, MAE, R2), residual diagnostics, permutation importance

## Run
```bash
pip install -r requirements.txt
python project.py
```
Outputs: `figures/` (plots), `outputs/` (result tables).

## Structure
```
project.py
requirements.txt
README.md
figures/
outputs/
```
