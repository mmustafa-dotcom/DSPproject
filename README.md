# California Housing Price Prediction

Final Data Science Project. The project predicts the median house value of California districts (1990 U.S. Census) and tests three hypotheses about what drives prices.

## Data
- Source: 1990 U.S. Census, loaded with `sklearn.datasets.fetch_california_housing` (downloaded automatically).
- Original paper: Pace, R. K. and Barry, R. (1997), "Sparse Spatial Autoregressions", Statistics & Probability Letters, 33(3), 291-297.
- 20,640 districts, 8 predictors, target `MedHouseVal` (in units of $100,000). No missing values.

## Hypotheses
- **H1:** Median income is positively associated with house value.
- **H2:** Districts closer to major coastal cities have higher house values.
- **H3:** Non-linear ensemble models achieve significantly lower RMSE than linear regression.

## Pipeline
1. Data acquisition and metadata inspection
2. Exploratory data analysis (distributions, correlations, geographic map)
3. Processing: removal of censored target values ($500k cap), IQR outlier removal, feature engineering (haversine distances to LA/SF/San Diego/San Jose, bedroom ratio, log transforms)
4. Hypothesis tests: Spearman correlation, Welch t-test, paired t-test on CV folds
5. Models: Linear Regression, Ridge, Random Forest, Gradient Boosting (+ GridSearchCV)
6. Evaluation: 5-fold CV, hold-out test set, residual diagnostics, permutation importance

## Key results

| Model | Test RMSE | Test MAE | Test R2 |
|---|---|---|---|
| Tuned Gradient Boosting | 0.388 | 0.261 | 0.840 |
| Gradient Boosting | 0.401 | 0.273 | 0.829 |
| Random Forest | 0.416 | 0.278 | 0.816 |
| Linear Regression | 0.553 | 0.413 | 0.675 |
| Ridge | 0.553 | 0.413 | 0.675 |

- H1 supported: Spearman rho = 0.655 (p < 0.001)
- H2 supported: Spearman rho = -0.435 (p < 0.001); districts within 25 km of a major city average $224k vs $116k beyond 100 km
- H3 supported: ensemble models reduce RMSE by about 30% vs linear regression (paired t-test p < 0.001)

![Feature importance](figures/08_feature_importance.png)
![Geographic prices](figures/03_geographic_prices.png)

## How to run
```
pip install -r requirements.txt
python project.py
```
Plots are saved to `figures/` and result tables to `outputs/`. A fixed random seed (42) is used.

## Repository structure
```
project.py          main analysis script
requirements.txt    dependencies
README.md           this file
figures/            9 generated plots
outputs/            model_results.csv, feature_importance.csv
```