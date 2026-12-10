"""
Final Data Science Project
Topic: Predicting median house values in California districts (1990 census)

Pipeline:
  1. Data acquisition
  2. Data exploration (EDA)
  3. Data processing + feature engineering
  4. Hypothesis testing
  5. Modeling + evaluation
  6. Interpretation (feature importance, residual analysis)

Hypotheses
  H1: Median income is positively associated with house value (Spearman correlation).
  H2: Districts closer to major coastal cities have higher house values.
  H3: Non-linear ensemble models achieve a significantly lower RMSE than linear regression.

Run:  python project.py
"""

import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

RANDOM_STATE = 42
FIG_DIR = "figures"
OUT_DIR = "outputs"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)


def save_fig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name), dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# 1. DATA ACQUISITION
# ---------------------------------------------------------------------------
print("=" * 70, "\n1. DATA ACQUISITION\n", "=" * 70, sep="")
housing = fetch_california_housing(as_frame=True)
df = housing.frame.copy()

print(f"Shape: {df.shape[0]} observations, {df.shape[1]} variables")
print("\nVariable descriptions (metadata):")
print(housing.DESCR.split("Data Set Characteristics:")[1][:1200])
print("\nData types:\n", df.dtypes)
print("\nMissing values:\n", df.isna().sum())
print("\nDescriptive statistics:\n", df.describe().T)

# ---------------------------------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS
# ---------------------------------------------------------------------------
print("\n" + "=" * 70, "\n2. EXPLORATORY DATA ANALYSIS\n", "=" * 70, sep="")

# 2.1 Target distribution
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
sns.histplot(df["MedHouseVal"], bins=50, kde=True, ax=ax[0])
ax[0].set_title("Distribution of MedHouseVal (x $100k)")
sns.boxplot(x=df["MedHouseVal"], ax=ax[1])
ax[1].set_title("Boxplot of MedHouseVal")
save_fig("01_target_distribution.png")

capped = (df["MedHouseVal"] >= 5.0).sum()
print(f"Rows where target is capped at 5.0 ($500k): {capped} ({capped / len(df):.1%})")

# 2.2 Correlation matrix
plt.figure(figsize=(9, 7))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation matrix (Pearson)")
save_fig("02_correlation_heatmap.png")

# 2.3 Geographic distribution of prices
plt.figure(figsize=(8, 7))
sc = plt.scatter(df["Longitude"], df["Latitude"], c=df["MedHouseVal"],
                 cmap="viridis", s=4, alpha=0.6)
plt.colorbar(sc, label="MedHouseVal (x $100k)")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("House values across California")
save_fig("03_geographic_prices.png")

# 2.4 Raw feature distributions
df.drop(columns="MedHouseVal").hist(bins=50, figsize=(12, 8))
plt.suptitle("Raw feature distributions")
save_fig("04_feature_histograms.png")

# ---------------------------------------------------------------------------
# 3. DATA PROCESSING & FEATURE ENGINEERING
# ---------------------------------------------------------------------------
print("\n" + "=" * 70, "\n3. DATA PROCESSING & FEATURE ENGINEERING\n", "=" * 70, sep="")

n_before = len(df)

# 3.1 Remove censored target values (house values were capped at $500k)
df = df[df["MedHouseVal"] < 5.0]

# 3.2 Remove extreme outliers using the IQR rule on skewed predictors
for col in ["AveRooms", "AveBedrms", "AveOccup", "Population"]:
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 3 * iqr, q3 + 3 * iqr  # 3*IQR = only extreme outliers
    df = df[(df[col] >= low) & (df[col] <= high)]

df = df.reset_index(drop=True)
print(f"Rows removed: {n_before - len(df)} ({(n_before - len(df)) / n_before:.1%}); remaining: {len(df)}")


# 3.3 Feature engineering
def haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance in km:
    d = 2R * arcsin( sqrt( sin^2(dphi/2) + cos(phi1)cos(phi2) sin^2(dlambda/2) ) )"""
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = phi2 - phi1
    dlmb = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlmb / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


MAJOR_CITIES = {
    "LosAngeles": (34.05, -118.24),
    "SanFrancisco": (37.77, -122.42),
    "SanDiego": (32.72, -117.16),
    "SanJose": (37.34, -121.89),
}
for city, (lat, lon) in MAJOR_CITIES.items():
    df[f"dist_{city}"] = haversine(df["Latitude"], df["Longitude"], lat, lon)

dist_cols = [c for c in df.columns if c.startswith("dist_")]
df["dist_nearest_city"] = df[dist_cols].min(axis=1)

df["bedroom_ratio"] = df["AveBedrms"] / df["AveRooms"]
df["log_income"] = np.log1p(df["MedInc"])
df["log_population"] = np.log1p(df["Population"])
df["log_dist_nearest_city"] = np.log1p(df["dist_nearest_city"])

FEATURES = [
    "MedInc", "log_income", "HouseAge", "AveRooms", "AveBedrms", "bedroom_ratio",
    "log_population", "AveOccup", "Latitude", "Longitude",
    "dist_nearest_city", "log_dist_nearest_city",
] + dist_cols
TARGET = "MedHouseVal"
print("Engineered features:", [f for f in FEATURES if f not in housing.feature_names])

# ---------------------------------------------------------------------------
# 4. HYPOTHESIS TESTING (H1, H2)
# ---------------------------------------------------------------------------
print("\n" + "=" * 70, "\n4. HYPOTHESIS TESTING\n", "=" * 70, sep="")

# H1: Spearman rank correlation, rho = 1 - 6*sum(d_i^2) / (n(n^2-1)) (no ties)
rho, p = stats.spearmanr(df["MedInc"], df[TARGET])
print(f"H1: Spearman rho(MedInc, MedHouseVal) = {rho:.3f}, p = {p:.2e}")
print("    ->", "Supported" if (rho > 0 and p < 0.05) else "Not supported")

# H2: negative association between distance to nearest major city and price
rho2, p2 = stats.spearmanr(df["dist_nearest_city"], df[TARGET])
print(f"H2: Spearman rho(dist_nearest_city, MedHouseVal) = {rho2:.3f}, p = {p2:.2e}")

# Complementary group test: near (<=25 km) vs far (>100 km), Welch's t-test
near = df.loc[df["dist_nearest_city"] <= 25, TARGET]
far = df.loc[df["dist_nearest_city"] > 100, TARGET]
t, p_t = stats.ttest_ind(near, far, equal_var=False)
print(f"    Welch t-test near(<=25km, n={len(near)}) vs far(>100km, n={len(far)}): "
      f"mean {near.mean():.2f} vs {far.mean():.2f}, t = {t:.2f}, p = {p_t:.2e}")
print("    ->", "Supported" if (rho2 < 0 and p2 < 0.05) else "Not supported")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
sns.scatterplot(x="MedInc", y=TARGET, data=df.sample(4000, random_state=RANDOM_STATE),
                alpha=0.4, ax=ax[0])
ax[0].set_title(f"H1: Income vs value (Spearman rho={rho:.2f})")
sns.scatterplot(x="dist_nearest_city", y=TARGET, data=df.sample(4000, random_state=RANDOM_STATE),
                alpha=0.4, ax=ax[1])
ax[1].set_title(f"H2: Distance to city vs value (rho={rho2:.2f})")
ax[1].set_xlabel("Distance to nearest major city (km)")
save_fig("05_hypotheses_h1_h2.png")

# ---------------------------------------------------------------------------
# 5. MODELING
# ---------------------------------------------------------------------------
print("\n" + "=" * 70, "\n5. MODELING\n", "=" * 70, sep="")

X = df[FEATURES]
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")

models = {
    # OLS: beta = (X^T X)^-1 X^T y, minimises sum (y_i - x_i^T beta)^2
    "Linear Regression": Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
    # Ridge: minimises ||y - X beta||^2 + alpha * ||beta||^2
    "Ridge": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]),
    # Bagging of decorrelated decision trees; prediction = average of trees
    "Random Forest": RandomForestRegressor(
        n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE),
    # Boosting: F_m(x) = F_{m-1}(x) + lr * h_m(x), h_m fitted on negative gradient of loss
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.1, max_depth=4, random_state=RANDOM_STATE),
}

kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_rmse = {}
for name, model in models.items():
    scores = -cross_val_score(model, X_train, y_train, cv=kf,
                              scoring="neg_root_mean_squared_error")
    cv_rmse[name] = scores
    print(f"{name:20s} CV RMSE = {scores.mean():.4f} +/- {scores.std():.4f}")

# 5.1 Hyperparameter tuning of the best-performing ensemble family
print("\nTuning Gradient Boosting (GridSearchCV)...")
grid = GridSearchCV(
    GradientBoostingRegressor(random_state=RANDOM_STATE),
    param_grid={
        "n_estimators": [200, 400],
        "learning_rate": [0.05, 0.1],
        "max_depth": [3, 5],
        "subsample": [0.8, 1.0],
    },
    cv=3, scoring="neg_root_mean_squared_error", n_jobs=-1,
)
grid.fit(X_train, y_train)
print("Best params:", grid.best_params_)
print(f"Best CV RMSE: {-grid.best_score_:.4f}")
models["Tuned Gradient Boosting"] = grid.best_estimator_
cv_rmse["Tuned Gradient Boosting"] = -cross_val_score(
    grid.best_estimator_, X_train, y_train, cv=kf, scoring="neg_root_mean_squared_error")

# 5.2 H3: paired t-test on fold RMSEs (same folds => paired)
print("\nH3: paired t-test on CV fold RMSE (Linear Regression vs ensemble models)")
for name in ["Random Forest", "Gradient Boosting", "Tuned Gradient Boosting"]:
    t, p = stats.ttest_rel(cv_rmse["Linear Regression"], cv_rmse[name])
    print(f"    Linear vs {name:24s}: t = {t:7.2f}, p = {p:.4f}")
print("    Note: with only 5 folds the test is indicative, not definitive.")

# 5.3 Final evaluation on held-out test set
print("\nFinal evaluation on test set")
rows = []
fitted = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    fitted[name] = pred
    rows.append({
        "Model": name,
        "CV_RMSE": cv_rmse[name].mean(),
        "Test_RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        "Test_MAE": mean_absolute_error(y_test, pred),
        "Test_R2": r2_score(y_test, pred),
    })
results = pd.DataFrame(rows).sort_values("Test_RMSE").reset_index(drop=True)
print(results.round(4).to_string(index=False))
results.to_csv(os.path.join(OUT_DIR, "model_results.csv"), index=False)

# Model comparison plot
plt.figure(figsize=(9, 4.5))
sns.boxplot(data=pd.DataFrame(cv_rmse), orient="h")
plt.xlabel("CV RMSE (x $100k)")
plt.title("5-fold cross-validated RMSE by model")
save_fig("06_model_comparison.png")

# ---------------------------------------------------------------------------
# 6. INTERPRETATION
# ---------------------------------------------------------------------------
print("\n" + "=" * 70, "\n6. INTERPRETATION\n", "=" * 70, sep="")

best_name = results.loc[0, "Model"]
best_model = models[best_name]
best_pred = fitted[best_name]
print(f"Best model: {best_name}")

# 6.1 Predicted vs actual + residuals
residuals = y_test - best_pred
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
ax[0].scatter(y_test, best_pred, s=6, alpha=0.4)
lims = [y_test.min(), y_test.max()]
ax[0].plot(lims, lims, "r--")
ax[0].set_xlabel("Actual")
ax[0].set_ylabel("Predicted")
ax[0].set_title("Predicted vs actual")
ax[1].scatter(best_pred, residuals, s=6, alpha=0.4)
ax[1].axhline(0, color="r", linestyle="--")
ax[1].set_xlabel("Predicted")
ax[1].set_ylabel("Residual")
ax[1].set_title("Residuals vs predicted")
stats.probplot(residuals, dist="norm", plot=ax[2])
ax[2].set_title("Residual Q-Q plot")
save_fig("07_best_model_diagnostics.png")

# 6.2 Permutation importance: drop in R^2 when a feature is shuffled
perm = permutation_importance(best_model, X_test, y_test, n_repeats=10,
                              random_state=RANDOM_STATE, n_jobs=-1)
imp = (pd.DataFrame({"feature": FEATURES, "importance": perm.importances_mean,
                     "std": perm.importances_std})
       .sort_values("importance", ascending=False))
print("\nTop permutation importances:\n", imp.head(10).round(4).to_string(index=False))
imp.to_csv(os.path.join(OUT_DIR, "feature_importance.csv"), index=False)

plt.figure(figsize=(8, 6))
top = imp.head(12).iloc[::-1]
plt.barh(top["feature"], top["importance"], xerr=top["std"])
plt.xlabel("Mean decrease in R^2 (permutation)")
plt.title(f"Feature importance ({best_name})")
save_fig("08_feature_importance.png")

# 6.3 Geographic error map
test_geo = df.loc[X_test.index]
plt.figure(figsize=(8, 7))
sc = plt.scatter(test_geo["Longitude"], test_geo["Latitude"], c=residuals,
                 cmap="coolwarm", s=6, vmin=-1.5, vmax=1.5)
plt.colorbar(sc, label="Residual (actual - predicted)")
plt.title("Where does the model make errors?")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
save_fig("09_geographic_residuals.png")

print("\nDone. Figures saved to ./figures, tables saved to ./outputs")
