import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from preprocessing import ROOT, TARGET, input_path, make_pipeline

def metrics(actual, predicted):
    return {"MAE": float(mean_absolute_error(actual, predicted)),
            "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
            "R2": float(r2_score(actual, predicted))}

def main():
    development = pd.read_csv(input_path("train-test.csv"))
    validation = pd.read_csv(input_path("validation.csv"))
    charts = ROOT / "outputs" / "charts"
    charts.mkdir(parents=True, exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    cutoff = "2025-09-01"
    train = development.loc[development.date < cutoff]
    holdout = development.loc[development.date >= cutoff]
    assert train.date.max() < holdout.date.min()
    models = {
        "Median baseline": DummyRegressor(strategy="median"),
        "Extra Trees": ExtraTreesRegressor(n_estimators=120, min_samples_leaf=12, max_features=0.9, random_state=42, n_jobs=4),
        "HistGradientBoosting": HistGradientBoostingRegressor(loss="absolute_error", max_iter=240, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=35, l2_regularization=2, random_state=42),
    }
    results = {}
    for name, model in models.items():
        pipeline = make_pipeline(model)
        pipeline.fit(train, train[TARGET])
        results[name] = metrics(holdout[TARGET], pipeline.predict(holdout))
        print(name, results[name], flush=True)
    selected = min(results, key=lambda name: results[name]["MAE"])
    final = make_pipeline(models[selected])
    final.fit(development, development[TARGET])
    joblib.dump(final, ROOT / "models" / "freight_rate.joblib", compress=3)
    def profile(frame):
        return {"rows": len(frame), "columns": len(frame.columns),
                "dtypes": frame.dtypes.astype(str).to_dict(),
                "missing": frame.isna().sum().to_dict(),
                "unique": frame.nunique().to_dict(),
                "duplicates": int(frame.duplicated().sum()),
                "duplicate_without_id": int(frame.drop(columns="load_id").duplicated().sum()),
                "invalid_weight": int((frame.weight <= 0).sum()),
                "date_min": frame.date.min(), "date_max": frame.date.max(),
                "numeric_summary": frame.select_dtypes("number").describe().to_dict()}
    y = development[TARGET]
    summary = {"cutoff": cutoff, "train_rows": len(train), "holdout_rows": len(holdout),
               "train_dates": [train.date.min(), train.date.max()],
               "holdout_dates": [holdout.date.min(), holdout.date.max()],
               "selected": selected, "metrics": results,
               "development": profile(development), "validation": profile(validation),
               "unseen_pickups": sorted(set(validation.pickup) - set(development.pickup)),
               "unseen_deliveries": sorted(set(validation.delivery) - set(development.delivery)),
               "distance_target_correlation": float(development.distance.corr(y)),
               "target_quantiles": y.quantile([.01,.25,.5,.75,.95,.99]).to_dict(),
               "target_iqr_high_outliers": int((y > y.quantile(.75) + 1.5*(y.quantile(.75)-y.quantile(.25))).sum())}
    (ROOT / "outputs" / "analysis.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame.from_dict(results, orient="index").rename_axis("model").to_csv(ROOT / "outputs" / "model_comparison.csv")
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].hist(y, bins=75, color="#176B75")
    axes[0].set(xlabel="Posted rate ($)", ylabel="Loads", title="Target distribution")
    axes[1].scatter(development.distance, y, s=3, alpha=.18, color="#176B75", rasterized=True)
    axes[1].set(xlabel="Distance (miles)", ylabel="Posted rate ($)", title="Distance and rate")
    fig.tight_layout()
    fig.savefig(charts / "eda_distribution.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    monthly = development.groupby(development.date.str[:7])[TARGET].mean()
    axes[0].plot(monthly.index, monthly.values, color="#176B75", marker="o")
    axes[0].tick_params(axis="x", rotation=50)
    axes[0].set(ylabel="Mean posted rate ($)", title="Monthly rates")
    for frame, label in [(development, "Development"), (validation, "Final validation")]:
        axes[1].hist(frame.market_index.dropna(), bins=45, density=True, alpha=.5, label=label)
    axes[1].set(xlabel="Market index", ylabel="Density", title="Market shift")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(charts / "eda_time_shift.png", dpi=160)
    plt.close(fig)
    print("Selected:", selected, flush=True)

if __name__ == "__main__":
    main()
