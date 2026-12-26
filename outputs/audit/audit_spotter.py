from pathlib import Path
import hashlib
import json
import subprocess
import sys
import numpy as np
import pandas as pd
import joblib
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from threadpoolctl import threadpool_limits

ROOT = Path(r"D:\spotter")
OUT = ROOT / "outputs" / "audit"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from preprocessing import CATEGORICAL, NUMERIC, make_pipeline, engineer
import score

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def metrics(y, pred):
    error = np.asarray(pred) - np.asarray(y)
    return {"rows": len(y), "MAE": float(mean_absolute_error(y, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
            "R2": float(r2_score(y, pred)) if len(y) > 1 else None,
            "bias_pred_minus_actual": float(error.mean()),
            "median_absolute_error": float(np.median(np.abs(error))),
            "p95_absolute_error": float(np.quantile(np.abs(error), .95))}

def city_status(frame, train):
    pickup_unseen = ~frame.pickup.isin(train.pickup.unique())
    delivery_unseen = ~frame.delivery.isin(train.delivery.unique())
    return np.select([pickup_unseen & delivery_unseen, pickup_unseen, delivery_unseen],
                     ["both unseen", "pickup unseen", "delivery unseen"], default="both known")

def pipeline_for(model, encoding):
    pipeline = make_pipeline(clone(model))
    if encoding == "one-hot":
        cat = pipeline.named_steps["preprocess"].transformers[1][1]
        cat.set_params(encode=OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    return pipeline

def fit_evaluate(train, test, model, encoding):
    pipeline = pipeline_for(model, encoding)
    pipeline.fit(train, train.posted_rate)
    pred = pipeline.predict(test)
    return pipeline, pred, metrics(test.posted_rate, pred)

def groups(frame, key, values):
    results = []
    for name, sub in frame.assign(segment=values).groupby("segment", observed=True, dropna=False):
        results.append({"dimension": key, "segment": str(name), **metrics(sub.posted_rate, sub.predicted_rate)})
    return results

def main():
    protected = [ROOT / "score.py", ROOT / "validation_predictions.csv",
                 ROOT / "models" / "freight_rate.joblib",
                 ROOT / "reports" / "ML_Engineer_Assessment_Report.pdf",
                 ROOT / "outputs" / "december_predictions.csv",
                 ROOT / "outputs" / "charts" / "candidate_december.png",
                 *sorted((ROOT / "data").glob("*.csv"))]
    before = {p.relative_to(ROOT).as_posix(): sha256(p) for p in protected}
    development = pd.read_csv(ROOT / "data" / "train-test.csv")
    validation = pd.read_csv(ROOT / "data" / "validation.csv")
    template = pd.read_csv(ROOT / "data" / "validation-predictions-template.csv")
    original_december = pd.read_csv(ROOT / "data" / "december-chart-inputs.csv")
    submitted = pd.read_csv(ROOT / "validation_predictions.csv")
    december = pd.read_csv(ROOT / "outputs" / "december_predictions.csv")
    saved = joblib.load(ROOT / "models" / "freight_rate.joblib")
    model = saved.named_steps["model"]
    train = development[development.date < "2025-09-01"].copy()
    holdout = development[development.date >= "2025-09-01"].copy()
    assert train.date.max() < holdout.date.min() < validation.date.min()
    raw_features = ["pickup", "delivery", "equipment", "distance", "weight", "date"]
    features = engineer(development)
    altered = development.copy()
    for column in set(development.columns) - set(raw_features):
        altered[column] = None
    pd.testing.assert_frame_equal(features, engineer(altered))
    assert list(saved.named_steps["preprocess"].feature_names_in_) == list(features.columns)
    assert set(features.columns) == set(CATEGORICAL + NUMERIC)
    assert train.load_id.is_unique and holdout.load_id.is_unique and validation.load_id.is_unique
    assert not set(train.load_id) & set(holdout.load_id)
    assert not set(development.load_id) & set(validation.load_id)
    reproduced = pd.Series(saved.predict(validation), index=validation.load_id).reindex(template.load_id).to_numpy()
    dec_reproduced = saved.predict(original_december)
    assert submitted.load_id.equals(template.load_id)
    assert set(template.load_id) == set(validation.load_id)
    score.validate_predictions(submitted)
    score.validate_december(december)
    pd.testing.assert_frame_equal(december.drop(columns="predicted_rate"), original_december.drop(columns="predicted_rate"))
    assert np.allclose(reproduced, submitted.predicted_rate, rtol=0, atol=1e-8)
    assert np.allclose(dec_reproduced, december.predicted_rate, rtol=0, atol=1e-8)
    report = {"versions": {"python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__},
              "saved_model_type": type(model).__name__, "model_params": model.get_params(),
              "raw_features": raw_features, "engineered_features": list(features.columns),
              "excluded_fields": sorted(set(development.columns) - set(raw_features)),
              "excluded_field_perturbation_passed": True,
              "validation_rows": len(submitted), "december_rows": len(december),
              "template_order_exact": True, "december_original_inputs_exact": True,
              "prediction_max_abs_difference": float(np.max(np.abs(reproduced - submitted.predicted_rate))),
              "december_max_abs_difference": float(np.max(np.abs(dec_reproduced - december.predicted_rate))),
              "validation_prediction_range": [float(submitted.predicted_rate.min()), float(submitted.predicted_rate.max())],
              "december_prediction_range": [float(december.predicted_rate.min()), float(december.predicted_rate.max())],
              "hashes_before": before}
    print("Saved prediction reproduction passed", flush=True)
    comparisons = []
    primary_pipeline, primary_pred, primary_metrics = fit_evaluate(train, holdout, model, "ordinal")
    original_metrics = json.loads((ROOT / "outputs" / "analysis.json").read_text())["metrics"]["HistGradientBoosting"]
    for metric in ["MAE", "RMSE", "R2"]:
        assert np.isclose(primary_metrics[metric], original_metrics[metric], rtol=0, atol=1e-8)
    prep = primary_pipeline.named_steps["preprocess"]
    train_engineered = engineer(train)
    for cat, learned in zip(CATEGORICAL, prep.named_transformers_["categorical"].named_steps["encode"].categories_):
        assert set(learned) == set(train_engineered[cat].dropna().unique())
    expected = train_engineered[NUMERIC].median().to_numpy()
    assert np.allclose(prep.named_transformers_["numeric"].statistics_, expected, equal_nan=True)
    report["train_only_preprocessing_verified"] = True
    report["primary_holdout_metrics_reproduced"] = True
    comparisons.append({"split": "Jan-Aug / Sep-Oct", "encoding": "ordinal", "train_rows": len(train), **primary_metrics})
    print("Primary ordinal", primary_metrics, flush=True)
    _, onehot_pred, onehot_metrics = fit_evaluate(train, holdout, model, "one-hot")
    comparisons.append({"split": "Jan-Aug / Sep-Oct", "encoding": "one-hot", "train_rows": len(train), **onehot_metrics})
    print("Primary one-hot", onehot_metrics, flush=True)
    early = development[development.date < "2025-07-01"].copy()
    later = development[(development.date >= "2025-07-01") & (development.date < "2025-09-01")].copy()
    for encoding in ["ordinal", "one-hot"]:
        _, _, result = fit_evaluate(early, later, model, encoding)
        comparisons.append({"split": "Jan-Jun / Jul-Aug", "encoding": encoding, "train_rows": len(early), **result})
        print("Secondary", encoding, result, flush=True)
    pd.DataFrame(comparisons).to_csv(OUT / "chronological_comparison.csv", index=False)
    residuals = holdout[["load_id", "pickup", "delivery", "distance", "equipment", "weight", "date", "posted_rate"]].copy()
    residuals["predicted_rate"] = primary_pred
    residuals["error_pred_minus_actual"] = primary_pred - residuals.posted_rate
    residuals["absolute_error"] = residuals.error_pred_minus_actual.abs()
    residuals["onehot_prediction"] = onehot_pred
    residuals["city_status"] = city_status(holdout, train)
    residuals.to_csv(OUT / "holdout_residuals.csv", index=False)
    top = residuals.nlargest(20, "absolute_error")
    top.to_csv(OUT / "top_20_absolute_errors.csv", index=False)
    report["top_20_squared_error_share"] = float(np.square(top.absolute_error).sum() / np.square(residuals.absolute_error).sum())
    report["holdout_error_quantiles"] = {str(q): float(residuals.absolute_error.quantile(q)) for q in [.5,.75,.9,.95,.99,1]}
    report["top_20_underpredicted_count"] = int((top.error_pred_minus_actual < 0).sum())
    report["holdout_city_counts"] = residuals.city_status.value_counts().to_dict()
    slices = []
    slices += groups(residuals, "actual rate ($)", pd.cut(residuals.posted_rate, [0,500,1000,2000,4000,6000,10000,np.inf], right=False))
    slices += groups(residuals, "distance (miles)", pd.cut(residuals.distance, [0,250,500,1000,1500,2000,np.inf], right=False))
    slices += groups(residuals, "equipment", residuals.equipment)
    slices += groups(residuals, "city status", residuals.city_status)
    slices += groups(residuals, "month", residuals.date.str[:7])
    slices += groups(residuals, "weight quality", np.where(residuals.weight.isna() | (residuals.weight <= 0), "missing/invalid", "valid"))
    pd.DataFrame(slices).to_csv(OUT / "error_segments.csv", index=False)

    # Withhold a deterministic set of development cities to simulate unseen endpoints.
    cities = sorted(set(train.pickup) | set(train.delivery))
    withheld = cities[::8]
    reduced = train[~train.pickup.isin(withheld) & ~train.delivery.isin(withheld)]
    report["stress_test_withheld_cities"] = withheld
    report["stress_test_training_rows"] = len(reduced)
    stress = holdout[["load_id", "posted_rate"]].copy()
    stress["city_status"] = city_status(holdout, reduced)
    stress_results = []
    for encoding in ["ordinal", "one-hot"]:
        _, pred, _ = fit_evaluate(reduced, holdout, model, encoding)
        stress["predicted_rate"] = pred
        stress_results += [{"encoding": encoding, **entry} for entry in groups(stress, "city status", stress.city_status)]
    pd.DataFrame(stress_results).to_csv(OUT / "unseen_city_stress_test.csv", index=False)
    final_status = pd.DataFrame({"load_id": validation.load_id, "city_status": city_status(validation, development),
                                 "predicted_rate": saved.predict(validation)})
    final_status.groupby("city_status").predicted_rate.agg(["count", "mean", "median", "min", "max"]).to_csv(OUT / "final_validation_city_coverage.csv")
    report["final_validation_city_counts"] = final_status.city_status.value_counts().to_dict()

    importance = permutation_importance(primary_pipeline, holdout[raw_features], holdout.posted_rate,
                                        scoring="neg_mean_absolute_error", n_repeats=5, random_state=42, n_jobs=1)
    importance_frame = pd.DataFrame({"feature": raw_features, "mean_MAE_increase": importance.importances_mean,
                                    "std_MAE_increase": importance.importances_std}).sort_values("mean_MAE_increase", ascending=False)
    importance_frame.to_csv(OUT / "permutation_importance.csv", index=False)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(residuals.posted_rate, residuals.predicted_rate, s=6, alpha=.3, color="#176b75")
    span = [0, max(residuals.posted_rate.max(), residuals.predicted_rate.max())]
    axes[0].plot(span, span, "--", color="#555555")
    axes[0].set(xlabel="Actual rate ($)", ylabel="Predicted rate ($)", title="Actual vs predicted")
    axes[1].scatter(residuals.posted_rate, residuals.error_pred_minus_actual, s=6, alpha=.3, color="#176b75")
    axes[1].axhline(0, color="#555555", linestyle="--")
    axes[1].set(xlabel="Actual rate ($)", ylabel="Predicted minus actual ($)", title="Holdout residuals")
    fig.tight_layout()
    fig.savefig(OUT / "residuals.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ordered = importance_frame.iloc[::-1]
    ax.barh(ordered.feature, ordered.mean_MAE_increase, xerr=ordered.std_MAE_increase, color="#176b75")
    ax.set(xlabel="Increase in MAE ($), five permutations", title="Holdout permutation importance")
    fig.tight_layout()
    fig.savefig(OUT / "permutation_importance.png", dpi=160)
    plt.close(fig)
    run = subprocess.run([sys.executable, "-B", str(ROOT / "score.py"), "--predictions", str(ROOT / "validation_predictions.csv"),
                          "--december-predictions", str(ROOT / "outputs" / "december_predictions.csv"),
                          "--output-dir", str(OUT / "scorer")], capture_output=True, text=True, check=True)
    (OUT / "scorer_output.txt").write_text(run.stdout + run.stderr)
    report["scorer_passed"] = True
    report["scorer_chart_exact_hash_match"] = sha256(OUT / "scorer" / "candidate_december.png") == before["outputs/charts/candidate_december.png"]
    report["hashes_after"] = {p.relative_to(ROOT).as_posix(): sha256(p) for p in protected}
    assert before == report["hashes_after"]
    report["protected_files_unchanged"] = True
    (OUT / "verification.json").write_text(json.dumps(report, indent=2, default=str))
    print("Audit complete", flush=True)

if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()


