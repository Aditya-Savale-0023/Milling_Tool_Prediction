"""Train the milling tool-wear models and write everything the web app needs.

    python train.py                       # uses ./mill.mat
    python train.py --mat path/to/mill.mat
    python train.py --no-tune             # skip hyper-parameter tuning (faster)

Outputs (folder ./artifacts):
    milling_models.joblib      regression + classification pipelines trained on all labelled runs
    report.json                everything the dashboard shows (metrics, predictions, importances ...)
    sample_features.csv        features of every labelled run (for the "try a sample run" button)
    sample_run.csv             one raw run as CSV, to test the upload form
    *_model_comparison.csv     the two model tables
"""
import argparse
import collections
import datetime
import json
import os
import shutil
import time
import warnings

os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import scipy.io as sio
import sklearn
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, RandomizedSearchCV

import milling_core as mc

np.seterr(all="ignore")
RANDOM_STATE = 42
N_SELECTED_FEATURES = 15
WEAR_BIN_EDGES = [0.2, 0.4]                     # VB (mm): Healthy < 0.2 <= Worn < 0.4 <= Severe
WEAR_LABELS = ["Healthy", "Worn", "Severe"]
N_CLASSES = len(WEAR_LABELS)
OUT_DIR = "artifacts"
CACHE_DIR = os.path.join(OUT_DIR, "_prep_cache")


# ------------------------------------------------------------------ metrics (from scratch, as in the notebook)
def regression_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_true - y_pred
    keep = np.abs(y_true) >= 0.05
    return {"R2": float(1 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2)),
            "RMSE": float(np.sqrt(np.mean(err ** 2))), "MAE": float(np.mean(np.abs(err))),
            "MedAE": float(np.median(np.abs(err))),
            "MAPE_%": float(100 * np.mean(np.abs(err[keep] / y_true[keep])))}


def confusion(y_true, y_pred):
    matrix = np.zeros((N_CLASSES, N_CLASSES), dtype=int)
    np.add.at(matrix, (np.asarray(y_true, int), np.asarray(y_pred, int)), 1)     # rows = true, cols = predicted
    return matrix


def classification_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, int), np.asarray(y_pred, int)
    cm = confusion(y_true, y_pred)
    tp = np.diag(cm)
    fp, fn = cm.sum(axis=0) - tp, cm.sum(axis=1) - tp
    precision, recall = tp / np.maximum(tp + fp, 1), tp / np.maximum(tp + fn, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    total, correct = cm.sum(), tp.sum()
    true_t, pred_t = cm.sum(axis=1), cm.sum(axis=0)
    denom = np.sqrt((total ** 2 - (pred_t ** 2).sum()) * (total ** 2 - (true_t ** 2).sum()))
    return {"Accuracy": float(correct / total), "Balanced_Acc": float(recall.mean()),
            "Precision_macro": float(precision.mean()), "Recall_macro": float(recall.mean()),
            "F1_macro": float(f1.mean()),
            "MCC": float((correct * total - (true_t * pred_t).sum()) / denom) if denom else 0.0,
            "Severe_error_rate": float(np.mean(np.abs(y_true - y_pred) >= 2)),
            "_per_class": {"precision": precision.tolist(), "recall": recall.tolist(), "f1": f1.tolist(),
                           "support": true_t.tolist()}}


# ------------------------------------------------------------------ data
def scalar(value):
    arr = np.asarray(value).ravel()
    return float(arr[0]) if arr.size else np.nan


def load_runs(mat_path):
    struct = sio.loadmat(mat_path)["mill"][0]
    runs = []
    for rec in struct:
        run = {c: np.asarray(rec[c]).ravel() for c in mc.CHANNELS}
        run.update(case=int(scalar(rec["case"])), run=int(scalar(rec["run"])), VB=scalar(rec["VB"]),
                   DOC=scalar(rec["DOC"]), feed=scalar(rec["feed"]), material=int(scalar(rec["material"])))
        runs.append(run)
    return runs


def loo_evaluate(estimator, X, y, groups, task):
    preds = np.empty(len(y), dtype=float if task == "regression" else int)
    proba = None
    t0 = time.time()
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        fitted = clone(estimator).fit(X.iloc[tr], y.iloc[tr])
        preds[te] = fitted.predict(X.iloc[te])
        if task == "classification" and hasattr(fitted, "predict_proba"):
            if proba is None:
                proba = np.full((len(y), N_CLASSES), np.nan)
            proba[np.ix_(te, fitted.classes_)] = fitted.predict_proba(X.iloc[te])
    return preds, proba, time.time() - t0


def evaluate_zoo(zoo, X, target, groups, task):
    shutil.rmtree(CACHE_DIR, ignore_errors=True)
    os.makedirs(CACHE_DIR, exist_ok=True)
    rows, oof, oof_proba = [], {}, {}
    for name, model in zoo.items():
        pipe = mc.make_pipeline(model, task=task, n_features=N_SELECTED_FEATURES, memory=CACHE_DIR)
        try:
            preds, proba, secs = loo_evaluate(pipe, X, target, groups, task)
        except Exception as error:
            print(f"  ! {name} skipped: {type(error).__name__}: {str(error)[:90]}")
            continue
        if task == "regression":
            metrics = regression_metrics(target, preds)
        else:
            metrics = classification_metrics(target, preds)
            metrics.pop("_per_class")
            metrics["ROC_AUC"] = (float(roc_auc_score(target, proba, multi_class="ovr", average="macro"))
                                  if proba is not None and not np.isnan(proba).any() else None)
        metrics["Seconds"] = secs
        rows.append({"Model": name, **metrics})
        oof[name], oof_proba[name] = preds, proba
        print(f"  {name:<24s} {secs:5.1f}s")
    shutil.rmtree(CACHE_DIR, ignore_errors=True)
    return pd.DataFrame(rows), oof, oof_proba


# ------------------------------------------------------------------ tuning
def tune(model_name, pipe, X, y, groups, n_iter):
    search = RandomizedSearchCV(pipe, mc.regression_search_space(model_name), n_iter=n_iter, cv=GroupKFold(4),
                                scoring="neg_root_mean_squared_error", random_state=RANDOM_STATE, refit=False)
    search.fit(X, y, groups=groups)
    return search.best_params_


def permutation_importance(pipe, X, y, groups, n_repeats=5):
    rng = np.random.default_rng(RANDOM_STATE)
    collected = collections.defaultdict(list)
    for tr, te in GroupKFold(4).split(X, y, groups):
        fitted = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
        X_te, y_te = X.iloc[te].copy(), y.iloc[te].values
        base = np.sqrt(np.mean((y_te - fitted.predict(X_te)) ** 2))
        for feature in mc.selected_feature_names(fitted):
            inc = []
            for _ in range(n_repeats):
                shuffled = X_te.copy()
                shuffled[feature] = rng.permutation(shuffled[feature].values)
                inc.append(np.sqrt(np.mean((y_te - fitted.predict(shuffled)) ** 2)) - base)
            collected[feature].append(np.mean(inc))
    series = pd.Series({f: float(np.mean(v)) for f, v in collected.items()}).sort_values(ascending=False)
    return [{"feature": k, "importance": v} for k, v in series.head(15).items()]


def clean(obj):
    """Make nested results JSON safe (numpy types, NaN -> None)."""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    return obj


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat", default="mill.mat")
    ap.add_argument("--no-tune", action="store_true")
    ap.add_argument("--tune-iter", type=int, default=15)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    if not os.path.exists(args.mat):
        raise SystemExit(f"{args.mat} not found. Put the NASA mill.mat next to train.py, or use --mat.")
    print("xgboost available:", mc.HAS_XGBOOST)
    if not mc.HAS_XGBOOST:
        print("  (pip install xgboost to include XGBoost in the comparison)")

    print("loading + feature extraction ...")
    runs = load_runs(args.mat)
    meta = pd.DataFrame([{k: r[k] for k in ["case", "run", "VB", "DOC", "feed", "material"]} for r in runs])
    features = pd.DataFrame([mc.extract_run_features(r) for r in runs])
    labelled = meta["VB"].notna().values
    X = features[labelled].reset_index(drop=True)
    y = meta.loc[labelled, "VB"].reset_index(drop=True)
    groups = meta.loc[labelled, "case"].reset_index(drop=True)
    meta_l = meta.loc[labelled].reset_index(drop=True)
    y_stage = pd.Series(np.digitize(y.values, WEAR_BIN_EDGES), name="stage")
    print(f"{len(runs)} runs, {len(X)} labelled, {X.shape[1]} features, {groups.nunique()} cases")

    # ---------------- regression
    print("\nregression models (leave-one-case-out):")
    reg_results, reg_oof, _ = evaluate_zoo(mc.build_regression_models(RANDOM_STATE), X, y, groups, "regression")
    reg_results = reg_results.sort_values("RMSE").reset_index(drop=True)
    reg_zoo = mc.build_regression_models(RANDOM_STATE)
    best_reg = [m for m in reg_results["Model"] if m != "Dummy (mean)"][0]
    reg_pipe = mc.make_pipeline(clone(reg_zoo[best_reg]), n_features=N_SELECTED_FEATURES)
    final_oof, tuned_params, tuning_note = reg_oof[best_reg], None, "default settings"
    if not args.no_tune:
        print(f"\ntuning {best_reg} ...")
        params = tune(best_reg, reg_pipe, X, y, groups, args.tune_iter)
        cand = clone(reg_pipe).set_params(**params)
        cand_oof, _, _ = loo_evaluate(cand, X, y, groups, "regression")
        d, t = regression_metrics(y, final_oof)["RMSE"], regression_metrics(y, cand_oof)["RMSE"]
        print(f"  RMSE default {d:.4f} vs tuned {t:.4f}")
        if t < d:
            reg_pipe, final_oof, tuned_params, tuning_note = cand, cand_oof, params, "tuned"
        else:
            tuning_note = "default settings (tuning did not help)"
    reg_metrics = regression_metrics(y, final_oof)
    print("final regressor:", best_reg, {k: round(v, 3) for k, v in reg_metrics.items()})
    importance = permutation_importance(reg_pipe, X, y, groups)

    # ---------------- classification
    print("\nclassification models (leave-one-case-out):")
    clf_results, clf_oof, clf_proba = evaluate_zoo(mc.build_classification_models(RANDOM_STATE), X, y_stage, groups,
                                                   "classification")
    clf_results = clf_results.sort_values(["F1_macro", "MCC"], ascending=False).reset_index(drop=True)
    best_clf = [m for m in clf_results["Model"] if m != "Dummy (most frequent)"][0]
    clf_metrics = classification_metrics(y_stage, clf_oof[best_clf])
    cm = confusion(y_stage, clf_oof[best_clf])
    print("final classifier:", best_clf, {k: round(v, 3) for k, v in clf_metrics.items() if k != "_per_class"})
    thresholded = classification_metrics(y_stage, np.digitize(final_oof, WEAR_BIN_EDGES))
    thresholded.pop("_per_class")

    # ---------------- final models on all labelled runs + artifacts
    print("\nfitting final models on all labelled runs ...")
    reg_pipe.set_params(memory=None)
    clf_pipe = mc.make_pipeline(clone(mc.build_classification_models(RANDOM_STATE)[best_clf]),
                                task="classification", n_features=N_SELECTED_FEATURES)
    deploy_reg, deploy_clf = clone(reg_pipe).fit(X, y), clone(clf_pipe).fit(X, y_stage)
    selected = mc.selected_feature_names(deploy_reg)

    bundle = {"regressor": deploy_reg, "classifier": deploy_clf, "regressor_name": best_reg,
              "classifier_name": best_clf, "feature_columns": list(X.columns),
              "wear_bin_edges": WEAR_BIN_EDGES, "wear_labels": WEAR_LABELS,
              "cv_metrics": {"regression": reg_metrics, "classification": {k: v for k, v in clf_metrics.items() if k != "_per_class"}},
              "sklearn_version": sklearn.__version__,
              "created": datetime.datetime.now().isoformat(timespec="seconds")}
    joblib.dump(bundle, os.path.join(OUT_DIR, "milling_models.joblib"))
    reg_results.to_csv(os.path.join(OUT_DIR, "regression_model_comparison.csv"), index=False)
    clf_results.to_csv(os.path.join(OUT_DIR, "classification_model_comparison.csv"), index=False)
    X.assign(case=meta_l["case"], run=meta_l["run"], VB=y).to_csv(os.path.join(OUT_DIR, "sample_features.csv"), index=False)
    example = runs[int(np.flatnonzero(labelled)[len(X) // 2])]
    n = len(example["smcAC"])
    pd.DataFrame({c: example[c][:n] for c in mc.CHANNELS}).to_csv(os.path.join(OUT_DIR, "sample_run.csv"), index=False)

    case_summary = meta_l.groupby("case").agg(n_runs=("run", "count"), VB_max=("VB", "max"), DOC=("DOC", "first"),
                                              feed=("feed", "first"), material=("material", "first")).reset_index()
    hist_counts, hist_edges = np.histogram(y, bins=20)
    spearman = X.apply(lambda col: col.corr(y, method="spearman")).dropna()
    top_corr = spearman.reindex(spearman.abs().sort_values(ascending=False).index)[:12]
    proba = clf_proba[best_clf]

    report = {
        "meta": {"created": bundle["created"], "n_runs": len(runs),
                 "n_labelled": int(len(X)), "n_cases": int(groups.nunique()), "n_features_total": int(X.shape[1]),
                 "n_features_selected": len(selected), "selected_features": selected,
                 "wear_bin_edges": WEAR_BIN_EDGES, "wear_labels": WEAR_LABELS,
                 "xgboost_available": mc.HAS_XGBOOST, "sklearn_version": sklearn.__version__,
                 "validation": "leave-one-case-out (a whole experiment case is held out each time)"},
        "regression": {"best_model": best_reg, "tuning": tuning_note, "tuned_params": {k: (float(v) if isinstance(v, (float, np.floating)) else (int(v) if isinstance(v, (int, np.integer)) else v)) for k, v in (tuned_params or {}).items()},
                       "metrics": reg_metrics, "results": reg_results.to_dict("records"), "importance": importance,
                       "predictions": [{"case": int(c), "run": int(r), "actual": float(a), "pred": float(p)}
                                       for c, r, a, p in zip(meta_l["case"], meta_l["run"], y, final_oof)]},
        "classification": {"best_model": best_clf, "metrics": {k: v for k, v in clf_metrics.items() if k != "_per_class"},
                           "per_class": clf_metrics["_per_class"], "confusion": cm.tolist(),
                           "results": clf_results.to_dict("records"), "regression_plus_thresholds": thresholded,
                           "stage_counts": np.bincount(y_stage, minlength=N_CLASSES).tolist(),
                           "predictions": [{"true": int(t), "pred": int(p)} for t, p in zip(y_stage, clf_oof[best_clf])],
                           "has_proba": proba is not None},
        "eda": {"vb_hist": {"counts": hist_counts.tolist(), "edges": hist_edges.tolist()},
                "cases": case_summary.to_dict("records"),
                "top_correlations": [{"feature": k, "spearman": float(v)} for k, v in top_corr.items()]},
        "samples": [{"index": i, "case": int(c), "run": int(r), "VB": float(v)}
                    for i, (c, r, v) in enumerate(zip(meta_l["case"], meta_l["run"], y))],
    }
    with open(os.path.join(OUT_DIR, "report.json"), "w") as fh:
        json.dump(clean(report), fh)
    print(f"\ndone. Artifacts in ./{OUT_DIR}/  ->  now run: python app.py")


if __name__ == "__main__":
    main()
