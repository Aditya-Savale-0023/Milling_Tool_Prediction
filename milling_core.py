"""
milling_core.py
Feature extraction + leakage-safe preprocessing for the NASA milling tool-wear project.

Shared by the notebook, train.py and app.py. The saved .joblib models pickle the custom transformers
below, so this file must stay importable when the model is loaded.
"""
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import (SelectKBest, VarianceThreshold, f_regression, f_classif)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler

np.seterr(all="ignore")                  # constant signals give harmless divide-by-zero in a few statistics

CHANNELS = ["smcAC", "smcDC", "vib_table", "vib_spindle", "AE_table", "AE_spindle"]
SAMPLING_RATE_HZ = 250                    # NASA milling data: 250 Hz, ~9000 samples per run
SIGNAL_LIMIT_VOLTS = 20.0                 # sensors stay within about +/-10 V; larger values are corrupted samples
N_SPECTRAL_BANDS = 8
EPS = 1e-12
CONDITION_COLUMNS = ["DOC", "feed", "material", "DOC_x_feed"]    # cutting conditions: never removed by selection


# ------------------------------------------------------------------ 1. signal cleaning
def clean_signal(raw_signal, limit=SIGNAL_LIMIT_VOLTS):
    """Replace corrupted samples (non-finite or |x| > limit, e.g. 1e30) by linear interpolation.
    Returns the cleaned signal and the number of corrupted samples."""
    signal = np.asarray(raw_signal, dtype=float).ravel().copy()
    is_bad = ~np.isfinite(signal) | (np.abs(signal) > limit)
    n_bad = int(is_bad.sum())
    if n_bad and (~is_bad).sum() >= 2:
        index = np.arange(signal.size)
        signal[is_bad] = np.interp(index[is_bad], index[~is_bad], signal[~is_bad])
    elif n_bad:
        signal[is_bad] = 0.0
    return signal, n_bad


# ------------------------------------------------------------------ 2. feature extraction
def channel_features(signal, channel_name):
    """Time-domain and frequency-domain features of one cleaned signal."""
    s = np.asarray(signal, dtype=float).ravel()
    centred = s - s.mean()
    rms = np.sqrt(np.mean(s ** 2))
    abs_mean = np.mean(np.abs(s))
    peak = np.max(np.abs(s))
    f = {
        "mean": s.mean(), "std": s.std(), "rms": rms, "min": s.min(), "max": s.max(), "ptp": np.ptp(s),
        "skew": skew(s), "kurt": kurtosis(s),
        "crest_factor": peak / (rms + EPS),               # peak relative to average level
        "shape_factor": rms / (abs_mean + EPS),
        "impulse_factor": peak / (abs_mean + EPS),
        "p05": np.percentile(s, 5), "p95": np.percentile(s, 95),
        "iqr": np.percentile(s, 75) - np.percentile(s, 25),
        "zero_cross_rate": np.mean(np.diff(np.signbit(centred).astype(int)) != 0),
        "mean_abs_diff": np.mean(np.abs(np.diff(s))),     # roughness of the signal
        "saturation_fraction": np.mean(np.abs(s) >= 9.9),  # sensor clipping at ~10 V (happens at high wear)
    }
    # frequency domain: energy in 8 equal frequency bands + centroid, entropy, dominant frequency
    power = np.abs(np.fft.rfft(centred)) ** 2
    freqs = np.fft.rfftfreq(centred.size, d=1.0 / SAMPLING_RATE_HZ)
    total_power = power.sum() + EPS
    for i, band in enumerate(np.array_split(power, N_SPECTRAL_BANDS), start=1):
        f[f"band{i}_log"] = np.log1p(band.sum())
    prob = power / total_power
    f["spectral_centroid"] = np.sum(freqs * prob)
    f["spectral_entropy"] = -np.sum(prob * np.log2(prob + EPS)) / np.log2(prob.size)
    f["dominant_freq"] = freqs[np.argmax(power)]
    return {f"{channel_name}_{key}": float(value) for key, value in f.items()}


def extract_run_features(run):
    """All features of one milling run. `run` is a dict with the six channel arrays plus DOC, feed, material."""
    features = {}
    for channel in CHANNELS:
        cleaned, n_corrupt = clean_signal(run[channel])
        features.update(channel_features(cleaned, channel))
        features[f"{channel}_n_corrupt"] = n_corrupt
    features["ratio_vibspindle_vibtable_rms"] = features["vib_spindle_rms"] / (features["vib_table_rms"] + EPS)
    features["ratio_AEspindle_AEtable_rms"] = features["AE_spindle_rms"] / (features["AE_table_rms"] + EPS)
    features["DOC"] = float(run["DOC"])
    features["feed"] = float(run["feed"])
    features["material"] = float(run["material"])
    features["DOC_x_feed"] = float(run["DOC"]) * float(run["feed"])
    return features


# ------------------------------------------------------------------ 3. preprocessing transformers
class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip every feature to [Q1 - k*IQR, Q3 + k*IQR]; the limits are learned on the training data only."""
    def __init__(self, iqr_multiplier=3.0):
        self.iqr_multiplier = iqr_multiplier

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        q1, q3 = np.nanpercentile(arr, 25, axis=0), np.nanpercentile(arr, 75, axis=0)
        self.lower_ = q1 - self.iqr_multiplier * (q3 - q1)
        self.upper_ = q3 + self.iqr_multiplier * (q3 - q1)
        self.feature_names_in_ = np.asarray(getattr(X, "columns", [f"x{i}" for i in range(arr.shape[1])]), dtype=object)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object) if input_features is not None else self.feature_names_in_


class SafeSelectKBest(SelectKBest):
    """SelectKBest that caps k at the number of available features instead of raising an error."""
    def fit(self, X, y):
        original_k = self.k
        if original_k != "all" and original_k > np.shape(X)[1]:
            self.k = np.shape(X)[1]
        try:
            super().fit(X, y)
        finally:
            self.k = original_k
        return self


# ------------------------------------------------------------------ 4. pipeline factory
def _signal_columns(X):
    return [c for c in X.columns if c not in CONDITION_COLUMNS]


def _condition_columns(X):
    return [c for c in X.columns if c in CONDITION_COLUMNS]


def build_preprocessor(task="regression", n_features=20, winsorize=True, power_transform=True):
    """Two-branch ColumnTransformer (X must be a pandas DataFrame).

    signal branch   : median impute -> drop constant columns -> winsorise (IQR) -> keep the top-k features
                      -> Yeo-Johnson power transform (also standardises)
    condition branch: DOC, feed, material, DOC*feed are always kept (impute + standardise), because the
                      sensor signals only make sense relative to the cutting conditions.
    Everything is fitted on the training fold only, so there is no data leakage."""
    score_function = f_regression if task == "regression" else f_classif
    signal_steps = [("impute", SimpleImputer(strategy="median")),
                    ("drop_constant", VarianceThreshold(threshold=1e-12))]
    if winsorize:
        signal_steps.append(("winsorize", Winsorizer()))
    if n_features is not None:
        signal_steps.append(("select", SafeSelectKBest(score_func=score_function, k=n_features)))
    signal_steps.append(("power", PowerTransformer(method="yeo-johnson", standardize=True)) if power_transform
                        else ("scale", StandardScaler()))
    condition_steps = [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    return ColumnTransformer([("signal", Pipeline(signal_steps), _signal_columns),
                              ("conditions", Pipeline(condition_steps), _condition_columns)],
                             verbose_feature_names_out=False)


def make_pipeline(model, task="regression", memory=None, **preprocessor_kwargs):
    """Preprocessing + model in one pipeline. `memory` is a cache folder that lets many models share the
    same fitted preprocessing (a big speed-up when comparing many models)."""
    return Pipeline([("prep", build_preprocessor(task=task, **preprocessor_kwargs)), ("model", model)], memory=memory)


def selected_feature_names(fitted_pipeline):
    """Names of the features that reach the model."""
    return list(fitted_pipeline.named_steps["prep"].get_feature_names_out())


# ------------------------------------------------------------------ 5. XGBoost (optional dependency)
try:
    import xgboost as _xgb
    HAS_XGBOOST = True
except Exception:                                    # not installed: everything else still works
    _xgb = None
    HAS_XGBOOST = False


def make_xgb_regressor(**params):
    defaults = dict(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8,
                    random_state=42, n_jobs=1, verbosity=0)
    defaults.update(params)
    return _xgb.XGBRegressor(**defaults)


class XGBClassifierSafe(BaseEstimator, ClassifierMixin):
    """XGBClassifier that tolerates a training fold in which a wear stage is missing.

    Plain XGBClassifier insists on labels 0..K-1 without gaps, which breaks in leave-one-case-out folds
    that happen to contain no 'Severe' run. This wrapper re-encodes the labels internally and exposes the
    original ones through `classes_`."""
    def __init__(self, n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8,
                 colsample_bytree=0.8, random_state=42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state

    def fit(self, X, y):
        self.classes_, encoded = np.unique(np.asarray(y), return_inverse=True)
        self.model_ = _xgb.XGBClassifier(n_estimators=self.n_estimators, learning_rate=self.learning_rate,
                                         max_depth=self.max_depth, subsample=self.subsample,
                                         colsample_bytree=self.colsample_bytree, random_state=self.random_state,
                                         n_jobs=1, verbosity=0)
        self.model_.fit(X, encoded)
        return self

    def predict_proba(self, X):
        proba = self.model_.predict_proba(X)
        if proba.ndim == 1:                          # a single class seen in training
            proba = np.column_stack([1 - proba, proba])
        return proba

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


# ------------------------------------------------------------------ 6. model line-ups (shared by notebook and train.py)
def build_regression_models(random_state=42):
    """Regression models: baseline + the course algorithms + SVR, Random Forest, XGBoost, polynomial regression."""
    from collections import OrderedDict
    from sklearn.dummy import DummyRegressor
    from sklearn.linear_model import LinearRegression, SGDRegressor
    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.svm import SVR
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.tree import DecisionTreeRegressor
    from sklearn.ensemble import BaggingRegressor, AdaBoostRegressor, RandomForestRegressor
    zoo = OrderedDict()
    zoo["Dummy (mean)"] = DummyRegressor(strategy="mean")
    zoo["Linear (closed form)"] = LinearRegression()
    zoo["Linear (gradient descent)"] = SGDRegressor(penalty=None, learning_rate="invscaling", eta0=0.01,
                                                    max_iter=5000, tol=1e-6, random_state=random_state)
    zoo["Polynomial (degree 2)"] = Pipeline([("poly", PolynomialFeatures(degree=2, include_bias=False)),
                                             ("linear", LinearRegression())])
    zoo["KNN"] = KNeighborsRegressor(n_neighbors=5, weights="distance")
    zoo["Decision Tree"] = DecisionTreeRegressor(max_depth=4, min_samples_leaf=3, random_state=random_state)
    zoo["Bagging"] = BaggingRegressor(DecisionTreeRegressor(), n_estimators=100, random_state=random_state)
    zoo["AdaBoost"] = AdaBoostRegressor(DecisionTreeRegressor(max_depth=3), n_estimators=100, random_state=random_state)
    zoo["Random Forest"] = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=random_state)
    zoo["SVR (RBF)"] = SVR(C=3.0, epsilon=0.02, gamma="scale")
    if HAS_XGBOOST:
        zoo["XGBoost"] = make_xgb_regressor(random_state=random_state)
    return zoo


def build_classification_models(random_state=42):
    """Classification models: baseline + the course algorithms + SVC, Random Forest, XGBoost."""
    from collections import OrderedDict
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import BaggingClassifier, AdaBoostClassifier, RandomForestClassifier
    from sklearn.svm import SVC
    zoo = OrderedDict()
    zoo["Dummy (most frequent)"] = DummyClassifier(strategy="most_frequent")
    zoo["Logistic (softmax)"] = LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced")
    zoo["Naive Bayes"] = GaussianNB()
    zoo["LDA"] = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    zoo["QDA"] = QuadraticDiscriminantAnalysis(reg_param=0.5)
    zoo["KNN"] = KNeighborsClassifier(n_neighbors=7, weights="distance")
    zoo["Decision Tree"] = DecisionTreeClassifier(max_depth=4, min_samples_leaf=3, class_weight="balanced",
                                                  random_state=random_state)
    zoo["Bagging"] = BaggingClassifier(DecisionTreeClassifier(), n_estimators=100, random_state=random_state)
    zoo["AdaBoost"] = AdaBoostClassifier(DecisionTreeClassifier(max_depth=2), n_estimators=100,
                                         random_state=random_state)
    zoo["Random Forest"] = RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                  class_weight="balanced_subsample", random_state=random_state)
    zoo["SVC (RBF)"] = SVC(kernel="rbf", C=3.0, gamma="scale", probability=True, class_weight="balanced",
                           random_state=random_state)
    if HAS_XGBOOST:
        zoo["XGBoost"] = XGBClassifierSafe(random_state=random_state)
    return zoo


# ------------------------------------------------------------------ 7. tuning search space (regression)
def regression_search_space(model_name):
    """Hyper-parameter ranges for RandomizedSearchCV; the number of selected features is always tuned too."""
    from scipy.stats import loguniform, randint
    spaces = {
        "Linear (gradient descent)": {"model__eta0": loguniform(1e-4, 0.1)},
        "KNN": {"model__n_neighbors": randint(2, 15), "model__weights": ["uniform", "distance"]},
        "Decision Tree": {"model__max_depth": [2, 3, 4, 5, 6], "model__min_samples_leaf": randint(1, 10)},
        "Bagging": {"model__n_estimators": randint(50, 200), "model__max_samples": [0.6, 0.8, 1.0]},
        "AdaBoost": {"model__n_estimators": randint(50, 200), "model__learning_rate": loguniform(0.05, 1.0)},
        "Random Forest": {"model__max_features": [0.3, 0.5, 0.7, 1.0], "model__min_samples_leaf": randint(1, 8),
                          "model__max_depth": [None, 4, 6, 8]},
        "SVR (RBF)": {"model__C": loguniform(0.1, 100), "model__gamma": loguniform(1e-3, 0.3),
                      "model__epsilon": loguniform(0.005, 0.1)},
        "XGBoost": {"model__n_estimators": randint(100, 400), "model__learning_rate": loguniform(0.01, 0.2),
                    "model__max_depth": [2, 3, 4, 5], "model__subsample": [0.6, 0.8, 1.0],
                    "model__colsample_bytree": [0.5, 0.8, 1.0]},
    }
    space = dict(spaces.get(model_name, {}))
    space["prep__signal__select__k"] = [5, 10, 15, 20, 30]
    return space
