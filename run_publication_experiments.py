import os
import json
import time
import warnings
import random
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold, train_test_split, cross_validate, cross_val_predict
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, roc_curve, precision_recall_curve
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import optuna
from deap import base, creator, tools
import shap

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

os.makedirs("figures", exist_ok=True)
os.makedirs("models", exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
})

def engineer_network_features(df: pd.DataFrame) -> pd.DataFrame:
    X = df.copy()
    eps = 1e-6

    num_cols = X.select_dtypes(include=[np.number]).columns
    X[num_cols] = X[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    X["total_bytes"] = X["sbytes"] + X["dbytes"]
    X["total_pkts"] = X["spkts"] + X["dpkts"]
    X["bytes_ratio"] = (X["sbytes"] + 1.0) / (X["dbytes"] + 1.0)
    X["pkts_ratio"] = (X["spkts"] + 1.0) / (X["dpkts"] + 1.0)
    X["bytes_per_pkt_src"] = X["sbytes"] / (X["spkts"] + 1.0)
    X["bytes_per_pkt_dst"] = X["dbytes"] / (X["dpkts"] + 1.0)
    X["load_ratio"] = (X["sload"] + 1.0) / (X["dload"] + 1.0)
    X["loss_rate_src"] = X["sloss"] / (X["spkts"] + 1.0)
    X["loss_rate_dst"] = X["dloss"] / (X["dpkts"] + 1.0)
    X["tcp_handshake_ratio"] = X["synack"] / (X["tcprtt"] + eps)
    X["zero_reply_flag"] = (X["dpkts"] == 0).astype(np.float32)

    for col in ["sbytes", "dbytes", "sload", "dload", "rate", "dur", "sinpkt", "dinpkt", "sjit", "djit"]:
        if col in X.columns:
            X[f"log1p_{col}"] = np.log1p(np.maximum(X[col].values, 0.0))

    return X

def build_preprocessor(X_df: pd.DataFrame) -> ColumnTransformer:
    cat_cols = X_df.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = [c for c in X_df.columns if c not in cat_cols]
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )

def eval_cv_fast(model, X_mat, y_vec, cv, cv_jobs=1):
    scores = cross_validate(
        model, X_mat, y_vec, cv=cv,
        scoring=["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"],
        n_jobs=cv_jobs,
    )
    return {
        "accuracy_mean": float(scores["test_accuracy"].mean()),
        "accuracy_std": float(scores["test_accuracy"].std()),
        "precision_mean": float(scores["test_precision"].mean()),
        "precision_std": float(scores["test_precision"].std()),
        "recall_mean": float(scores["test_recall"].mean()),
        "recall_std": float(scores["test_recall"].std()),
        "f1_mean": float(scores["test_f1"].mean()),
        "f1_std": float(scores["test_f1"].std()),
        "roc_auc_mean": float(scores["test_roc_auc"].mean()),
        "roc_auc_std": float(scores["test_roc_auc"].std()),
        "pr_auc_mean": float(scores["test_average_precision"].mean()),
        "pr_auc_std": float(scores["test_average_precision"].std()),
        "f1_folds": [float(v) for v in scores["test_f1"]],
    }

def main():
    t_global = time.time()
    results = {}

    print("STEP 1: DATA LOADING, DEDUPLICATION & STRICT 80/20 SPLIT")
    df_raw = pd.read_parquet("data/UNSW_NB15_training-set.parquet")
    df_ext_raw = pd.read_parquet("data/UNSW_NB15_testing-set.parquet")

    feat_cols_base = [c for c in df_raw.columns if c not in ["id", "attack_cat", "label"]]
    df_bin = df_raw[feat_cols_base + ["label"]].drop_duplicates().reset_index(drop=True)
    df_multi = df_raw[feat_cols_base + ["attack_cat", "label"]].drop_duplicates(subset=feat_cols_base + ["label"]).reset_index(drop=True)

    print(f"Raw training-set: {len(df_raw):,} | Unique binary flows: {len(df_bin):,}")
    print(f"Class balance: Normal={(df_bin['label']==0).mean()*100:.2f}%, Attack={(df_bin['label']==1).mean()*100:.2f}%")

    X_all = engineer_network_features(df_bin[feat_cols_base])
    y_all = df_bin["label"].values

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_all, y_all, test_size=0.20, stratify=y_all, random_state=SEED
    )
    print(f"Train: {len(X_train_df):,} | Holdout Test: {len(X_test_df):,} | Engineered features: {X_train_df.shape[1]}")

    df_ext_bin = df_ext_raw[feat_cols_base + ["label"]].drop_duplicates().reset_index(drop=True)
    X_ext_df = engineer_network_features(df_ext_bin[feat_cols_base])
    y_ext = df_ext_bin["label"].values
    print(f"Official External Test (deduplicated): {len(X_ext_df):,} (Normal={(y_ext==0).mean()*100:.2f}%, Attack={(y_ext==1).mean()*100:.2f}%)")

    preprocessor = build_preprocessor(X_train_df)
    X_train_enc = preprocessor.fit_transform(X_train_df)
    X_test_enc = preprocessor.transform(X_test_df)
    X_ext_enc = preprocessor.transform(X_ext_df)
    feature_names = [n.replace("num__", "").replace("cat__", "") for n in preprocessor.get_feature_names_out()]

    selector_lgb = LGBMClassifier(n_estimators=150, random_state=SEED, n_jobs=-1, verbose=-1)
    selector_lgb.fit(X_train_enc, y_train)
    importances = selector_lgb.feature_importances_
    nonzero_idx = np.where(importances > 0)[0]
    sorted_idx = nonzero_idx[np.argsort(importances[nonzero_idx])[::-1]]
    selected_idx = sorted_idx[:65]
    selected_names = [feature_names[i] for i in selected_idx]

    X_train = X_train_enc[:, selected_idx].astype(np.float32)
    X_test = X_test_enc[:, selected_idx].astype(np.float32)
    X_ext = X_ext_enc[:, selected_idx].astype(np.float32)
    print(f"Encoded features: {X_train_enc.shape[1]} -> Selected features: {X_train.shape[1]}")

    results["dataset"] = {
        "raw_rows": int(len(df_raw)),
        "unique_rows": int(len(df_bin)),
        "duplicates_removed": int(len(df_raw) - len(df_bin)),
        "train_rows": int(len(X_train)),
        "holdout_test_rows": int(len(X_test)),
        "official_ext_test_rows": int(len(X_ext)),
        "engineered_raw_features": int(X_train_df.shape[1]),
        "encoded_features": int(X_train_enc.shape[1]),
        "selected_features": int(X_train.shape[1]),
    }

    print("STEP 2: ENHANCED BASELINES (7 ALGORITHMS, 5-FOLD STRATIFIED CV)")
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    baselines = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Decision Tree (CART)": DecisionTreeClassifier(random_state=SEED),
        "KNN (k=5)": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
        "Extra Trees": ExtraTreesClassifier(n_estimators=100, random_state=SEED, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingClassifier(random_state=SEED),
        "XGBoost": XGBClassifier(random_state=SEED, n_jobs=-1, tree_method="hist", eval_metric="logloss"),
        "LightGBM": LGBMClassifier(random_state=SEED, n_jobs=-1, verbose=-1),
    }

    baseline_results = {}
    for name, clf in baselines.items():
        t0 = time.time()
        res = eval_cv_fast(clf, X_train, y_train, cv5)
        res["time_s"] = round(time.time() - t0, 2)
        baseline_results[name] = res
        print(f"  {name:22s} | F1={res['f1_mean']:.4f} +/- {res['f1_std']:.4f} | Acc={res['accuracy_mean']:.4f} | Rec={res['recall_mean']:.4f} | AUC={res['roc_auc_mean']:.4f} | {res['time_s']}s")

    results["baselines"] = baseline_results

    print("STEP 3: EQUAL-BUDGET HPO (24 EVALUATIONS PER METHOD) ON XGBOOST & LIGHTGBM")
    BUDGET = 24
    cv_hpo = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    hpo_results = {}

    def score_xgb(params):
        clf = XGBClassifier(
            **params, random_state=SEED, n_jobs=-1, tree_method="hist", eval_metric="logloss"
        )
        scores = cross_validate(clf, X_train, y_train, cv=cv_hpo, scoring="f1", n_jobs=1)
        return float(scores["test_score"].mean())

    def score_lgb(params):
        clf = LGBMClassifier(**params, random_state=SEED, n_jobs=-1, verbose=-1)
        scores = cross_validate(clf, X_train, y_train, cv=cv_hpo, scoring="f1", n_jobs=1)
        return float(scores["test_score"].mean())

    print("\n[1/4] Grid Search (24 combinations each)...")
    t0 = time.time()
    best_s, best_p = -1.0, None
    grid_xgb_hist = []
    for n_est in [150, 250, 350]:
        for md in [6, 8]:
            for lr in [0.05, 0.1]:
                for col in [0.8, 1.0]:
                    p = {"n_estimators": n_est, "max_depth": md, "learning_rate": lr, "colsample_bytree": col}
                    s = score_xgb(p)
                    grid_xgb_hist.append(s)
                    if s > best_s:
                        best_s, best_p = s, p
    hpo_results["XGBoost_GridSearch"] = {"best_f1": best_s, "best_params": best_p, "time_s": round(time.time() - t0, 2), "history": grid_xgb_hist}
    print(f"  XGBoost GridSearch   : F1={best_s:.4f} in {hpo_results['XGBoost_GridSearch']['time_s']}s | {best_p}")

    t0 = time.time()
    best_s, best_p = -1.0, None
    grid_lgb_hist = []
    for n_est in [150, 300, 450]:
        for nl in [31, 63]:
            for lr in [0.05, 0.1]:
                for col in [0.8, 1.0]:
                    p = {"n_estimators": n_est, "num_leaves": nl, "learning_rate": lr, "colsample_bytree": col}
                    s = score_lgb(p)
                    grid_lgb_hist.append(s)
                    if s > best_s:
                        best_s, best_p = s, p
    hpo_results["LightGBM_GridSearch"] = {"best_f1": best_s, "best_params": best_p, "time_s": round(time.time() - t0, 2), "history": grid_lgb_hist}
    print(f"  LightGBM GridSearch  : F1={best_s:.4f} in {hpo_results['LightGBM_GridSearch']['time_s']}s | {best_p}")

    print("\n[2/4] Random Search (24 trials each)...")
    rng = np.random.RandomState(SEED)
    t0 = time.time()
    best_s, best_p = -1.0, None
    rs_xgb_hist = []
    for _ in range(BUDGET):
        p = {
            "n_estimators": int(rng.randint(150, 360)),
            "max_depth": int(rng.randint(4, 11)),
            "learning_rate": float(10 ** rng.uniform(-1.7, -0.7)),
            "subsample": float(rng.uniform(0.65, 1.0)),
            "colsample_bytree": float(rng.uniform(0.65, 1.0)),
            "min_child_weight": int(rng.randint(1, 10)),
            "reg_alpha": float(10 ** rng.uniform(-4, 0.5)),
            "reg_lambda": float(10 ** rng.uniform(-3, 1.0)),
        }
        s = score_xgb(p)
        rs_xgb_hist.append(s)
        if s > best_s:
            best_s, best_p = s, p
    hpo_results["XGBoost_RandomSearch"] = {"best_f1": best_s, "best_params": best_p, "time_s": round(time.time() - t0, 2), "history": rs_xgb_hist}
    print(f"  XGBoost RandomSearch : F1={best_s:.4f} in {hpo_results['XGBoost_RandomSearch']['time_s']}s")

    rng = np.random.RandomState(SEED + 1)
    t0 = time.time()
    best_s, best_p = -1.0, None
    rs_lgb_hist = []
    for _ in range(BUDGET):
        p = {
            "n_estimators": int(rng.randint(150, 460)),
            "num_leaves": int(rng.randint(20, 128)),
            "learning_rate": float(10 ** rng.uniform(-1.7, -0.7)),
            "subsample": float(rng.uniform(0.65, 1.0)),
            "colsample_bytree": float(rng.uniform(0.65, 1.0)),
            "min_child_samples": int(rng.randint(10, 80)),
            "reg_alpha": float(10 ** rng.uniform(-4, 0.5)),
            "reg_lambda": float(10 ** rng.uniform(-3, 1.0)),
        }
        s = score_lgb(p)
        rs_lgb_hist.append(s)
        if s > best_s:
            best_s, best_p = s, p
    hpo_results["LightGBM_RandomSearch"] = {"best_f1": best_s, "best_params": best_p, "time_s": round(time.time() - t0, 2), "history": rs_lgb_hist}
    print(f"  LightGBM RandomSearch: F1={best_s:.4f} in {hpo_results['LightGBM_RandomSearch']['time_s']}s")

    print("\n[3/4] Optuna TPE (24 trials each)...")
    t0 = time.time()
    opt_xgb_hist = []
    def obj_xgb(trial):
        p = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 360),
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 3.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
        s = score_xgb(p)
        opt_xgb_hist.append(s)
        return s

    study_xgb = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study_xgb.optimize(obj_xgb, n_trials=BUDGET)
    hpo_results["XGBoost_Optuna"] = {"best_f1": float(study_xgb.best_value), "best_params": study_xgb.best_params, "time_s": round(time.time() - t0, 2), "history": opt_xgb_hist}
    print(f"  XGBoost Optuna TPE   : F1={study_xgb.best_value:.4f} in {hpo_results['XGBoost_Optuna']['time_s']}s")

    t0 = time.time()
    opt_lgb_hist = []
    def obj_lgb(trial):
        p = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 460),
            "num_leaves": trial.suggest_int("num_leaves", 20, 128),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.65, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 80),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 3.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
        s = score_lgb(p)
        opt_lgb_hist.append(s)
        return s

    study_lgb = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study_lgb.optimize(obj_lgb, n_trials=BUDGET)
    hpo_results["LightGBM_Optuna"] = {"best_f1": float(study_lgb.best_value), "best_params": study_lgb.best_params, "time_s": round(time.time() - t0, 2), "history": opt_lgb_hist}
    print(f"  LightGBM Optuna TPE  : F1={study_lgb.best_value:.4f} in {hpo_results['LightGBM_Optuna']['time_s']}s")

    print("\n[4/4] Genetic Algorithm DEAP (24 evaluations each)...")
    if "FitnessMaxPub" not in creator.__dict__:
        creator.create("FitnessMaxPub", base.Fitness, weights=(1.0,))
    if "IndPub" not in creator.__dict__:
        creator.create("IndPub", list, fitness=creator.FitnessMaxPub)

    def run_deap(model_type="xgb"):
        random.seed(SEED)
        t0 = time.time()
        hist = []
        best_s, best_p = -1.0, None
        eval_count = [0]

        def decode(ind):
            if model_type == "xgb":
                return {
                    "n_estimators": int(np.clip(ind[0], 150, 360)),
                    "max_depth": int(np.clip(ind[1], 4, 10)),
                    "learning_rate": float(np.clip(ind[2], 0.02, 0.2)),
                    "subsample": float(np.clip(ind[3], 0.65, 1.0)),
                    "colsample_bytree": float(np.clip(ind[4], 0.65, 1.0)),
                    "min_child_weight": int(np.clip(ind[5], 1, 10)),
                }
            else:
                return {
                    "n_estimators": int(np.clip(ind[0], 150, 460)),
                    "num_leaves": int(np.clip(ind[1], 20, 128)),
                    "learning_rate": float(np.clip(ind[2], 0.02, 0.2)),
                    "subsample": float(np.clip(ind[3], 0.65, 1.0)),
                    "colsample_bytree": float(np.clip(ind[4], 0.65, 1.0)),
                    "min_child_samples": int(np.clip(ind[5], 10, 80)),
                }

        def evaluate(ind):
            nonlocal best_s, best_p
            p = decode(ind)
            s = score_xgb(p) if model_type == "xgb" else score_lgb(p)
            hist.append(s)
            eval_count[0] += 1
            if s > best_s:
                best_s, best_p = s, p
            return (s,)

        tb = base.Toolbox()
        if model_type == "xgb":
            tb.register("attr_0", random.randint, 150, 360)
            tb.register("attr_1", random.randint, 4, 10)
            tb.register("attr_5", random.randint, 1, 10)
        else:
            tb.register("attr_0", random.randint, 150, 460)
            tb.register("attr_1", random.randint, 20, 128)
            tb.register("attr_5", random.randint, 10, 80)
        tb.register("attr_2", random.uniform, 0.01, 0.2)
        tb.register("attr_3", random.uniform, 0.65, 1.0)
        tb.register("attr_4", random.uniform, 0.65, 1.0)
        tb.register("individual", tools.initCycle, creator.IndPub,
                    (tb.attr_0, tb.attr_1, tb.attr_2, tb.attr_3, tb.attr_4, tb.attr_5), n=1)
        tb.register("population", tools.initRepeat, list, tb.individual)
        tb.register("mate", tools.cxBlend, alpha=0.4)
        tb.register("mutate", tools.mutGaussian, mu=0, sigma=[40, 2, 0.02, 0.05, 0.05, 3], indpb=0.35)
        tb.register("select", tools.selTournament, tournsize=3)

        pop = tb.population(n=8)
        for ind in pop:
            ind.fitness.values = evaluate(ind)

        while eval_count[0] < BUDGET:
            offspring = list(map(tb.clone, tb.select(pop, len(pop))))
            for c1, c2 in zip(offspring[::2], offspring[1::2]):
                if random.random() < 0.7:
                    tb.mate(c1, c2)
                    del c1.fitness.values, c2.fitness.values
            for m in offspring:
                if random.random() < 0.4:
                    tb.mutate(m)
                    del m.fitness.values
            invalid = [ind for ind in offspring if not ind.fitness.valid]
            if not invalid:
                tb.mutate(offspring[0])
                del offspring[0].fitness.values
                invalid = [offspring[0]]
            for ind in invalid:
                if eval_count[0] >= BUDGET:
                    break
                ind.fitness.values = evaluate(ind)
            valid_off = [ind for ind in offspring if ind.fitness.valid]
            pop = tools.selBest(pop + valid_off, 8)

        return {"best_f1": best_s, "best_params": best_p, "time_s": round(time.time() - t0, 2), "history": hist}

    hpo_results["XGBoost_DEAP"] = run_deap("xgb")
    print(f"  XGBoost DEAP GA      : F1={hpo_results['XGBoost_DEAP']['best_f1']:.4f} in {hpo_results['XGBoost_DEAP']['time_s']}s")
    hpo_results["LightGBM_DEAP"] = run_deap("lgb")
    print(f"  LightGBM DEAP GA     : F1={hpo_results['LightGBM_DEAP']['best_f1']:.4f} in {hpo_results['LightGBM_DEAP']['time_s']}s")

    results["hpo_24_budget"] = hpo_results

    print("STEP 4: REPEATED 2x5 STRATIFIED CV (10 FOLDS) + STATISTICAL TESTS + ENSEMBLE")
    rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)

    best_xgb_key = max(["XGBoost_GridSearch", "XGBoost_RandomSearch", "XGBoost_Optuna", "XGBoost_DEAP"],
                       key=lambda k: hpo_results[k]["best_f1"])
    best_lgb_key = max(["LightGBM_GridSearch", "LightGBM_RandomSearch", "LightGBM_Optuna", "LightGBM_DEAP"],
                       key=lambda k: hpo_results[k]["best_f1"])

    best_xgb_params = hpo_results[best_xgb_key]["best_params"]
    best_lgb_params = hpo_results[best_lgb_key]["best_params"]

    candidates_10fold = {
        "XGBoost (Baseline)": XGBClassifier(random_state=SEED, n_jobs=-1, tree_method="hist", eval_metric="logloss"),
        "LightGBM (Baseline)": LGBMClassifier(random_state=SEED, n_jobs=-1, verbose=-1),
        "XGBoost (GridSearch)": XGBClassifier(**hpo_results["XGBoost_GridSearch"]["best_params"], random_state=SEED, n_jobs=-1, tree_method="hist", eval_metric="logloss"),
        "XGBoost (RandomSearch)": XGBClassifier(**hpo_results["XGBoost_RandomSearch"]["best_params"], random_state=SEED, n_jobs=-1, tree_method="hist", eval_metric="logloss"),
        "XGBoost (Optuna TPE)": XGBClassifier(**hpo_results["XGBoost_Optuna"]["best_params"], random_state=SEED, n_jobs=-1, tree_method="hist", eval_metric="logloss"),
        "XGBoost (DEAP GA)": XGBClassifier(**hpo_results["XGBoost_DEAP"]["best_params"], random_state=SEED, n_jobs=-1, tree_method="hist", eval_metric="logloss"),
        "LightGBM (GridSearch)": LGBMClassifier(**hpo_results["LightGBM_GridSearch"]["best_params"], random_state=SEED, n_jobs=-1, verbose=-1),
        "LightGBM (RandomSearch)": LGBMClassifier(**hpo_results["LightGBM_RandomSearch"]["best_params"], random_state=SEED, n_jobs=-1, verbose=-1),
        "LightGBM (Optuna TPE)": LGBMClassifier(**hpo_results["LightGBM_Optuna"]["best_params"], random_state=SEED, n_jobs=-1, verbose=-1),
        "LightGBM (DEAP GA)": LGBMClassifier(**hpo_results["LightGBM_DEAP"]["best_params"], random_state=SEED, n_jobs=-1, verbose=-1),
        "Ensemble (XGB+LGBM Tuned)": VotingClassifier(
            estimators=[
                ("xgb", XGBClassifier(**best_xgb_params, random_state=SEED, n_jobs=-1, tree_method="hist", eval_metric="logloss")),
                ("lgb", LGBMClassifier(**best_lgb_params, random_state=SEED, n_jobs=-1, verbose=-1)),
            ],
            voting="soft",
            weights=[1, 1],
            n_jobs=1,
        ),
    }

    rcv_results = {}
    for name, clf in candidates_10fold.items():
        res = eval_cv_fast(clf, X_train, y_train, rcv)
        rcv_results[name] = res
        print(f"  {name:28s} | F1={res['f1_mean']:.4f} +/- {res['f1_std']:.4f} | Acc={res['accuracy_mean']:.4f} | Rec={res['recall_mean']:.4f} | Prec={res['precision_mean']:.4f} | AUC={res['roc_auc_mean']:.4f}")

    champion_name = max(rcv_results.keys(), key=lambda k: rcv_results[k]["f1_mean"])
    champion_folds = np.array(rcv_results[champion_name]["f1_folds"])
    print(f"\n>>> CHAMPION SELECTED (10-fold CV): {champion_name} (F1 = {rcv_results[champion_name]['f1_mean']:.4f} +/- {rcv_results[champion_name]['f1_std']:.4f})")

    wilcoxon_tests = {}
    for name, res in rcv_results.items():
        if name == champion_name:
            continue
        other_folds = np.array(res["f1_folds"])
        diff = champion_folds - other_folds
        if np.allclose(diff, 0):
            stat, pval = 0.0, 1.0
        else:
            stat, pval = stats.wilcoxon(champion_folds, other_folds)
        wilcoxon_tests[name] = {
            "delta_f1": float(diff.mean()),
            "wilcoxon_stat": float(stat),
            "p_value": float(pval),
            "significant_005": bool(pval < 0.05),
        }
        sig = "p<0.05 (indicatif)" if pval < 0.05 else "p>=0.05"
        print(f"  Wilcoxon {champion_name} vs {name:26s}: delta={diff.mean():+.4f}, p={pval:.4f} [{sig}]")

    results["repeated_cv_10fold"] = rcv_results
    results["champion_name"] = champion_name
    results["wilcoxon_vs_champion"] = wilcoxon_tests

    print("STEP 5: THRESHOLD TUNING (OOF CV) & FINAL EVALUATION ON HOLDOUT + OFFICIAL TEST")
    champion_clf = candidates_10fold[champion_name]

    oof_proba = cross_val_predict(champion_clf, X_train, y_train, cv=cv5, method="predict_proba", n_jobs=1)[:, 1]
    thresholds = np.linspace(0.10, 0.90, 161)
    best_tau_f1, best_oof_f1 = 0.50, -1.0
    soc_tau_fpr5, soc_oof_rec = 0.50, -1.0

    for tau in thresholds:
        preds = (oof_proba >= tau).astype(int)
        f1_v = f1_score(y_train, preds)
        tn, fp, fn, tp = confusion_matrix(y_train, preds).ravel()
        fpr_v = fp / (fp + tn)
        rec_v = tp / (tp + fn)
        if f1_v > best_oof_f1:
            best_oof_f1, best_tau_f1 = f1_v, float(tau)
        if fpr_v <= 0.05 and rec_v > soc_oof_rec:
            soc_oof_rec, soc_tau_fpr5 = rec_v, float(tau)

    print(f"  Optimal F1 Threshold (OOF CV)       : tau = {best_tau_f1:.3f} (OOF F1 = {best_oof_f1:.4f})")
    print(f"  SOC Low-FPR Threshold (FPR <= 5% CV): tau = {soc_tau_fpr5:.3f} (OOF Recall = {soc_oof_rec:.4f})")

    t0 = time.time()
    champion_clf.fit(X_train, y_train)
    train_time_s = round(time.time() - t0, 3)

    def evaluate_split(X_ev, y_ev, label_name):
        t_inf = time.perf_counter()
        proba = champion_clf.predict_proba(X_ev)[:, 1]
        inf_ms = (time.perf_counter() - t_inf) * 1000.0
        us_per_flow = (inf_ms * 1000.0) / len(X_ev)

        out = {"n_flows": int(len(X_ev)), "infer_ms": round(inf_ms, 2), "us_per_flow": round(us_per_flow, 2),
               "roc_auc": float(roc_auc_score(y_ev, proba)), "pr_auc": float(average_precision_score(y_ev, proba))}
        for mode_name, tau in [("default_0.50", 0.50), ("optimal_f1", best_tau_f1), ("soc_fpr5", soc_tau_fpr5)]:
            pred = (proba >= tau).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_ev, pred).ravel()
            out[mode_name] = {
                "threshold": round(tau, 3),
                "accuracy": float(accuracy_score(y_ev, pred)),
                "precision": float(precision_score(y_ev, pred)),
                "recall": float(recall_score(y_ev, pred)),
                "f1_binary": float(f1_score(y_ev, pred)),
                "f1_macro": float(f1_score(y_ev, pred, average="macro")),
                "f1_weighted": float(f1_score(y_ev, pred, average="weighted")),
                "fpr": float(fp / (fp + tn)),
                "fnr": float(fn / (fn + tp)),
                "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            }
            m = out[mode_name]
            print(f"  [{label_name} | {mode_name:12s} tau={tau:.2f}] Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} | Rec={m['recall']:.4f} | F1={m['f1_binary']:.4f} | FPR={m['fpr']*100:.2f}% | AUC={out['roc_auc']:.4f}")
        return out, proba

    holdout_eval, holdout_proba = evaluate_split(X_test, y_test, "Holdout 18.4k")
    ext_eval, ext_proba = evaluate_split(X_ext, y_ext, "Official Test")

    results["final_evaluation"] = {
        "train_time_s": train_time_s,
        "best_tau_f1": best_tau_f1,
        "soc_tau_fpr5": soc_tau_fpr5,
        "holdout": holdout_eval,
        "official_external_test": ext_eval,
    }

    print("STEP 6: MULTI-CLASS ATTACK CLASSIFICATION (10 CLASSES: NORMAL + 9 ATTACK FAMILIES)")
    le = LabelEncoder()
    y_multi_all = le.fit_transform(df_multi["attack_cat"].astype(str).values)
    X_m_all = engineer_network_features(df_multi[feat_cols_base])
    X_m_tr_df, X_m_te_df, y_m_tr, y_m_te = train_test_split(
        X_m_all, y_multi_all, test_size=0.20, stratify=y_multi_all, random_state=SEED
    )
    prep_m = build_preprocessor(X_m_tr_df)
    X_m_tr = prep_m.fit_transform(X_m_tr_df).astype(np.float32)
    X_m_te = prep_m.transform(X_m_te_df).astype(np.float32)

    lgb_multi = LGBMClassifier(**best_lgb_params, random_state=SEED, n_jobs=-1, verbose=-1)
    lgb_multi.fit(X_m_tr, y_m_tr)
    y_m_pred = lgb_multi.predict(X_m_te)
    mc_report = classification_report(y_m_te, y_m_pred, target_names=le.classes_, output_dict=True, zero_division=0)
    print(f"  Multi-class Accuracy    : {mc_report['accuracy']:.4f}")
    print(f"  Multi-class Macro-F1    : {mc_report['macro avg']['f1-score']:.4f}")
    print(f"  Multi-class Weighted-F1 : {mc_report['weighted avg']['f1-score']:.4f}")
    results["multiclass_evaluation"] = {
        "accuracy": float(mc_report["accuracy"]),
        "macro_f1": float(mc_report["macro avg"]["f1-score"]),
        "weighted_f1": float(mc_report["weighted avg"]["f1-score"]),
        "per_class": {k: {"precision": round(v["precision"], 4), "recall": round(v["recall"], 4), "f1": round(v["f1-score"], 4), "support": int(v["support"])}
                      for k, v in mc_report.items() if k in le.classes_},
    }

    print("STEP 7: SAVING MODEL ARTIFACT & GENERATING PUBLICATION FIGURES")
    joblib.dump({
        "model": champion_clf,
        "champion_name": champion_name,
        "preprocessor": preprocessor,
        "selected_idx": selected_idx,
        "selected_names": selected_names,
        "threshold_optimal_f1": best_tau_f1,
        "threshold_soc_fpr5": soc_tau_fpr5,
        "feature_engineering": True,
    }, "models/ids_champion_publication.joblib")
    print("  Saved models/ids_champion_publication.joblib")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, prefix, title in zip(axes, ["XGBoost", "LightGBM"], ["XGBoost (24 évaluations)", "LightGBM (24 évaluations)"]):
        for method, label, color in [
            ("GridSearch", "Grid Search", "#1f77b4"),
            ("RandomSearch", "Random Search", "#ff7f0e"),
            ("Optuna", "Optuna (TPE)", "#2ca02c"),
            ("DEAP", "Algorithme génétique (DEAP)", "#d62728"),
        ]:
            h = hpo_results[f"{prefix}_{method}"]["history"][:BUDGET]
            best_so_far = np.maximum.accumulate(h)
            ax.plot(range(1, len(best_so_far) + 1), best_so_far, label=f"{label} ({best_so_far[-1]:.4f})", linewidth=2, color=color)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Nombre d'évaluations (validation croisée interne 3 plis)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=9)
    axes[0].set_ylabel("Meilleur F1-score cumulé (CV 3 plis)")
    plt.suptitle("Convergence des 4 stratégies d'optimisation à budget égal (24 évaluations)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig("figures/figure_pub_hpo_convergence.png")
    plt.close()

    fig, ax = plt.subplots(figsize=(12, 6))
    ordered_names = sorted(rcv_results.keys(), key=lambda k: rcv_results[k]["f1_mean"])
    data_box = [rcv_results[k]["f1_folds"] for k in ordered_names]
    bp = ax.boxplot(data_box, vert=False, labels=ordered_names, patch_artist=True)
    for patch, name in zip(bp["boxes"], ordered_names):
        patch.set_facecolor("#2ca02c" if name == champion_name else ("#a6cee3" if "Baseline" in name else "#1f78b4"))
        patch.set_alpha(0.8)
    ax.set_xlabel("F1-score (Validation croisée répétée 2×5 plis)")
    ax.set_title("Distribution des F1-scores sur 10 plis (stabilité et comparaison statistique)", fontweight="bold")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/figure_pub_cv10_boxplot.png")
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fpr_c, tpr_c, _ = roc_curve(y_test, holdout_proba)
    axes[0].plot(fpr_c, tpr_c, lw=2, color="#1f77b4", label=f"ROC (AUC = {holdout_eval['roc_auc']:.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    for mkey, lbl, col in [("default_0.50", "Seuil 0,50", "gray"), ("optimal_f1", f"Seuil F1* ({best_tau_f1:.2f})", "#2ca02c"), ("soc_fpr5", f"Seuil SOC ({soc_tau_fpr5:.2f})", "#d62728")]:
        m = holdout_eval[mkey]
        axes[0].scatter([m["fpr"]], [m["recall"]], s=70, zorder=5, color=col, label=f"{lbl} (FPR={m['fpr']*100:.1f}%, Rec={m['recall']*100:.1f}%)")
    axes[0].set_title("Courbe ROC et points de fonctionnement (Test isolé)", fontweight="bold")
    axes[0].set_xlabel("Taux de faux positifs (FPR)")
    axes[0].set_ylabel("Taux de vrais positifs (Rappel)")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].grid(True, alpha=0.3)

    prec_c, rec_c, _ = precision_recall_curve(y_test, holdout_proba)
    axes[1].plot(rec_c, prec_c, lw=2, color="#ff7f0e", label=f"PR (AP = {holdout_eval['pr_auc']:.4f})")
    for mkey, lbl, col in [("default_0.50", "Seuil 0,50", "gray"), ("optimal_f1", f"Seuil F1* ({best_tau_f1:.2f})", "#2ca02c"), ("soc_fpr5", f"Seuil SOC ({soc_tau_fpr5:.2f})", "#d62728")]:
        m = holdout_eval[mkey]
        axes[1].scatter([m["recall"]], [m["precision"]], s=70, zorder=5, color=col, label=f"{lbl} (F1={m['f1_binary']:.4f})")
    axes[1].set_title("Courbe Précision-Rappel (Test isolé)", fontweight="bold")
    axes[1].set_xlabel("Rappel")
    axes[1].set_ylabel("Précision")
    axes[1].legend(loc="lower left", fontsize=8)
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("figures/figure_pub_roc_pr_thresholds.png")
    plt.close()

    tree_for_shap = champion_clf.estimators_[1] if hasattr(champion_clf, "estimators_") else champion_clf
    X_shap_sample = pd.DataFrame(X_test[:2000], columns=selected_names)
    explainer = shap.TreeExplainer(tree_for_shap)
    shap_vals = explainer.shap_values(X_shap_sample)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    elif shap_vals.ndim == 3:
        shap_vals = shap_vals[:, :, 1]
    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_vals, X_shap_sample, max_display=15, show=False)
    plt.title("Impact des 15 variables les plus influentes (SHAP TreeExplainer)", fontweight="bold")
    plt.tight_layout()
    plt.savefig("figures/figure_pub_shap_summary.png", bbox_inches="tight")
    plt.close()

    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    top10_idx = np.argsort(mean_abs_shap)[::-1][:10]
    results["top10_shap_features"] = [
        {"feature": selected_names[i], "mean_abs_shap": round(float(mean_abs_shap[i]), 4)}
        for i in top10_idx
    ]

    results["total_runtime_s"] = round(time.time() - t_global, 2)
    with open("results_publication.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nALL PUBLICATION EXPERIMENTS COMPLETED IN {results['total_runtime_s']}s!")

if __name__ == "__main__":
    main()
