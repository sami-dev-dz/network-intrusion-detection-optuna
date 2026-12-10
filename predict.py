import os
import time
import argparse
import joblib
import pandas as pd
import numpy as np


def engineer_network_features(df):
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


def load_champion_pipeline(model_path=None):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if model_path is None:
        pub_path = os.path.join(base_dir, "models", "ids_champion_publication.joblib")
        xgb_path = os.path.join(base_dir, "models", "ids_xgboost_champion.joblib")
        model_path = pub_path if os.path.exists(pub_path) else xgb_path
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Modele introuvable : {model_path}")
    return joblib.load(model_path), model_path


def preprocess_and_predict(df_input, artifact, mode="default"):
    df = df_input.copy()
    cols_to_drop = [c for c in ["id", "attack_cat", "label"] if c in df.columns]
    X_raw = df.drop(columns=cols_to_drop)

    t0 = time.perf_counter()
    if artifact.get("feature_engineering", False):
        X_eng = engineer_network_features(X_raw)
        X_enc = artifact["preprocessor"].transform(X_eng)
        X_final = X_enc[:, artifact["selected_idx"]].astype(np.float32)
        threshold = artifact["threshold_soc_fpr5"] if mode == "soc" else 0.50
    else:
        num_cols = X_raw.select_dtypes(include=[np.number]).columns
        X_raw[num_cols] = X_raw[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
        enc = artifact["encoder"]
        scaler = artifact["scaler"]
        X_enc = pd.DataFrame(enc.transform(X_raw), columns=enc.get_feature_names_out(), index=df.index)
        X_scaled = X_enc.copy()
        num_scale_cols = scaler.feature_names_in_
        X_scaled[num_scale_cols] = scaler.transform(X_enc[num_scale_cols])
        X_final = X_scaled[artifact["selected_cols"]]
        threshold = 0.50

    probabilities = artifact["model"].predict_proba(X_final)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    elapsed = time.perf_counter() - t0
    latency_us = (elapsed / max(len(df), 1)) * 1e6

    results = pd.DataFrame({
        "Prediction": ["Attaque" if p == 1 else "Normal" for p in predictions],
        "Probabilite": probabilities.round(4),
        "Classe": predictions,
    }, index=df.index)
    return results, elapsed, latency_us, threshold


def main():
    parser = argparse.ArgumentParser(description="Prediction NIDS (UNSW-NB15)")
    parser.add_argument("--file", type=str, default=None, help="Fichier CSV ou Parquet")
    parser.add_argument("--mode", choices=["default", "soc"], default="default")
    args = parser.parse_args()

    artifact, model_path = load_champion_pipeline()
    if args.file and os.path.exists(args.file):
        df_in = pd.read_parquet(args.file) if args.file.endswith(".parquet") else pd.read_csv(args.file)
        res, el, lat, tau = preprocess_and_predict(df_in, artifact, mode=args.mode)
        print(res.head(20).to_string())
        print(f"\n{len(df_in):,} flux traites en {el:.2f}s ({lat:.1f} us/flux, seuil={tau:.2f})")
    else:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        df_test = pd.read_parquet(os.path.join(base_dir, "data", "UNSW_NB15_testing-set.parquet"))
        sample = df_test.sample(n=10, random_state=42)
        res, el, lat, tau = preprocess_and_predict(sample, artifact, mode=args.mode)
        res["Reel"] = ["Attaque" if y == 1 else "Normal" for y in sample["label"]]
        print(f"Modele : {artifact.get('champion_name', 'Champion')} | Seuil : {tau:.2f}")
        print(res.to_string())
        print(f"\nTemps : {el*1000:.2f} ms ({lat:.1f} us/flux)")


if __name__ == "__main__":
    main()
