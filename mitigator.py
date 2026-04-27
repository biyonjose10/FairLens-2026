import io
import pickle
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from bias_engine import train_and_predict, compute_metrics, compute_group_stats, compute_fairness_score, _encode_features


def apply_resampling_mitigation(df, sensitive_col, label_col):
    df = df.copy()
    if df[label_col].dtype == 'object':
        pos_vals = {'yes', 'true', '1', 'hired', 'approved', 'accepted'}
        df[label_col] = df[label_col].astype(str).str.lower().isin(pos_vals).astype(int)
    else:
        df[label_col] = df[label_col].astype(int)
    sensitive_str = df[sensitive_col].astype(str)

    # Use the highest group rate as the target (lift everyone up)
    group_rates = {
        g: float(df.loc[sensitive_str == g, label_col].mean())
        for g in sensitive_str.unique()
    }
    target_rate = max(group_rates.values()) * 0.90  # 90% of best group rate

    resampled_parts = []
    for g in sensitive_str.unique():
        mask = sensitive_str == g
        group_df = df[mask].copy()
        current_rate = group_rates[g]

        if current_rate < target_rate:
            pos = group_df[group_df[label_col] == 1]
            neg = group_df[group_df[label_col] == 0]
            if len(pos) > 0 and len(neg) > 0:
                target_pos_count = int(len(neg) * target_rate / (1 - target_rate))
                extra_needed = target_pos_count - len(pos)
                if extra_needed > 0:
                    # Cap oversampling at 3x original positives to avoid distortion
                    extra_needed = min(extra_needed, len(pos) * 3)
                    extra = pos.sample(n=extra_needed, replace=True, random_state=42)
                    group_df = pd.concat([group_df, extra], ignore_index=True)

        resampled_parts.append(group_df)

    mitigated_df = pd.concat(resampled_parts, ignore_index=True).sample(
        frac=1, random_state=42
    ).reset_index(drop=True)

    y_true = mitigated_df[label_col].values
    sensitive_features = mitigated_df[sensitive_col].astype(str).values

    # Train with scaler captured so we can export the model
    X, feature_cols = _encode_features(mitigated_df, sensitive_col, label_col)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_scaled, y_true)
    y_pred = model.predict(X_scaled)

    model_metrics = compute_metrics(y_true, y_pred, sensitive_features)
    group_stats = compute_group_stats(mitigated_df, sensitive_col, label_col, y_pred)
    bias_count = sum(1 for m in model_metrics.values() if m.get('biased', False))

    # Bundle everything needed to use the model externally
    model_bundle = {
        'model': model,
        'scaler': scaler,
        'feature_cols': feature_cols,
        'sensitive_col': sensitive_col,
        'label_col': label_col,
    }
    buf = io.BytesIO()
    pickle.dump(model_bundle, buf)
    model_pkl_bytes = buf.getvalue()

    return {
        'model_metrics': model_metrics,
        'group_statistics': group_stats,
        'model_bias_score': round(bias_count / 4 * 100, 1),
        'fairness_score': compute_fairness_score(model_metrics),
        'total_samples': len(mitigated_df),
        'model_pkl_bytes': model_pkl_bytes,
    }
