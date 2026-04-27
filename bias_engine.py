import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler


def auto_detect_columns(df):
    # High-priority sensitive attributes listed first so they win the default
    primary_sensitive = ['gender', 'sex', 'race', 'ethnicity', 'religion', 'nationality', 'disability']
    secondary_sensitive = ['age']
    label_keywords = ['hired', 'approved', 'accepted', 'outcome', 'decision', 'result', 'label',
                      'target', 'enrolled', 'admitted', 'promoted', 'awarded', 'selected', 'passed']
    sensitive_cols, label_cols = [], []
    for col in df.columns:
        col_lower = col.lower()
        if any(kw in col_lower for kw in primary_sensitive):
            sensitive_cols.insert(0, col)   # put high-priority at front
        elif any(kw in col_lower for kw in secondary_sensitive):
            sensitive_cols.append(col)
        if any(kw in col_lower for kw in label_keywords):
            label_cols.append(col)
    return sensitive_cols, label_cols


# ── Fairness metric implementations (no external fairness library needed) ──────

def _demographic_parity_difference(y_pred, sensitive_features):
    groups = np.unique(sensitive_features)
    rates = [y_pred[sensitive_features == g].mean() for g in groups]
    return float(max(rates) - min(rates))


def _demographic_parity_ratio(y_pred, sensitive_features):
    groups = np.unique(sensitive_features)
    rates = [y_pred[sensitive_features == g].mean() for g in groups]
    return float(min(rates) / max(rates)) if max(rates) > 0 else 1.0


def _equal_opportunity_difference(y_true, y_pred, sensitive_features):
    groups = np.unique(sensitive_features)
    tprs = []
    for g in groups:
        mask = sensitive_features == g
        pos = y_true[mask] == 1
        if pos.sum() == 0:
            continue
        tprs.append(float(y_pred[mask][pos].mean()))
    return float(max(tprs) - min(tprs)) if len(tprs) >= 2 else 0.0


def _equalized_odds_difference(y_true, y_pred, sensitive_features):
    groups = np.unique(sensitive_features)
    tprs, fprs = [], []
    for g in groups:
        mask = sensitive_features == g
        pos = y_true[mask] == 1
        neg = y_true[mask] == 0
        tprs.append(float(y_pred[mask][pos].mean()) if pos.sum() > 0 else 0.0)
        fprs.append(float(y_pred[mask][neg].mean()) if neg.sum() > 0 else 0.0)
    tpr_diff = float(max(tprs) - min(tprs)) if tprs else 0.0
    fpr_diff = float(max(fprs) - min(fprs)) if fprs else 0.0
    return float(max(tpr_diff, fpr_diff))


# ── Feature encoding & model training ─────────────────────────────────────────

def _encode_features(df, sensitive_col, label_col):
    feature_cols = [c for c in df.columns if c != sensitive_col and c != label_col]
    X = df[feature_cols].copy()
    for col in feature_cols:
        if not pd.api.types.is_numeric_dtype(X[col]):
            le = LabelEncoder()
            encoded = le.fit_transform(X[col].astype(str))
            X = X.assign(**{col: encoded})
    X = X.fillna(X.median(numeric_only=True))
    return X, feature_cols


def train_and_predict(df, sensitive_col, label_col):
    X, feature_cols = _encode_features(df, sensitive_col, label_col)
    y = df[label_col].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_scaled, y)
    y_pred = model.predict(X_scaled)
    return y_pred, model, feature_cols


# ── Metrics computation ────────────────────────────────────────────────────────

def _severity(value, threshold):
    if abs(value) > threshold * 2:
        return 'high'
    elif abs(value) > threshold:
        return 'medium'
    return 'low'


def compute_metrics(y_true, y_pred, sensitive_features):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    sensitive_features = np.array(sensitive_features).astype(str)

    metrics = {}

    v = _demographic_parity_difference(y_pred, sensitive_features)
    metrics['demographic_parity_difference'] = {
        'value': round(v, 4), 'name': 'Demographic Parity Difference',
        'description': 'Difference in positive outcome rates between groups. Ideal: 0',
        'ideal': 0.0, 'threshold': 0.1,
        'biased': v > 0.1, 'severity': _severity(v, 0.1)
    }

    v = _demographic_parity_ratio(y_pred, sensitive_features)
    metrics['disparate_impact_ratio'] = {
        'value': round(v, 4), 'name': 'Disparate Impact Ratio',
        'description': 'Ratio of positive rates. Legal threshold: >= 0.8 (four-fifths rule)',
        'ideal': 1.0, 'threshold': 0.8,
        'biased': v < 0.8, 'severity': 'high' if v < 0.6 else 'medium' if v < 0.8 else 'low'
    }

    v = _equal_opportunity_difference(y_true, y_pred, sensitive_features)
    metrics['equal_opportunity_difference'] = {
        'value': round(v, 4), 'name': 'Equal Opportunity Difference',
        'description': 'Difference in true positive rates (qualified candidates who got through)',
        'ideal': 0.0, 'threshold': 0.1,
        'biased': v > 0.1, 'severity': _severity(v, 0.1)
    }

    v = _equalized_odds_difference(y_true, y_pred, sensitive_features)
    metrics['equalized_odds_difference'] = {
        'value': round(v, 4), 'name': 'Equalized Odds Difference',
        'description': 'Combined difference in TPR and FPR across groups',
        'ideal': 0.0, 'threshold': 0.1,
        'biased': v > 0.1, 'severity': _severity(v, 0.1)
    }

    return metrics


def compute_fairness_score(metrics):
    """Continuous 0–100 score: 100 = perfectly fair, 0 = maximally biased."""
    score = 0.0
    for key, m in metrics.items():
        v = float(m.get('value', 0))
        if key == 'disparate_impact_ratio':
            score += min(v, 1.0) * 25
        else:
            score += max(0.0, 1.0 - min(v, 1.0)) * 25
    return round(score, 1)


def compute_group_stats(df, sensitive_col, label_col, y_pred=None):
    stats = {}
    for group in sorted(df[sensitive_col].astype(str).unique()):
        mask = df[sensitive_col].astype(str) == group
        hist_rate = float(df.loc[mask, label_col].mean())
        entry = {
            'count': int(mask.sum()),
            'historical_positive_rate': round(hist_rate, 4),
            'percentage_of_dataset': round(float(mask.sum() / len(df) * 100), 1),
        }
        if y_pred is not None:
            entry['model_positive_rate'] = round(float(y_pred[mask.values].mean()), 4)
        stats[group] = entry
    return stats


def find_counterfactual_pairs(df, sensitive_col, label_col, feature_cols, n=3):
    """Find real pairs: similar features, different group, different historical outcome."""
    groups = df[sensitive_col].astype(str).unique()
    if len(groups) < 2:
        return []

    group_rates = {g: float(df.loc[df[sensitive_col].astype(str) == g, label_col].mean())
                   for g in groups}
    disadv = min(group_rates, key=group_rates.get)
    adv = max(group_rates, key=group_rates.get)

    X_enc, _ = _encode_features(df, sensitive_col, label_col)
    X_enc = X_enc.fillna(X_enc.median(numeric_only=True))

    mask_rej = (df[sensitive_col].astype(str) == disadv) & (df[label_col] == 0)
    mask_acc = (df[sensitive_col].astype(str) == adv) & (df[label_col] == 1)
    rejected = df[mask_rej]
    accepted = df[mask_acc]

    if len(rejected) == 0 or len(accepted) == 0:
        return []

    X_rej = X_enc.loc[rejected.index].values[:50]
    X_acc = X_enc.loc[accepted.index].values[:50]
    acc_idx = accepted.index[:50]

    pairs = []
    used = set()
    for i, idx_r in enumerate(rejected.index[:50]):
        if len(pairs) >= n:
            break
        dists = np.linalg.norm(X_acc - X_rej[i], axis=1)
        for j in np.argsort(dists):
            if j not in used:
                used.add(j)
                idx_a = acc_idx[j]
                pairs.append({
                    'disadv_group': disadv,
                    'adv_group': adv,
                    'rejected_features': df.loc[idx_r, feature_cols].to_dict(),
                    'accepted_features': df.loc[idx_a, feature_cols].to_dict(),
                    'similarity_score': round(float(1 / (1 + dists[j])), 2),
                })
                break
    return pairs


def run_full_audit(df, sensitive_col, label_col):
    df = df.dropna(subset=[sensitive_col, label_col]).copy()

    if df[label_col].dtype == 'object':
        pos_vals = {'yes', 'true', '1', 'hired', 'approved', 'accepted'}
        df[label_col] = df[label_col].astype(str).str.lower().isin(pos_vals).astype(int)
    else:
        df[label_col] = df[label_col].astype(int)

    y_true = df[label_col].values
    sensitive_features = df[sensitive_col].astype(str).values

    y_pred, model, feature_cols = train_and_predict(df, sensitive_col, label_col)

    historical_metrics = compute_metrics(y_true, y_true, sensitive_features)
    model_metrics = compute_metrics(y_true, y_pred, sensitive_features)
    group_stats = compute_group_stats(df, sensitive_col, label_col, y_pred)

    hist_bias_count = sum(1 for m in historical_metrics.values() if m.get('biased', False))
    model_bias_count = sum(1 for m in model_metrics.values() if m.get('biased', False))

    feature_importances = dict(zip(feature_cols, np.abs(model.coef_[0]).tolist()))

    # Proxy detection: correlation between each feature and sensitive attribute
    sensitive_encoded = pd.factorize(df[sensitive_col].astype(str))[0]
    X_enc, _ = _encode_features(df, sensitive_col, label_col)
    proxy_correlations = {}
    for col in feature_cols:
        try:
            corr = float(abs(np.corrcoef(X_enc[col].values, sensitive_encoded)[0, 1]))
            if not np.isnan(corr):
                proxy_correlations[col] = round(corr, 3)
        except Exception:
            pass

    counterfactuals = find_counterfactual_pairs(df, sensitive_col, label_col, feature_cols)

    return {
        'historical_metrics': historical_metrics,
        'model_metrics': model_metrics,
        'group_statistics': group_stats,
        'dataset_bias_score': round(hist_bias_count / 4 * 100, 1),
        'model_bias_score': round(model_bias_count / 4 * 100, 1),
        'fairness_score': compute_fairness_score(model_metrics),
        'sensitive_col': sensitive_col,
        'label_col': label_col,
        'feature_cols': feature_cols,
        'feature_importances': feature_importances,
        'proxy_correlations': proxy_correlations,
        'counterfactuals': counterfactuals,
        'total_samples': len(df),
        'groups': sorted(df[sensitive_col].astype(str).unique().tolist()),
    }
