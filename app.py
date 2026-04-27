import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import re
import os
from dotenv import load_dotenv

from bias_engine import run_full_audit, auto_detect_columns
from gemini_explainer import get_gemini_explanation, get_mitigation_advice
from mitigator import apply_resampling_mitigation
from report_generator import generate_pdf_report

load_dotenv()


def _md_to_html(text):
    text = re.sub(r'\*\*(.*?)\*\*', r'<strong>\1</strong>', text)
    text = text.replace('\n\n', '<br><br>').replace('\n', '<br>')
    return text

st.set_page_config(
    page_title="FairLens - AI Bias Detection",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>

/* ════════════════════════════════
   DARK MODE
════════════════════════════════ */
[data-theme="dark"] [data-testid="stAppViewContainer"],
[data-theme="dark"] [data-testid="stMain"],
[data-theme="dark"] .main {
    background-color: #1e2a3a !important;
}
[data-theme="dark"] h1,
[data-theme="dark"] h2,
[data-theme="dark"] h3,
[data-theme="dark"] h4 { color: #f1f5f9 !important; }

[data-theme="dark"] [data-testid="stSidebar"] { background-color: #1a1a2e !important; }
[data-theme="dark"] [data-testid="stSidebar"] * { color: #e2e8f0 !important; }

[data-theme="dark"] [data-testid="stMetric"] { background: #243044; border-radius: 10px; padding: 12px; }
[data-theme="dark"] [data-testid="stMetricValue"] { color: #f1f5f9 !important; }
[data-theme="dark"] [data-testid="stMetricLabel"] { color: #94a3b8 !important; }

[data-theme="dark"] .gemini-box {
    background: #243044 !important;
    border: 1px solid #6366f1;
    color: #e2e8f0 !important;
}
[data-theme="dark"] .gemini-box * { color: #e2e8f0 !important; }
[data-theme="dark"] .gemini-box strong { color: #a5b4fc !important; }

[data-theme="dark"] .metric-biased p,
[data-theme="dark"] .metric-biased h3 { color: #fca5a5 !important; }
[data-theme="dark"] .metric-ok p,
[data-theme="dark"] .metric-ok h3 { color: #86efac !important; }

[data-theme="dark"] .score-high  { background: rgba(220,38,38,0.18) !important; }
[data-theme="dark"] .score-medium{ background: rgba(234,88,12,0.18) !important; }
[data-theme="dark"] .score-low   { background: rgba(22,163,74,0.18) !important; }
[data-theme="dark"] hr { border-color: #2d3f55 !important; }


/* ════════════════════════════════
   LIGHT MODE (cream + brown)
════════════════════════════════ */
[data-theme="light"] [data-testid="stAppViewContainer"],
[data-theme="light"] [data-testid="stMain"],
[data-theme="light"] .main {
    background-color: #faf7f2 !important;
}
[data-theme="light"] h1,
[data-theme="light"] h2,
[data-theme="light"] h3,
[data-theme="light"] h4 { color: #3b2314 !important; }

[data-theme="light"] [data-testid="stSidebar"] { background-color: #ede8e0 !important; }
[data-theme="light"] [data-testid="stSidebar"] * { color: #5c3d2e !important; }

/* Brown accent replaces indigo for links in light mode */
[data-theme="light"] a { color: #8b5e3c !important; }

[data-theme="light"] .gemini-box {
    background: #ede8e0 !important;
    border: 1px solid #8b5e3c;
    color: #3b2314 !important;
}
[data-theme="light"] .gemini-box * { color: #3b2314 !important; }
[data-theme="light"] .gemini-box strong { color: #8b5e3c !important; }

[data-theme="light"] .metric-biased p,
[data-theme="light"] .metric-biased h3 { color: #b91c1c !important; }
[data-theme="light"] .metric-ok p,
[data-theme="light"] .metric-ok h3 { color: #15803d !important; }

[data-theme="light"] .score-high  { background: rgba(220,38,38,0.08) !important; }
[data-theme="light"] .score-medium{ background: rgba(234,88,12,0.08) !important; }
[data-theme="light"] .score-low   { background: rgba(22,163,74,0.08) !important; }
[data-theme="light"] hr { border-color: #d6cfc4 !important; }
[data-theme="light"] .stDownloadButton button {
    background-color: #8b5e3c !important;
}


/* ════════════════════════════════
   SHARED — both themes
════════════════════════════════ */
.metric-biased {
    background: rgba(239,68,68,0.10); border: 2px solid #ef4444;
    border-radius: 12px; padding: 16px; text-align: center;
}
.metric-ok {
    background: rgba(34,197,94,0.10); border: 2px solid #4ade80;
    border-radius: 12px; padding: 16px; text-align: center;
}
.score-high  { border-radius: 12px; padding: 20px; border-left: 6px solid #dc2626; }
.score-medium{ border-radius: 12px; padding: 20px; border-left: 6px solid #ea580c; }
.score-low   { border-radius: 12px; padding: 20px; border-left: 6px solid #16a34a; }

.gemini-box { border-radius: 12px; padding: 24px; line-height: 1.7; }

[data-testid="stTextInputRootElement"] button { display: none !important; }

/* ALL themes: Submit File (primary only) → indigo */
[data-testid="stSidebar"] .stButton button[kind="primary"] {
    background-color: #6366f1 !important; color: white !important;
    border: none; border-radius: 8px; font-weight: 600;
}
[data-testid="stSidebar"] .stButton button[kind="primary"]:hover { background-color: #4f46e5 !important; }

/* Dark mode: secondary sidebar buttons (Upload + sample) → dark */
[data-theme="dark"] [data-testid="stSidebar"] button[kind="secondary"],
[data-theme="dark"] [data-testid="stSidebar"] .stButton button[kind="secondary"] {
    background-color: #12121f !important; color: #64748b !important;
    border: 1px solid #2a2a40 !important; font-size: 0.75rem !important;
    font-weight: 400 !important; border-radius: 6px !important; box-shadow: none !important;
}
[data-theme="dark"] [data-testid="stSidebar"] button[kind="secondary"]:hover,
[data-theme="dark"] [data-testid="stSidebar"] .stButton button[kind="secondary"]:hover {
    background-color: #1e1e35 !important; color: #94a3b8 !important; border-color: #3a3a55 !important;
}

/* Light mode: secondary sidebar buttons (Upload + sample) → light grey */
[data-theme="light"] [data-testid="stSidebar"] button[kind="secondary"],
[data-theme="light"] [data-testid="stSidebar"] .stButton button[kind="secondary"] {
    background-color: #e2e8f0 !important; color: #374151 !important;
    border: 1px solid #cbd5e1 !important; font-size: 0.75rem !important;
    font-weight: 500 !important; border-radius: 6px !important;
}
[data-theme="light"] [data-testid="stSidebar"] button[kind="secondary"]:hover,
[data-theme="light"] [data-testid="stSidebar"] .stButton button[kind="secondary"]:hover {
    background-color: #cbd5e1 !important; color: #374151 !important;
}

.stDownloadButton button {
    background-color: #6366f1 !important; color: white !important;
    border-radius: 8px !important; font-weight: 600 !important; border: none !important;
}

/* Sidebar download button matches secondary button — no theme qualifier needed */
[data-testid="stSidebar"] .stDownloadButton button {
    background-color: transparent !important; color: inherit !important;
    border: 1px solid rgba(250,250,250,0.2) !important;
    font-size: 0.9rem !important; font-weight: 400 !important;
    border-radius: 6px !important; box-shadow: none !important;
}
</style>
""", unsafe_allow_html=True)


# ── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚖️ FairLens")
    st.caption("AI Bias Detection Platform")
    st.markdown("---")

    uploaded_file = st.file_uploader("📁 Upload Dataset (.csv)", type=["csv"])

    submit_file = st.button(
        "Submit File",
        use_container_width=True,
        disabled=(uploaded_file is None),
        type="primary"
    )

    use_sample = st.button("or try a sample dataset", use_container_width=True, key="sample_btn")

    if use_sample:
        sample_path = os.path.join(os.path.dirname(__file__), "sample_data", "hiring_dataset.csv")
        if os.path.exists(sample_path):
            st.session_state['df_input'] = pd.read_csv(sample_path)
            st.session_state['show_sample_download'] = True

    if st.session_state.get('show_sample_download'):
        sample_path = os.path.join(os.path.dirname(__file__), "sample_data", "hiring_dataset.csv")
        with open(sample_path, "rb") as f:
            st.download_button(
                label="⬇ Download Sample CSV",
                data=f,
                file_name="hiring_sample.csv",
                mime="text/csv",
                use_container_width=True,
                key="dl_sample"
            )

    if submit_file and uploaded_file:
        st.session_state['df_input'] = pd.read_csv(uploaded_file)
        st.session_state['show_sample_download'] = False

    df_input = st.session_state.get('df_input', None)

    label_col_select = None
    domain = "General"

    if df_input is not None:
        st.markdown("---")
        auto_sensitive, auto_label = auto_detect_columns(df_input)

        domain = st.selectbox(
            "🏢 Domain",
            ["Hiring & Recruitment", "Financial / Loan Decisions",
             "Healthcare / Medical", "Criminal Justice", "General"]
        )

        sensitive_options = [c for c in df_input.columns if c not in auto_label]
        sensitive_cols_select = st.multiselect(
            "🎯 Sensitive Attribute(s)",
            sensitive_options,
            default=[s for s in auto_sensitive if s in sensitive_options] or ([sensitive_options[0]] if sensitive_options else [])
        )
        if not sensitive_cols_select:
            st.warning("Select at least one sensitive attribute.")
            st.stop()

        remaining = [c for c in df_input.columns if c not in sensitive_cols_select]
        if not remaining:
            st.warning("At least one column must be left unselected to use as the label.")
            st.stop()
        label_options = [c for c in remaining if c in auto_label] or remaining
        label_col_select = label_options[0]
        st.text_input("🏷️ Decision / Label Column", value=label_col_select, disabled=True)

        gemini_key = st.text_input(
            "🔑 Gemini API Key",
            type="password",
            value=os.getenv("GEMINI_API_KEY", ""),
            help="Pre-loaded from .env — override here if needed"
        )

        st.markdown("---")
        run_btn = st.button("🔍 Run Bias Audit", use_container_width=True, type="primary")
    else:
        run_btn = False
        gemini_key = os.getenv("GEMINI_API_KEY", "")

    st.markdown("---")
    st.caption("Built for Google Solution Challenge 2026")
    st.caption("Powered by scikit-learn + Gemini AI")


# ── Main area ─────────────────────────────────────────────────────────────────

df_input = st.session_state.get('df_input', None)

if df_input is None:
    # Landing page
    st.markdown("# ⚖️ FairLens")
    st.markdown("### Detect, Understand, and Fix Bias in AI Decision Systems")
    st.markdown("")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.info("**📊 Upload** your dataset\n\nCSV with historical decisions — hiring, loans, medical approvals")
    with c2:
        st.info("**🔍 Detect** with math\n\n4 industry-standard fairness metrics — not just an LLM guess")
    with c3:
        st.info("**🔧 Fix & Report**\n\nOne-click mitigation + PDF audit report for regulators")

    st.markdown("---")
    st.subheader("Why FairLens is different")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
**Other tools:** Ask an AI "is this biased?" → get a text response

**FairLens:** Runs statistical fairness algorithms (Demographic Parity,
Disparate Impact, Equalized Odds) → **then** uses Gemini to explain
findings in domain-specific language your team can act on.
        """)
    with col2:
        st.markdown("""
**Use cases**
- 🏢 HR teams auditing hiring pipelines
- 🏦 Banks checking loan approval models
- 🏥 Hospitals reviewing medical triage systems
- ⚖️ Organizations preparing regulatory compliance reports
        """)

    st.markdown("---")
    st.info("👈 Upload a CSV or click **or try a sample dataset** in the sidebar to get started.")
    st.stop()


# ── Run audit ─────────────────────────────────────────────────────────────────

if run_btn:
    with st.spinner("Running bias audit..."):
        try:
            audits, gemini_texts, gemini_errs = {}, {}, {}
            for _attr in sensitive_cols_select:
                with st.spinner(f"Auditing {_attr}..."):
                    _result = run_full_audit(df_input, _attr, label_col_select)
                    audits[_attr] = _result
                    _text, _err = get_gemini_explanation(_result, domain, gemini_key)
                    gemini_texts[_attr] = _text
                    gemini_errs[_attr] = _err
            st.session_state['audits'] = audits
            st.session_state['gemini_texts'] = gemini_texts
            st.session_state['gemini_errs'] = gemini_errs
            st.session_state['domain'] = domain
            st.session_state['gemini_key'] = gemini_key
            st.session_state['mitigations'] = {}
            st.session_state['mitigation_advices'] = {}
        except Exception as e:
            st.error(f"Audit failed: {e}")
            st.stop()


# ── Display results ───────────────────────────────────────────────────────────

if 'audits' not in st.session_state:
    st.info("👈 Configure your dataset in the sidebar and click **Run Bias Audit**.")
    st.stop()

audits       = st.session_state['audits']
gemini_texts = st.session_state.get('gemini_texts', {})
gemini_errs  = st.session_state.get('gemini_errs', {})
domain_used  = st.session_state.get('domain', domain)

st.markdown("# Bias Audit Report")
st.caption(f"Domain: **{domain_used}**  |  {len(audits)} sensitive attribute(s) audited")
st.markdown("---")

tabs = st.tabs([f"🎯 {attr}" for attr in audits])

for _tab, _attr in zip(tabs, audits):
  with _tab:
    audit       = audits[_attr]
    gemini_text = gemini_texts.get(_attr)
    mitigation  = st.session_state.get('mitigations', {}).get(_attr)

    # ── Score banner ─────────────────────────────────────────────────────────

    score = audit['model_bias_score']
    risk = "HIGH RISK" if score > 60 else "MEDIUM RISK" if score > 30 else "LOW RISK"
    score_class = "score-high" if score > 60 else "score-medium" if score > 30 else "score-low"
    score_color = "#dc2626" if score > 60 else "#ea580c" if score > 30 else "#16a34a"

    col_score, col_info = st.columns([1, 2])
    with col_score:
        st.markdown(f"""
<div class="{score_class}">
  <h2 style="margin:0; color:{score_color}">{score}%</h2>
  <p style="margin:4px 0 0; font-weight:700; color:{score_color}; font-size:1.1rem">{risk}</p>
  <p style="margin:4px 0 0; font-size:0.85rem; opacity:0.7">Model bias score</p>
</div>
""", unsafe_allow_html=True)

    with col_info:
        biased_count = sum(1 for m in audit['model_metrics'].values() if m.get('biased', False))
        hist_score = audit['dataset_bias_score']
        st.metric("Dataset bias score", f"{hist_score}%", help="Bias in historical decisions before any model")
        st.metric("Fairness metrics flagged", f"{biased_count} / 4")
        st.metric("Groups compared", len(audit['groups']))

    # ── Auto-generated summary sentence ──────────────────────────────────────
    _gs = audit['group_statistics']
    _sorted_groups = sorted(_gs.keys(), key=lambda g: _gs[g].get('model_positive_rate', 0))
    _worst_group = _sorted_groups[0]
    _best_group = _sorted_groups[-1]
    _worst_rate = _gs[_worst_group].get('model_positive_rate', 0) * 100
    _best_rate = _gs[_best_group].get('model_positive_rate', 0) * 100
    _gap = _best_rate - _worst_rate
    _mm = audit['model_metrics']
    _n_risk = sum([
        _mm['disparate_impact_ratio']['value'] < 0.8,
        _mm['demographic_parity_difference']['value'] > 0.1,
        _mm['equal_opportunity_difference']['value'] > 0.1,
        _mm['equalized_odds_difference']['value'] > 0.1,
    ])

    if score > 60:
        _summary = (
            f"This model **may violate regulatory standards** — {_n_risk}/4 compliance frameworks are at risk. "
            f"**{_worst_group}** candidates are **{_gap:.0f} percentage points** less likely to receive a positive "
            f"outcome than **{_best_group}** ({_worst_rate:.0f}% vs {_best_rate:.0f}%). "
            f"This level of disparity could expose the organisation to serious discrimination claims and legal penalties."
        )
    elif score > 30:
        _summary = (
            f"This model **may violate regulatory standards** — {_n_risk}/4 compliance frameworks are at risk. "
            f"**{_worst_group}** candidates are **{_gap:.0f} percentage points** less likely to receive a positive "
            f"outcome than **{_best_group}** ({_worst_rate:.0f}% vs {_best_rate:.0f}%). "
            f"This disparity could expose the organisation to discrimination claims if left unaddressed."
        )
    else:
        _risk_note = (f"{_n_risk}/4 compliance frameworks flagged minor concerns — monitor closely."
                      if _n_risk > 0 else "All 4 compliance frameworks are satisfied.")
        _summary = (
            f"This model **meets regulatory standards**. {_risk_note} "
            f"The outcome gap between **{_worst_group}** and **{_best_group}** is only "
            f"**{_gap:.0f} percentage points** ({_worst_rate:.0f}% vs {_best_rate:.0f}%), "
            f"which falls within acceptable thresholds. Continued monitoring is still recommended."
        )

    st.info(_summary)
    st.markdown("---")

    # ── Regulatory Compliance ─────────────────────────────────────────────────

    st.subheader("⚖️ Regulatory Compliance Check")
    st.caption("Automated screening against major AI fairness laws and guidelines. Consult a legal expert for formal assessment.")

    _dir = audit['model_metrics']['disparate_impact_ratio']['value']
    _dpd = audit['model_metrics']['demographic_parity_difference']['value']
    _eod = audit['model_metrics']['equal_opportunity_difference']['value']
    _eqd = audit['model_metrics']['equalized_odds_difference']['value']

    _legal = [
        {"framework": "US EEOC 4/5ths Rule", "applies_to": "Hiring & Employment",
         "rule": "Disparate Impact Ratio ≥ 0.80", "value": f"{_dir:.3f}",
         "compliant": _dir >= 0.8},
        {"framework": "EU AI Act (Art. 10)", "applies_to": "High-risk AI systems",
         "rule": "Demographic Parity Diff ≤ 0.10", "value": f"{_dpd:.3f}",
         "compliant": _dpd <= 0.1},
        {"framework": "GDPR Article 22", "applies_to": "Automated individual decisions",
         "rule": "Equal Opportunity Diff ≤ 0.10", "value": f"{_eod:.3f}",
         "compliant": _eod <= 0.1},
        {"framework": "Equal Credit Opportunity Act", "applies_to": "Credit & Financial decisions",
         "rule": "Equalized Odds Diff ≤ 0.10", "value": f"{_eqd:.3f}",
         "compliant": _eqd <= 0.1},
    ]

    _n_risk = sum(1 for l in _legal if not l['compliant'])
    if _n_risk > 0:
        st.warning(f"⚠️ Your model may be non-compliant with **{_n_risk} of {len(_legal)}** regulatory frameworks checked.")
    else:
        st.success("✅ Your model appears compliant with all checked regulatory frameworks.")

    _legal_cols = st.columns(4)
    for i, l in enumerate(_legal):
        card_class = "metric-ok" if l['compliant'] else "metric-biased"
        val_color = "#16a34a" if l['compliant'] else "#dc2626"
        status_icon = "✅ Compliant" if l['compliant'] else "⚠️ Risk"
        with _legal_cols[i]:
            st.markdown(f"""
<div class="{card_class}">
  <p style="font-size:0.8rem; margin:0; opacity:0.85">{l['framework']}</p>
  <h3 style="margin:4px 0; color:{val_color}">{l['value']}</h3>
  <p style="margin:0; font-weight:600; color:{val_color}; font-size:0.85rem">{status_icon}</p>
  <p style="margin:4px 0 0; font-size:0.75rem; opacity:0.8">{l['rule']}</p>
  <p style="margin:2px 0 0; font-size:0.72rem; opacity:0.65">{l['applies_to']}</p>
</div>
""", unsafe_allow_html=True)
    st.markdown("---")

    # ── Group statistics chart ────────────────────────────────────────────────

    st.subheader("👥 Outcome Rates by Group")

    gs = audit['group_statistics']
    groups = list(gs.keys())
    hist_rates = [gs[g]['historical_positive_rate'] * 100 for g in groups]
    model_rates = [gs[g].get('model_positive_rate', 0) * 100 for g in groups]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Historical Rate", x=groups, y=hist_rates,
        marker_color="#6366f1", text=[f"{v:.1f}%" for v in hist_rates], textposition="outside"
    ))
    fig.add_trace(go.Bar(
        name="Model Prediction Rate", x=groups, y=model_rates,
        marker_color="#f59e0b", text=[f"{v:.1f}%" for v in model_rates], textposition="outside"
    ))
    fig.update_layout(
        barmode="group", yaxis_title="Positive Outcome Rate (%)",
        xaxis_title=audit['sensitive_col'],
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        height=380,
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(range=[0, max(max(hist_rates), max(model_rates)) * 1.25])
    )
    st.plotly_chart(fig, use_container_width=True)

    gs_df = pd.DataFrame([
        {"Group": g, "Count": gs[g]['count'],
         "% of Dataset": f"{gs[g]['percentage_of_dataset']}%",
         "Historical Rate": f"{gs[g]['historical_positive_rate']*100:.1f}%",
         "Model Rate": f"{gs[g].get('model_positive_rate', 0)*100:.1f}%"}
        for g in groups
    ])
    st.dataframe(gs_df, use_container_width=True, hide_index=True)

    # ── Counterfactual examples ───────────────────────────────────────────────

    _pairs = audit.get('counterfactuals', [])
    if _pairs:
        st.subheader("🔄 Examples From Your Uploaded Data")
        st.caption(f"Real individuals from **{_pairs[0]['disadv_group']}** who received a negative outcome, "
                   f"paired with the most similar person from **{_pairs[0]['adv_group']}** who received a positive outcome.")
        for i, pair in enumerate(_pairs):
            label = (f"Example {i+1} — {pair['disadv_group']} (Negative) vs "
                     f"{pair['adv_group']} (Positive)  |  Similarity: {pair['similarity_score']:.0%}")
            with st.expander(label):
                cf_c1, cf_c2 = st.columns(2)
                with cf_c1:
                    st.markdown(f"**❌ {pair['disadv_group']} — Negative Outcome**")
                    for feat, val in list(pair['rejected_features'].items())[:8]:
                        st.markdown(f"- **{feat}**: `{val}`")
                with cf_c2:
                    st.markdown(f"**✅ {pair['adv_group']} — Positive Outcome**")
                    for feat, val in list(pair['accepted_features'].items())[:8]:
                        st.markdown(f"- **{feat}**: `{val}`")

    # ── Feature importance chart ──────────────────────────────────────────────

    st.subheader("🔍 Feature Importance")
    st.caption("Which features most influence the model's decisions.")

    _importances = audit.get('feature_importances', {})
    if _importances:
        _total = sum(_importances.values()) or 1
        _sorted_feats = sorted(_importances.items(), key=lambda x: -x[1])
        _feat_names = [f[0] for f in _sorted_feats]
        _feat_pcts = [f[1] / _total * 100 for f in _sorted_feats]

        fig_imp = go.Figure(go.Pie(
            labels=_feat_names, values=_feat_pcts, hole=0.45,
            textinfo='label+percent',
            hovertemplate='<b>%{label}</b><br>Share of influence: %{value:.1f}%<extra></extra>',
            marker=dict(line=dict(color='rgba(0,0,0,0.15)', width=1)),
        ))
        fig_imp.update_layout(
            height=420, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=10, r=10, t=10, b=10),
            legend=dict(orientation="v", x=1.02, y=0.5), showlegend=True,
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    # ── Intersectional bias insight ───────────────────────────────────────────

    _other_attrs = [c for c in audits if c != _attr]
    if _other_attrs:
        _sec_col = _other_attrs[0]
        _df_inter = df_input.dropna(subset=[_attr, _sec_col, audit['label_col']]).copy()
        _df_inter['_intersect'] = (_df_inter[_attr].astype(str) + " + " + _df_inter[_sec_col].astype(str))
        _inter_rates = _df_inter.groupby('_intersect')[audit['label_col']].mean()
        if not _inter_rates.empty:
            _best_intersect = _inter_rates.idxmax()
            _worst_intersect = _inter_rates.idxmin()
            st.info(
                f"**Intersectional insight ({_attr} × {_sec_col}):** "
                f"The highest-performing group is **{_best_intersect}** "
                f"({_inter_rates[_best_intersect]*100:.1f}% positive rate), while the most disadvantaged is "
                f"**{_worst_intersect}** ({_inter_rates[_worst_intersect]*100:.1f}% positive rate)."
            )
            st.markdown("---")

    # ── Gemini analysis ───────────────────────────────────────────────────────

    st.subheader("🤖 Gemini AI Analysis & Recommendations")
    st.caption("Domain-specific bias analysis and concrete fix recommendations — generated by Gemini based on your exact findings.")

    if gemini_text:
        st.markdown(f'<div class="gemini-box">{_md_to_html(gemini_text)}</div>', unsafe_allow_html=True)
    elif gemini_errs.get(_attr):
        st.warning(f"Gemini unavailable: {gemini_errs[_attr]}")
    else:
        st.info("Add your Gemini API key in the sidebar to get domain-specific analysis and recommendations.")

    st.markdown("---")

    # ── Mitigation ────────────────────────────────────────────────────────────

    st.subheader("🔧 Bias Mitigation")
    st.markdown("Apply **resampling** to balance outcome rates across groups, then retrain the model.")

    if st.button("⚡ Apply Mitigation (Resampling)", type="primary", key=f"mitigate_{_attr}"):
        with st.spinner("Applying mitigation and retraining model..."):
            try:
                _s_col = audit['sensitive_col']
                _l_col = audit['label_col']
                mit_result = apply_resampling_mitigation(
                    df_input.dropna(subset=[_s_col, _l_col]), _s_col, _l_col
                )
                st.session_state['mitigations'][_attr] = mit_result
                gemini_key_used = st.session_state.get('gemini_key', os.getenv("GEMINI_API_KEY", ""))
                advice, _ = get_mitigation_advice(audit, domain_used, mit_result, gemini_key_used)
                st.session_state['mitigation_advices'][_attr] = advice
            except Exception as e:
                st.error(f"Mitigation failed: {e}")

    mitigation = st.session_state.get('mitigations', {}).get(_attr)
    if mitigation:
        before = audit['fairness_score']
        after = mitigation['fairness_score']
        delta = after - before

        mit_c1, mit_c2, mit_c3 = st.columns(3)
        mit_c1.metric("Fairness Score (Before)", f"{before}%")
        mit_c2.metric("Fairness Score (After)", f"{after}%", delta=f"+{delta:.1f}%", delta_color="normal")
        mit_c3.metric("Improvement", f"+{delta:.1f} pts")

        st.markdown("**Before vs After — Fairness Metrics**")
        comp_rows = []
        for key in audit['model_metrics']:
            m_before = audit['model_metrics'][key]
            m_after = mitigation['model_metrics'].get(key, {})
            if 'name' not in m_before:
                continue
            comp_rows.append({
                "Metric": m_before['name'],
                "Before": m_before['value'], "After": m_after.get('value', 'N/A'),
                "Before Status": "⚠️ BIASED" if m_before['biased'] else "✅ OK",
                "After Status": "⚠️ BIASED" if m_after.get('biased', False) else "✅ OK",
            })
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

        gs_after = mitigation['group_statistics']
        groups_m = list(gs_after.keys())
        rates_after = [gs_after[g].get('model_positive_rate', 0) * 100 for g in groups_m]

        fig2 = go.Figure()
        fig2.add_trace(go.Bar(
            name="Before Mitigation", x=groups_m, y=model_rates,
            marker_color="#f87171", text=[f"{v:.1f}%" for v in model_rates], textposition="outside"
        ))
        fig2.add_trace(go.Bar(
            name="After Mitigation", x=groups_m, y=rates_after,
            marker_color="#4ade80", text=[f"{v:.1f}%" for v in rates_after], textposition="outside"
        ))
        fig2.update_layout(
            barmode="group", title="Model Prediction Rates: Before vs After Mitigation",
            yaxis_title="Positive Outcome Rate (%)", height=350,
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            yaxis=dict(range=[0, max(max(model_rates), max(rates_after)) * 1.25])
        )
        st.plotly_chart(fig2, use_container_width=True)

        _mit_advice = st.session_state.get('mitigation_advices', {}).get(_attr)
        if _mit_advice:
            st.markdown("**Gemini Assessment of Mitigation**")
            st.markdown(f'<div class="gemini-box">{_md_to_html(_mit_advice)}</div>', unsafe_allow_html=True)

        st.markdown("---")
        dl_col, help_col = st.columns([3, 1])
        with dl_col:
            st.markdown("**⬇️ Download Retrained Model**")
            st.caption("A `.pkl` bundle containing the debiased model, scaler, and feature columns.")
            st.download_button(
                label="Download Mitigated Model (.pkl)",
                data=mitigation['model_pkl_bytes'],
                file_name=f"fairlens_mitigated_{_attr}.pkl",
                mime="application/octet-stream",
                key=f"dl_model_{_attr}",
            )
        with help_col:
            st.markdown("<br>", unsafe_allow_html=True)
            with st.popover("❓ How to use"):
                st.markdown("""
**Load the model in any Python project:**

```python
import pickle

with open("fairlens_mitigated_model.pkl", "rb") as f:
    bundle = pickle.load(f)

model        = bundle["model"]
scaler       = bundle["scaler"]
feature_cols = bundle["feature_cols"]
```

**Make predictions on new data:**

```python
X = your_df[feature_cols]
X_scaled = scaler.transform(X)
predictions = model.predict(X_scaled)
```

| Key | Description |
|---|---|
| `model` | Debiased LogisticRegression |
| `scaler` | Fitted StandardScaler |
| `feature_cols` | List of input columns |
""")

    st.markdown("---")

    # ── PDF Report ────────────────────────────────────────────────────────────

    st.subheader("📄 Download Audit Report")
    st.caption("Generate a PDF report suitable for compliance review or stakeholder presentation.")

    if st.button("Generate PDF Report", key=f"pdf_{_attr}"):
        with st.spinner("Generating report..."):
            try:
                pdf_buf = generate_pdf_report(
                    audit, domain_used,
                    gemini_text=gemini_text,
                    mitigation_result=mitigation
                )
                st.download_button(
                    label="⬇️ Download PDF Report",
                    data=pdf_buf,
                    file_name=f"fairlens_audit_{_attr}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                    key=f"dl_pdf_{_attr}",
                )
            except Exception as e:
                st.error(f"PDF generation failed: {e}")
