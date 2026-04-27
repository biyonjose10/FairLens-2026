import os
from google import genai
from dotenv import load_dotenv

load_dotenv()

GEMINI_MODELS = ["gemini-2.5-flash", "gemini-2.5-flash-lite"]


def _call_gemini(key, prompt):
    client = genai.Client(api_key=key, http_options={"api_version": "v1"})
    last_err = ""
    for model in GEMINI_MODELS:
        try:
            response = client.models.generate_content(model=model, contents=prompt)
            return response.text, None
        except Exception as e:
            last_err = str(e)
            continue
    return None, f"Gemini error: {last_err}"


def _build_prompt(audit_result, domain):
    gs = audit_result['group_statistics']
    mm = audit_result['model_metrics']
    sensitive = audit_result['sensitive_col']
    label = audit_result['label_col']

    group_lines = "\n".join(
        f"  - {g}: {s['historical_positive_rate']*100:.1f}% historical rate, "
        f"{s.get('model_positive_rate', 0)*100:.1f}% model-predicted rate, n={s['count']}"
        for g, s in gs.items()
    )
    metric_lines = "\n".join(
        f"  - {m['name']}: {m['value']} — {'BIASED' if m['biased'] else 'OK'} (severity: {m['severity']})"
        for m in mm.values() if 'name' in m
    )

    return f"""You are a fairness and ethics expert analyzing an AI system for bias. Use clear, direct language for a non-technical executive audience.

Domain: {domain}
Sensitive Attribute: {sensitive}
Decision Column: {label}

Group Outcome Rates:
{group_lines}

Fairness Metric Results (AI Model):
{metric_lines}

Dataset Bias Score: {audit_result['dataset_bias_score']}%
Model Bias Score: {audit_result['model_bias_score']}%

Provide your analysis in EXACTLY this structure:

**SUMMARY**
Three sentences maximum: what bias was found, how severe it is, and the most likely root cause in the historical data.

**3 ACTIONABLE RECOMMENDATIONS**
1. [First specific fix]
2. [Second specific fix]
3. [Third specific fix]

Be direct about severity. Do not soften findings."""


def get_gemini_explanation(audit_result, domain, api_key=None):
    key = api_key or os.getenv("GEMINI_API_KEY", "")
    if not key:
        return None, "No Gemini API key provided. Add your key in the sidebar."
    return _call_gemini(key, _build_prompt(audit_result, domain))


def get_fix_recommendations(audit_result, domain, api_key=None):
    key = api_key or os.getenv("GEMINI_API_KEY", "")
    if not key:
        return None, "No Gemini API key provided."

    worst_group = min(audit_result['group_statistics'].items(),
                      key=lambda x: x[1].get('model_positive_rate', 0))[0]
    biased_metrics = [m['name'] for m in audit_result['model_metrics'].values() if m.get('biased')]

    proxies = audit_result.get('proxy_correlations', {})
    high_proxies = sorted([(k, v) for k, v in proxies.items() if v > 0.4], key=lambda x: -x[1])[:3]
    proxy_str = (f"\nSuspected proxy features: {', '.join(f'{k} (r={v})' for k, v in high_proxies)}"
                 if high_proxies else "")

    prompt = f"""You are a bias remediation expert advising an organization that has just discovered AI bias.

Domain: {domain}
Sensitive Attribute: {audit_result['sensitive_col']}
Decision Column: {audit_result['label_col']}
Model Bias Score: {audit_result['model_bias_score']}%
Most disadvantaged group: {worst_group}
Biased fairness metrics: {', '.join(biased_metrics) if biased_metrics else 'None'}{proxy_str}

Give exactly 3 concrete, domain-specific actions this organization should take to reduce bias.
Each action must be specific to {domain} (not generic), actionable immediately, and 2 sentences maximum.

Format exactly as:
**Fix 1: [Short title]**
[Action]

**Fix 2: [Short title]**
[Action]

**Fix 3: [Short title]**
[Action]"""

    return _call_gemini(key, prompt)


def get_mitigation_advice(audit_result, domain, mitigation_applied, api_key=None):
    key = api_key or os.getenv("GEMINI_API_KEY", "")
    if not key:
        return None, "No Gemini API key provided."

    before = audit_result['model_bias_score']
    after = mitigation_applied.get('model_bias_score', 0)
    improvement = before - after

    prompt = f"""A bias mitigation technique (resampling) was applied to a {domain} dataset.

Before mitigation: {before}% of fairness metrics flagged as biased
After mitigation: {after}% of fairness metrics flagged as biased
Improvement: {improvement:.1f} percentage points
Sensitive attribute: {audit_result['sensitive_col']}

Write a 3-4 sentence paragraph assessing this mitigation result. Cover what the improvement means practically for the organization, whether it is sufficient, and what next steps are needed before deploying. Write as a direct assessment, not as answers to questions."""

    return _call_gemini(key, prompt)
