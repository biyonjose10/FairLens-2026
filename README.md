# FairLens — AI Bias Detection Platform

**Google Solution Challenge 2026**

FairLens helps organisations detect, understand, and reduce discriminatory patterns in AI decision-making systems. Upload any CSV dataset, select a sensitive attribute (gender, race, age, etc.), and FairLens audits it for bias across 4 fairness metrics — then suggests and applies mitigation strategies, all powered by Gemini AI.

---

## What It Does

- **Bias Detection** — runs 4 fairness metrics (Demographic Parity, Disparate Impact, Equal Opportunity, Equalized Odds) on any uploaded CSV
- **AI Explanation** — Gemini AI explains the bias findings in plain language and recommends domain-specific fixes
- **Bias Mitigation** — applies resampling to reduce detected bias and shows before/after comparison
- **PDF Report** — generates a downloadable audit report with a certified-fair badge for compliant models
- **Multi-attribute Support** — audits multiple sensitive attributes simultaneously in separate tabs
- **Regulatory Compliance Check** — screens against GDPR, EU AI Act, US Equal Credit Opportunity Act, and Fair Housing Act

## SDG Alignment

**SDG 10 — Reduced Inequalities**: FairLens directly targets algorithmic discrimination in hiring, lending, healthcare, education, and criminal justice — domains where AI bias perpetuates systemic inequality.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| ML / Fairness Engine | scikit-learn, NumPy (custom fairness metrics) |
| AI Explanation | Google Gemini 2.5 Flash |
| PDF Generation | fpdf2 |
| Data | Pandas |

---

## Run Locally

```bash
git clone https://github.com/biyonjose10/FairLens.git
cd FairLens
pip install -r requirements.txt
```

Create a `.env` file:
```
GEMINI_API_KEY=your_key_here
```

Then run:
```bash
streamlit run app.py
```

---

## Sample Dataset

`sample_data/hiring_dataset.csv` — 600-row hiring dataset with gender and race bias baked in. Load it from the sidebar to see FairLens in action immediately.

---

## Project Structure

```
app.py               # Main Streamlit UI
bias_engine.py       # 4 fairness metrics + logistic regression model
mitigator.py         # Resampling-based bias mitigation
gemini_explainer.py  # Gemini AI integration
report_generator.py  # PDF audit report generator
badge_generator.py   # Certified-fair SVG badge
sample_data/         # Sample hiring dataset
```
