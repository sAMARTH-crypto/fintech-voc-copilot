# Fintech Voice-of-Customer Copilot

**Turn raw customer complaints into a prioritized roadmap and a ready-to-review PRD in seconds.**

Product teams in banking and payments sit on thousands of customer complaints but rarely have time to read them. This copilot reads real complaints from the CFPB Consumer Complaint Database, finds the recurring problems, sizes each one, ranks what to fix first with RICE, and drafts the PRD for the top problem.

![Overview](docs/overview.png)

## Results on the bundled dataset

| | |
|---|---|
| Complaints analyzed | **337** real CFPB complaints about credit card fees and interest (Jan 2024 – Mar 2026) |
| Themes discovered | **7**, e.g. fee stacking, deferred-interest surprises, late fees on on-time payments |
| Triage accuracy | **80%** routing new complaints to the right theme (5-fold cross-validation; 14% by chance) |
| Analyst time saved | **~17 hours** to read and tag the same set by hand (at 3 min per complaint) |
| Top priority found | **Fee stacking & unexplained charges** (RICE 74; 18% of complaints, 37% closed with money back) |

## What it does

| Tab | Product question it answers |
|---|---|
| 📊 **Overview** | How many complaints, how fast are they coming in, and which issuers? |
| 🧩 **Themes** | What are customers actually upset about? Shows key terms, severity and real customer quotes for each theme |
| 🎯 **Prioritize (RICE)** | What should we fix first? Reach, Impact and Confidence come from the data; Effort is editable and the ranking updates live |
| 📝 **PRD generator** | One-click PRD with problem, evidence, customer quotes, baseline and target metrics, solutions, scope and risks. Downloadable |
| ⚡ **Triage** | Where should a new complaint go, and is it urgent? Routes to a theme and flags credit damage, collections, hardship or legal risk |

You can also **upload any CFPB export** (mortgages, checking accounts, money transfer apps…) and it finds that product's themes automatically.

![Prioritize](docs/prioritize.png)

## How it works

```
CFPB complaints ──► clean & redact ──► TF-IDF ──► NMF topic model ──► 7 themes
                                                       │
            money-back rate + severity signals ────────┼──► RICE score ──► PRD draft
                                                       │
       new complaint ──► TF-IDF + logistic regression ─┴──► theme + urgency
```

* **Theme discovery:** TF-IDF features with NMF topic modeling (unsupervised NLP)
* **Impact:** share of complaints closed with monetary relief (60%) plus severity signals (40%)
* **Confidence:** sample size (80% for 40+ complaints, 70% for 25+, else 50%)
* **Triage:** TF-IDF + logistic regression trained on the discovered themes

No API keys and no paid services. Everything runs in the app with scikit-learn.

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Project structure

```
app.py               Streamlit app (5 tabs)
engine.py            Theme model, RICE scoring, triage model
playbook.py          Product playbook: problem, solutions and metrics for each theme
build_dataset.py     Rebuilds data/complaints_themed.csv from the raw export
data/                Real CFPB complaints (raw + themed)
docs/                Screenshots
```

## Data

[CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/), a public-domain U.S. government dataset. Narratives are published only with consumer consent, and the CFPB removes personal information (shown as XXXX). The sample covers credit card complaints about fees or interest.

## Author

**Samarth Yadav**, Product Manager · [LinkedIn](https://www.linkedin.com/in/yadavsamarth98/)
