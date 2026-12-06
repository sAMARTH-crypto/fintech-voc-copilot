"""Rebuild data/complaints_themed.csv from the raw CFPB export.

Run once:  python build_dataset.py
The app reads the themed file, so it starts instantly on Streamlit Cloud.
"""
import pandas as pd

import engine

THEME_NAMES = {
    0: "Deferred & promotional interest surprises",
    1: "Late fees on small or on-time payments",
    2: "Annual fee refunds & downgrades",
    3: "Paper statement fees",
    4: "Fee stacking & unexplained charges",
    5: "Formal disputes: rate hikes & closure requests",
    6: "High interest & payment posting issues",
}

if __name__ == "__main__":
    raw = pd.read_csv("data/source_complaints.csv")
    df = engine.load_cfpb(raw)
    df, model = engine.fit_themes(df, engine.N_THEMES)
    for i, terms in enumerate(model.top_terms):
        print(i, THEME_NAMES[i], "<-", ", ".join(terms[:5]))
    df["theme"] = df["theme_id"].map(THEME_NAMES)
    df["key_terms"] = df["theme_id"].map(lambda i: ", ".join(model.top_terms[i][:6]))
    keep = ["Complaint ID", "Date received", "Company", "Sub-issue", "Company response to consumer",
            engine.TEXT, "theme", "theme_weight", "key_terms"]
    df[keep].to_csv("data/complaints_themed.csv", index=False)
    print(f"Saved {len(df)} complaints. Triage accuracy (5-fold CV): {engine.triage_accuracy(df):.1%}")
