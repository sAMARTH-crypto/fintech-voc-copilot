"""Core analysis engine for the Fintech VoC Copilot.

Everything runs locally with scikit-learn: no API keys, no external calls.
  * Theme discovery   – TF-IDF + NMF topic modeling on complaint narratives
  * Prioritization    – RICE scoring derived from the complaint data
  * Triage            – TF-IDF + logistic regression for new complaints
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

TEXT = "Consumer complaint narrative"
N_THEMES = 7
SEED = 42

DOMAIN_STOP = {
    "credit", "card", "account", "bank", "told", "called", "said", "did", "just",
    "time", "asked", "received", "xx", "xxxx", "year", "years", "would", "also",
}
STOP_WORDS = list(ENGLISH_STOP_WORDS | DOMAIN_STOP)

# Keywords that make a complaint more urgent for a product team.
SEVERITY_TERMS = {
    "Credit score damage": r"credit (score|report)|reported late|credit bureau",
    "Collections": r"collection",
    "Financial hardship": r"hardship|disabilit|medical|unemploy|fixed income|social security",
    "Legal / regulatory": r"illegal|unlawful|attorney|lawyer|lawsuit|cfpb|card act|regulation|deceptive",
    "Repeated contact": r"(called|contacted|spoke).{0,40}(several|multiple|numerous|many) times|again and again",
}


def clean(text: str) -> str:
    text = re.sub(r"X{2,}[/X\d]*", " ", str(text))
    text = re.sub(r"\{\$[\d.,]+\}", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def readable(text: str, limit: int = 260) -> str:
    """Redacted narrative -> short quote for the UI."""
    t = re.sub(r"X{2,}[/X\d]*(/X{2,}[/X\d]*)*", "[redacted]", str(text))
    t = re.sub(r"\{(\$[\d.,]+)\}", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) <= limit:
        return t
    cut = t[:limit]
    end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    return (cut[: end + 1] if end > limit * 0.5 else cut.rsplit(" ", 1)[0] + "…")


def severity_flags(text: str) -> list[str]:
    low = str(text).lower()
    return [name for name, pat in SEVERITY_TERMS.items() if re.search(pat, low)]


def load_cfpb(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise a CFPB Consumer Complaint Database export."""
    if TEXT not in df.columns:
        raise ValueError(f"The file needs a '{TEXT}' column (standard CFPB export).")
    out = df[df[TEXT].notna() & (df[TEXT].astype(str).str.len() > 40)].copy()
    out["date"] = pd.to_datetime(out.get("Date received"), errors="coerce", format="mixed")
    out["month"] = out["date"].dt.to_period("M").dt.to_timestamp()
    resp = out.get("Company response to consumer", pd.Series("", index=out.index)).fillna("")
    out["monetary_relief"] = resp.str.contains("monetary relief", case=False) & ~resp.str.contains("non-monetary", case=False)
    out["clean"] = out[TEXT].map(clean)
    out["flags"] = out[TEXT].map(severity_flags)
    out["severe"] = out["flags"].map(bool)
    return out.reset_index(drop=True)


@dataclass
class ThemeModel:
    vectorizer: TfidfVectorizer
    nmf: NMF
    top_terms: list[list[str]]


def fit_themes(df: pd.DataFrame, k: int = N_THEMES) -> tuple[pd.DataFrame, ThemeModel]:
    k = max(2, min(k, len(df) // 15 or 2))
    vec = TfidfVectorizer(stop_words=STOP_WORDS, max_df=0.6, min_df=min(5, max(2, len(df) // 60)), ngram_range=(1, 2))
    X = vec.fit_transform(df["clean"].str.lower())
    nmf = NMF(n_components=k, random_state=SEED, init="nndsvda", max_iter=800)
    W = nmf.fit_transform(X)
    terms = vec.get_feature_names_out()
    top = [[terms[i] for i in comp.argsort()[-8:][::-1]] for comp in nmf.components_]
    out = df.copy()
    out["theme_id"] = W.argmax(1)
    out["theme_weight"] = W.max(1) / (W.sum(1) + 1e-9)
    return out, ThemeModel(vec, nmf, top)


def auto_name(terms: list[str]) -> str:
    uniq = []
    for t in terms:
        if not any(t in u or u in t for u in uniq):
            uniq.append(t)
        if len(uniq) == 3:
            break
    return " / ".join(w.title() for w in uniq)


def theme_summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("theme", sort=False)
    s = pd.DataFrame({
        "complaints": g.size(),
        "share": g.size() / len(df),
        "monetary_relief_rate": g["monetary_relief"].mean(),
        "severity_rate": g["severe"].mean(),
    })
    if "Company" in df:
        s["top_company"] = g["Company"].agg(lambda c: c.value_counts().index[0].title() if len(c) else "")
    return s.sort_values("complaints", ascending=False)


def rice_table(summary: pd.DataFrame, effort: dict[str, float]) -> pd.DataFrame:
    s = summary.copy()
    raw = 0.6 * s["monetary_relief_rate"] + 0.4 * s["severity_rate"]
    ranks = raw.rank(pct=True)
    s["Reach"] = s["complaints"]
    s["Impact"] = np.select([ranks > 2 / 3, ranks > 1 / 3], [3.0, 2.0], 1.0)
    s["Confidence"] = np.select([s["complaints"] >= 40, s["complaints"] >= 25], [0.8, 0.7], 0.5)
    s["Effort"] = [effort.get(t, 2.0) for t in s.index]
    return s


def score(rice: pd.DataFrame) -> pd.DataFrame:
    r = rice.copy()
    r["RICE"] = (r["Reach"] * r["Impact"] * r["Confidence"] / r["Effort"].clip(lower=0.25)).round(1)
    return r.sort_values("RICE", ascending=False)


def representative(df: pd.DataFrame, theme: str, n: int = 3) -> list[str]:
    sub = df[df["theme"] == theme].sort_values("theme_weight", ascending=False)
    sub = sub[sub[TEXT].str.len().between(150, 1800)]
    heavy = sub[TEXT].str[:300].str.count(r"X{2,}") > 3   # skip letter headers full of redactions
    sub = pd.concat([sub[~heavy], sub[heavy]])
    return [readable(t) for t in sub[TEXT].head(n)]


def train_triage(df: pd.DataFrame):
    model = make_pipeline(
        TfidfVectorizer(stop_words=STOP_WORDS, ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )
    model.fit(df["clean"].str.lower(), df["theme"])
    return model


def triage_accuracy(df: pd.DataFrame) -> float:
    model = make_pipeline(
        TfidfVectorizer(stop_words=STOP_WORDS, ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )
    folds = int(min(5, df["theme"].value_counts().min()))
    if folds < 2:
        return float("nan")
    return float(cross_val_score(model, df["clean"].str.lower(), df["theme"], cv=folds).mean())
