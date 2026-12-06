"""Fintech VoC Copilot – turn raw customer complaints into a prioritized roadmap and a PRD.

Run locally:  streamlit run app.py
"""
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import engine
import playbook

st.set_page_config(page_title="Fintech VoC Copilot", page_icon="💳", layout="wide")

PALETTE = ["#1F3A5F", "#3C7DD9", "#2BA58F", "#E0A030", "#D9534F", "#8C6BC8", "#6B7A8F", "#C2185B"]
SAMPLE = Path(__file__).parent / "data" / "complaints_themed.csv"  # works from any folder

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1200px;}
      div[data-testid="stMetricValue"] {font-size: 1.8rem;}
      .quote {border-left: 3px solid #3C7DD9; padding: .4rem .8rem; margin: .4rem 0;
              background: rgba(60,125,217,.06); border-radius: 4px; font-size: .92rem;}
      .tag {display:inline-block; padding:2px 8px; margin:2px 4px 2px 0; border-radius:10px;
            background: rgba(31,58,95,.08); font-size:.8rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def load_sample() -> pd.DataFrame:
    df = engine.load_cfpb(pd.read_csv(SAMPLE))
    return df


@st.cache_data(show_spinner="Discovering themes in your complaints…")
def analyse_upload(raw: pd.DataFrame, k: int) -> pd.DataFrame:
    df = engine.load_cfpb(raw)
    df, model = engine.fit_themes(df, k)
    names = [engine.auto_name(t) for t in model.top_terms]
    df["theme"] = df["theme_id"].map(lambda i: names[i])
    df["key_terms"] = df["theme_id"].map(lambda i: ", ".join(model.top_terms[i][:6]))
    return df


@st.cache_resource(show_spinner=False)
def triage_model(key: str, _df: pd.DataFrame):
    return engine.train_triage(_df)


@st.cache_data(show_spinner=False)
def triage_cv(key: str, _df: pd.DataFrame) -> float:
    return engine.triage_accuracy(_df)


with st.sidebar:
    st.markdown("### 💳 Fintech VoC Copilot")
    st.caption("From customer complaints to a prioritized roadmap and PRD in seconds.")
    source = st.radio("Data", ["Sample: credit card fees & interest", "Upload a CFPB export"], label_visibility="collapsed")
    if source.startswith("Upload"):
        up = st.file_uploader("CFPB Consumer Complaint CSV", type="csv")
        k = st.slider("Number of themes", 3, 10, 6)
        st.caption("Download any product's complaints at consumerfinance.gov/data-research/consumer-complaints.")
        if up is None:
            st.info("Upload a CSV to start. Showing the sample until then.")
            df, key = load_sample(), "sample"
        else:
            try:
                df, key = analyse_upload(pd.read_csv(up), k), f"{up.name}-{k}"
            except Exception as exc:  # friendly message for wrong files
                st.error(f"Couldn't read that file: {exc}")
                df, key = load_sample(), "sample"
    else:
        df, key = load_sample(), "sample"

    st.divider()
    minutes = st.slider("Analyst minutes to read & tag one complaint", 1, 10, 3)
    st.divider()
    st.markdown(
        "**Method**  \n"
        "• Themes: TF-IDF + NMF topic modeling  \n"
        "• Triage: TF-IDF + logistic regression  \n"
        "• Priority: RICE from complaint data  \n\n"
        "Data: [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/) "
        "(public, personal details redacted by CFPB)."
    )

themes = engine.theme_summary(df)
order = list(themes.index)
colors = {t: PALETTE[i % len(PALETTE)] for i, t in enumerate(order)}

# ---------------------------------------------------------------- header
st.title("Fintech Voice-of-Customer Copilot")
st.markdown(
    f"Analyzing **{len(df):,} real consumer complaints**"
    + (f" about credit card fees and interest ({df['date'].min():%b %Y} – {df['date'].max():%b %Y})" if source.startswith("Sample") and df["date"].notna().any() else "")
    + ". The copilot groups them into themes, sizes each problem, ranks what to fix first and drafts the PRD."
)

tab_over, tab_themes, tab_rice, tab_prd, tab_triage = st.tabs(
    ["📊 Overview", "🧩 Themes", "🎯 Prioritize (RICE)", "📝 PRD generator", "⚡ Triage a complaint"]
)

# ---------------------------------------------------------------- overview
with tab_over:
    hours = len(df) * minutes / 60
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Complaints analyzed", f"{len(df):,}")
    c2.metric("Themes discovered", len(themes))
    c3.metric("Closed with money back", f"{df['monetary_relief'].mean():.0%}", help="Share the company resolved with monetary relief: a signal the customer had a real case.")
    c4.metric("Analyst time saved", f"{hours:.0f} hrs", help=f"{len(df):,} complaints × {minutes} min to read and tag each by hand.")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Complaints by theme")
        bar = themes.reset_index()
        fig = px.bar(bar, x="complaints", y="theme", orientation="h", color="theme",
                     color_discrete_map=colors, text="complaints")
        fig.update_layout(showlegend=False, height=380, margin=dict(l=0, r=10, t=10, b=0),
                          yaxis_title=None, xaxis_title="Complaints")
        fig.update_yaxes(categoryorder="total ascending")
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("Monthly volume")
        if df["month"].notna().any():
            trend = df.groupby("month").size().reset_index(name="complaints")
            fig = px.area(trend, x="month", y="complaints", color_discrete_sequence=[PALETTE[1]])
            fig.update_layout(height=380, margin=dict(l=0, r=10, t=10, b=0), xaxis_title=None, yaxis_title="Complaints")
            st.plotly_chart(fig, width="stretch")
        else:
            st.caption("No dates in this file.")

    if "Company" in df:
        st.subheader("Where complaints come from")
        comp = df["Company"].str.title().value_counts().head(8).reset_index()
        comp.columns = ["Company", "Complaints"]
        fig = px.bar(comp, x="Complaints", y="Company", orientation="h", color_discrete_sequence=[PALETTE[0]])
        fig.update_layout(height=300, margin=dict(l=0, r=10, t=10, b=0), yaxis=dict(autorange="reversed", title=None))
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- themes
with tab_themes:
    st.caption("Each theme was found automatically by topic modeling. Quotes are the complaints most typical of the theme.")
    for theme, row in themes.iterrows():
        with st.expander(f"**{theme}** · {row['complaints']} complaints ({row['share']:.0%})", expanded=theme == order[0]):
            a, b, c = st.columns(3)
            a.metric("Share of complaints", f"{row['share']:.0%}")
            b.metric("Closed with money back", f"{row['monetary_relief_rate']:.0%}")
            c.metric("High-severity signals", f"{row['severity_rate']:.0%}", help="Mentions credit damage, collections, hardship, legal language or repeated contact.")
            terms = df.loc[df["theme"] == theme, "key_terms"].iloc[0]
            st.markdown("".join(f'<span class="tag">{t.strip()}</span>' for t in terms.split(",")), unsafe_allow_html=True)
            st.markdown(f"**Customer problem:** {playbook.entry(theme)['problem']}")
            for q in engine.representative(df, theme):
                st.markdown(f'<div class="quote">“{q}”</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- RICE
with tab_rice:
    st.caption("Reach = complaints in the theme · Impact = money-back and severity rates (1–3) · "
               "Confidence = sample size · Effort = person-months (edit it). Change any value and the ranking updates.")
    base = engine.rice_table(themes, {t: playbook.entry(t)["effort"] for t in order})
    edited = st.data_editor(
        base[["Reach", "Impact", "Confidence", "Effort"]].reset_index().rename(columns={"theme": "Theme"}),
        hide_index=True, width="stretch", disabled=["Theme", "Reach"],
        column_config={
            "Impact": st.column_config.NumberColumn(min_value=0.25, max_value=3.0, step=0.25),
            "Confidence": st.column_config.NumberColumn(min_value=0.1, max_value=1.0, step=0.1, format="percent"),
            "Effort": st.column_config.NumberColumn("Effort (person-months)", min_value=0.25, max_value=12.0, step=0.25),
        },
        key=f"rice-{key}",
    )
    ranked = engine.score(edited.set_index("Theme"))
    st.session_state["top_theme"] = ranked.index[0]
    fig = px.bar(ranked.reset_index(), x="RICE", y="Theme", orientation="h", text="RICE",
                 color="Theme", color_discrete_map=colors)
    fig.update_layout(showlegend=False, height=360, margin=dict(l=0, r=10, t=10, b=0), yaxis_title=None)
    fig.update_yaxes(categoryorder="total ascending")
    st.plotly_chart(fig, width="stretch")
    st.success(f"**Recommendation:** build for **{ranked.index[0]}** first "
               f"(RICE {ranked['RICE'].iloc[0]:.0f}, next best {ranked['RICE'].iloc[1]:.0f}).")

# ---------------------------------------------------------------- PRD
with tab_prd:
    top = st.session_state.get("top_theme", order[0])
    theme = st.selectbox("Theme", order, index=order.index(top) if top in order else 0,
                         help="Defaults to the top RICE theme.")
    row, pb = themes.loc[theme], playbook.entry(theme)
    sub = df[df["theme"] == theme]
    months = max(sub["month"].nunique(), 1)
    per_month = len(sub) / months
    quotes = engine.representative(df, theme, 2)
    companies = ", ".join(sub["Company"].str.title().value_counts().head(3).index) if "Company" in sub else "n/a"

    prd = f"""# PRD: {theme}

*Draft generated {date.today():%B %d, %Y} by Fintech VoC Copilot from {len(df):,} CFPB complaints.*

## 1. Problem
{pb['problem']}

**Evidence**
- {len(sub)} complaints ({row['share']:.0%} of all complaints analyzed), about {per_month:.1f} a month
- {row['monetary_relief_rate']:.0%} were closed with money back to the customer, so many complaints were valid
- {row['severity_rate']:.0%} mention credit damage, collections, hardship, legal language or repeated contact
- Most affected issuers: {companies}

**Voice of the customer**
""" + "\n".join(f"> “{q}”\n" for q in quotes) + f"""
## 2. Goals and success metrics
| Metric | Baseline | Target |
|---|---|---|
| Complaints in this theme per month | {per_month:.1f} | {per_month * 0.6:.1f} (−40% in 2 quarters) |
| Complaints closed with money back | {row['monetary_relief_rate']:.0%} | {row['monetary_relief_rate'] * 0.5:.0%} (fix the cause, not the refund) |
""" + "".join(f"| {m} | Measure in week 1 | Set after baseline |\n" for m in pb["metrics"]) + f"""
## 3. Proposed solutions
""" + "\n".join(f"{i}. {s}" for i, s in enumerate(pb["solutions"], 1)) + f"""

## 4. Scope
- **In scope (MVP):** solution 1, behind a feature flag for 10% of affected customers
- **Next:** solutions 2–{len(pb['solutions'])} after the MVP shows a measurable drop in complaints
- **Out of scope:** changes to pricing or fee amounts (needs separate business approval)

## 5. Users
Credit card customers affected by {theme.lower()}; frontline support agents who handle these calls; compliance reviewers.

## 6. Risks and open questions
- Fee waivers and refunds reduce revenue: model the cost against support and regulatory costs
- Changes to notices or disclosures need legal and compliance review
- Complaints are a lagging signal: pair them with support call tags and in-app feedback

## 7. Next steps
1. Validate the root cause in 5–8 customer interviews
2. Size revenue impact with finance
3. Write user stories and acceptance criteria for the MVP
"""
    st.markdown(prd)
    st.download_button("⬇️ Download PRD (.md)", prd, file_name=f"PRD - {theme.split(':')[0]}.md", mime="text/markdown")

# ---------------------------------------------------------------- triage
with tab_triage:
    model = triage_model(key, df)
    acc = triage_cv(key, df)
    st.caption(f"Paste a new complaint. The model routes it to a theme and flags urgency. "
               f"Accuracy on held-out complaints: **{acc:.0%}** (5-fold cross-validation).")
    text = st.text_area("Complaint", value="I set up autopay months ago but this month the payment did not go through and "
                        "I was charged a $41 late fee and interest. I called three times and nobody will remove it. "
                        "Now my credit score dropped.", height=140)
    if text.strip():
        probs = pd.Series(model.predict_proba([engine.clean(text).lower()])[0], index=model.classes_).sort_values(ascending=False)
        flags = engine.severity_flags(text)
        a, b = st.columns([2, 1])
        with a:
            st.markdown(f"#### Routed to: {probs.index[0]}")
            st.progress(float(probs.iloc[0]), text=f"Match probability {probs.iloc[0]:.0%} (vs {1/len(probs):.0%} by chance)")
            top4 = probs.head(4).rename_axis("Theme").reset_index(name="Probability")
            fig = px.bar(top4, x="Probability", y="Theme", orientation="h",
                         color="Theme", color_discrete_map=colors)
            fig.update_layout(showlegend=False, height=220, margin=dict(l=0, r=10, t=10, b=0),
                              xaxis=dict(title="Probability", tickformat=".0%"), yaxis_title=None)
            fig.update_yaxes(categoryorder="total ascending")
            st.plotly_chart(fig, width="stretch")
        with b:
            st.markdown("#### Urgency")
            if flags:
                st.error("High priority")
                for f in flags:
                    st.markdown(f"• {f}")
            else:
                st.success("Standard queue")
            st.markdown("#### Suggested fix")
            st.markdown(playbook.entry(probs.index[0])["solutions"][0])

st.divider()
st.caption("Built by Samarth Yadav · Python, scikit-learn, Streamlit · Data: CFPB Consumer Complaint Database (public domain)")
