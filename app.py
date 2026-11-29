"""Streamlit app: the same analysis as the command line, in the browser.

One page with three parts: the MVP race of a chosen season, the accuracy
over all seasons and what the model weighs. It only calls functions of
src/ (no new logic) and shows their charts with st.pyplot.

Usage:
    streamlit run app.py
"""

import os

import streamlit as st

from src.data import load_data, clean_data, eligible_players
from src.model import evaluate, top_k_hits, coefficients
from src import plots

DATA = os.path.join("data", "player_mvp_stats.csv")  # SAME CSV AS THE COMMAND LINE


@st.cache_data  # RUN ONCE, NOT ON EVERY CLICK
def load():
    """Load, clean and filter the dataset."""

    return eligible_players(clean_data(load_data(DATA)))


@st.cache_data  # 31 MODELS: THE SLOW PART
def evaluate_all(df):
    """Predict every season (see model.evaluate)."""

    return evaluate(df)


df = load()
summary, predictions = evaluate_all(df)

st.title("NBA MVP Predictor")
st.write("A linear regression trained on the other seasons predicts the MVP vote share "
         "of every player (NBA seasons 1991-2021).")

# 1. ONE SEASON
st.header("MVP race of one season")

seasons = sorted(df["Year"].unique())
season = st.selectbox("Season (end year, 2016 = 2015-16)", seasons, index=seasons.index(2016))
top = st.slider("Players shown", 3, 10, 5)

result = predictions[predictions["Year"] == season]  # ALREADY COMPUTED BY evaluate
row = summary[summary["Year"] == season].iloc[0]  # PREDICTED VS REAL MVP

st.metric("Predicted MVP", row["Predicted MVP"])
if row["Correct"]:
    st.success(f"Correct: {row['Real MVP']} won the MVP.")
else:
    st.error(f"Wrong: the real MVP was {row['Real MVP']} (rank {row['MVP rank']} in the model).")

table = result.head(top)[["Rank", "Player", "Tm", "Predicted", "Share"]].round(3)  # SAME 3 DECIMALS AS THE CLI
table.columns = ["Rank", "Player", "Team", "Predicted share", "Real share"]  # CLEAR NAMES FOR THE USER
st.dataframe(table, hide_index=True)
st.pyplot(plots.season_chart(result, top))

# 2. ALL SEASONS
st.header("How often is the model right?")

left, right = st.columns(2)
left.metric("Top-1 accuracy", f"{top_k_hits(summary, 1)} / {len(summary)}")
right.metric("Top-3 accuracy", f"{top_k_hits(summary, 3)} / {len(summary)}")

st.pyplot(plots.accuracy_chart(summary))
st.pyplot(plots.actual_vs_predicted_chart(predictions))
st.caption("All MVPs are above the line: the model ranks well, but the predicted share is too low for the winners.")

# 3. WHAT THE MODEL WEIGHS
st.header("What makes an MVP?")

st.pyplot(plots.coefficients_chart(coefficients(df)))
st.caption("Points and team record weigh the most: the MVP is the top scorer of a winning team.")
