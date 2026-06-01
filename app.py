import os
import base64
from math import pow
from textwrap import dedent

import pandas as pd
import requests
import streamlit as st

# ==========================
# PAGE SETUP
# ==========================

st.set_page_config(
    page_title="SBT EDGE",
    page_icon="📈",
    layout="wide"
)

# ==========================
# SETTINGS
# ==========================

YEAR = 2026

START_RATING = 1500
K_FACTOR = 40
HOME_ADVANTAGE = 73

USER_AGENT = "Jayden AFL Predictor - jayken305@gmail.com"

# ==========================
# STYLING
# ==========================

def load_css():
    with open("sbt_edge_logo.png", "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode()

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image:
                linear-gradient(rgba(2,8,18,0.88), rgba(2,8,18,0.92)),
                url("data:image/png;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}

        [data-testid="stMetric"] {{
            background: rgba(10, 16, 28, 0.80);
            border: 1px solid rgba(0, 163, 255, 0.45);
            border-radius: 18px;
            padding: 22px;
            box-shadow: 0 0 18px rgba(0,163,255,0.12);
        }}

        .stButton button {{
            background: linear-gradient(90deg, #0077ff, #00aaff);
            color: white;
            border-radius: 12px;
            border: 1px solid #00aaff;
            font-weight: bold;
            padding: 0.7rem 1.4rem;
            box-shadow: 0 0 16px rgba(0,163,255,0.25);
        }}

        .stButton button:hover {{
            border: 1px solid #66ccff;
            box-shadow: 0 0 25px rgba(0,163,255,0.55);
        }}
        </style>
        """,
        unsafe_allow_html=True
    )


load_css()

# ==========================
# API
# ==========================

def squiggle(query: str, **params):
    url = "https://api.squiggle.com.au/"
    params = {"q": query, **params}
    headers = {"User-Agent": USER_AGENT}

    response = requests.get(
        url,
        params=params,
        headers=headers,
        timeout=20
    )

    response.raise_for_status()
    return response.json()

# ==========================
# ELO MODEL
# ==========================

def expected_score(rating_a, rating_b):
    return 1 / (1 + pow(10, (rating_b - rating_a) / 400))


def build_elo(games_df):
    teams = sorted(
        set(games_df["hteam"].dropna())
        | set(games_df["ateam"].dropna())
    )

    elo = {
        team: START_RATING
        for team in teams
    }

    completed = games_df[
        games_df["complete"] == 100
    ].copy()

    completed = completed.sort_values(
        ["round", "date"]
    )

    for _, game in completed.iterrows():
        home = game["hteam"]
        away = game["ateam"]

        home_rating = elo[home] + HOME_ADVANTAGE
        away_rating = elo[away]

        home_expected = expected_score(
            home_rating,
            away_rating
        )

        if game["hscore"] > game["ascore"]:
            home_actual = 1
        elif game["hscore"] < game["ascore"]:
            home_actual = 0
        else:
            home_actual = 0.5

        margin = abs(
            game["hscore"] - game["ascore"]
        )

        margin_multiplier = max(
            1,
            margin / 30
        )

        change = (
            K_FACTOR
            * margin_multiplier
            * (home_actual - home_expected)
        )

        elo[home] += change
        elo[away] -= change

    return elo

# ==========================
# SQUIGGLE CONSENSUS
# ==========================

def get_squiggle_consensus(tips_df, game_id, home, away):
    game_tips = tips_df[
        tips_df["gameid"] == game_id
    ]

    home_votes = 0
    away_votes = 0

    for _, row in game_tips.iterrows():
        tipped_team = str(
            row.get("tip", "")
        ).strip()

        if tipped_team == home:
            home_votes += 1
        elif tipped_team == away:
            away_votes += 1

    if home_votes > away_votes:
        return home, f"{home_votes}-{away_votes}"

    if away_votes > home_votes:
        return away, f"{home_votes}-{away_votes}"

    return "No consensus", f"{home_votes}-{away_votes}"

# ==========================
# RISK + EDGE SCORE
# ==========================

def risk_rating(elo_tip, squiggle_tip, confidence):
    if squiggle_tip == "No consensus":
        return "HIGH"

    if elo_tip == squiggle_tip and confidence >= 70:
        return "LOW"

    if elo_tip == squiggle_tip and confidence >= 60:
        return "MEDIUM"

    if elo_tip == squiggle_tip:
        return "MEDIUM"

    return "HIGH"


def calculate_edge_score(confidence, risk):
    if risk == "LOW":
        risk_bonus = 1.5
    elif risk == "MEDIUM":
        risk_bonus = 0.5
    else:
        risk_bonus = -1.0

    edge_score = (confidence / 10) + risk_bonus

    edge_score = max(
        1,
        min(10, edge_score)
    )

    return round(edge_score, 1)

# ==========================
# PREDICTIONS
# ==========================

def make_predictions(round_number):
    games_data = squiggle(
        "games",
        year=YEAR
    )

    tips_data = squiggle(
        "tips",
        year=YEAR
    )

    games_df = pd.DataFrame(
        games_data["games"]
    )

    tips_df = pd.DataFrame(
        tips_data["tips"]
    )

    elo = build_elo(games_df)

    upcoming = games_df[
        (games_df["round"] == round_number)
        & (games_df["complete"] < 100)
    ].copy()

    rows = []

    for _, game in upcoming.iterrows():
        home = game["hteam"]
        away = game["ateam"]
        game_id = game["id"]

        home_rating = elo[home] + HOME_ADVANTAGE
        away_rating = elo[away]

        home_prob = expected_score(
            home_rating,
            away_rating
        )

        away_prob = 1 - home_prob

        if home_prob >= away_prob:
            elo_tip = home
        else:
            elo_tip = away

        confidence = max(
            home_prob,
            away_prob
        ) * 100

        squiggle_tip, squiggle_votes = (
            get_squiggle_consensus(
                tips_df,
                game_id,
                home,
                away
            )
        )

        risk = risk_rating(
            elo_tip,
            squiggle_tip,
            confidence
        )

        edge_score = calculate_edge_score(
            confidence,
            risk
        )

        rows.append({
            "Match": f"{home} v {away}",
            "Final Tip": elo_tip,
            "Elo Confidence": round(confidence, 1),
            "Edge Score": edge_score,
            "Home Win %": round(home_prob * 100, 1),
            "Away Win %": round(away_prob * 100, 1),
            "Squiggle Tip": squiggle_tip,
            "Squiggle Votes": squiggle_votes,
            "Risk": risk
        })

    return pd.DataFrame(rows)

# ==========================
# HERO SECTION
# ==========================

st.markdown(
    "<h1 style='text-align:center; font-size:82px; color:white; margin-bottom:0;'>SBT EDGE</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<h3 style='text-align:center; color:#00A3FF; margin-top:10px;'>AFL Prediction Engine</h3>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center; color:#CCCCCC; font-size:18px;'>Validated Elo Model • 69.36% Accuracy</p>",
    unsafe_allow_html=True
)

# ==========================
# KPI CARDS
# ==========================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Model Accuracy",
        "69.36%"
    )

with col2:
    st.metric(
        "Historical Games",
        "2,716"
    )

with col3:
    st.metric(
        "Model Version",
        "V1.0"
    )

# ==========================
# ROUND SELECTOR
# ==========================

round_number = st.number_input(
    "Round to predict",
    min_value=1,
    max_value=30,
    value=13,
    step=1
)

# ==========================
# RUN PREDICTOR
# ==========================

if st.button("Run Predictor"):

    with st.spinner("Running SBT EDGE..."):
        df = make_predictions(round_number)

    if df.empty:
        st.warning("No upcoming games found for this round.")

    else:
        st.subheader(f"🏉 Round {round_number} Predictions")

        # --------------------------
        # BEST PICK OF THE ROUND
        # --------------------------

        best_pick = df.sort_values(
            "Edge Score",
            ascending=False
        ).iloc[0]

        st.success(
            f'🏆 BEST PICK OF THE ROUND: '
            f'{best_pick["Final Tip"]} '
            f'({best_pick["Match"]}) | '
            f'Confidence {best_pick["Elo Confidence"]}% | '
            f'Edge {best_pick["Edge Score"]}/10'
        )

        # --------------------------
        # PREDICTION CARDS
        # --------------------------

        for _, row in df.iterrows():

            risk = row["Risk"]

            if risk == "LOW":
                risk_display = "🟢 LOW"
            elif risk == "MEDIUM":
                risk_display = "🟡 MEDIUM"
            else:
                risk_display = "🔴 HIGH"

            with st.container(border=True):

                st.subheader(row["Match"])

                col1, col2, col3, col4, col5 = st.columns(5)

                with col1:
                    st.caption("FINAL TIP")
                    st.write(f'**{row["Final Tip"]}**')

                with col2:
                    st.caption("CONFIDENCE")
                    st.write(f'**{row["Elo Confidence"]}%**')

                with col3:
                    st.caption("EDGE SCORE")
                    st.write(f'**{row["Edge Score"]}/10**')

                with col4:
                    st.caption("SQUIGGLE")
                    st.write(f'**{row["Squiggle Tip"]}**')
                    st.caption(f'Votes: {row["Squiggle Votes"]}')

                with col5:
                    st.caption("RISK")
                    st.write(f'**{risk_display}**')

        # --------------------------
        # PICK GROUPS
        # --------------------------

        safe = df[df["Risk"] == "LOW"]
        solid = df[df["Risk"] == "MEDIUM"]
        danger = df[df["Risk"] == "HIGH"]

        group_col1, group_col2, group_col3 = st.columns(3)

        with group_col1:
            st.subheader("🔥 Best Picks")

            if safe.empty:
                st.write("No low-risk picks found.")
            else:
                for _, row in safe.iterrows():
                    st.success(
                        f'{row["Final Tip"]} '
                        f'({row["Elo Confidence"]}%) '
                        f'Edge {row["Edge Score"]}/10'
                    )

        with group_col2:
            st.subheader("🟡 Solid Picks")

            if solid.empty:
                st.write("No medium-risk picks found.")
            else:
                for _, row in solid.iterrows():
                    st.info(
                        f'{row["Final Tip"]} '
                        f'({row["Elo Confidence"]}%) '
                        f'Edge {row["Edge Score"]}/10'
                    )

        with group_col3:
            st.subheader("⚠️ Danger Games")

            if danger.empty:
                st.write("No high-risk games.")
            else:
                for _, row in danger.iterrows():
                    st.warning(
                        f'{row["Match"]} → '
                        f'{row["Final Tip"]} '
                        f'({row["Elo Confidence"]}%)'
                    )

        # --------------------------
        # CSV EXPORT
        # --------------------------

        os.makedirs("outputs", exist_ok=True)

        output_path = f"outputs/round_{round_number}_app_tips.csv"

        df.to_csv(output_path, index=False)

        st.success(f"Saved CSV to {output_path}")