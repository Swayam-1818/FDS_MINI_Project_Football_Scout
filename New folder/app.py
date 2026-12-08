
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import base64

# PAGE CONFIGURATION

st.set_page_config(
    page_title="Football Player Analytics",
    page_icon="⚽",
    layout="wide"
)

# LOAD DATA

@st.cache_data
def load_data():
    return pd.read_csv("football_players_clean.csv")

df = load_data()

# LOAD MODELS

@st.cache_resource
def load_models():
    return {
        "Naive Bayes": joblib.load("naive_bayes_model.pkl"),
        "LDA": joblib.load("lda_model.pkl"),
        "QDA": joblib.load("qda_model.pkl"),
        "Regression": joblib.load("regression_model.pkl")
    }

models = load_models()

best_model = models["QDA"]
reg_model = models["Regression"]

features = [
    "pace", "shooting", "passing",
    "dribbling", "defending", "physic"
]

# STADIUM BACKGROUND

import requests
import base64

@st.cache_data(show_spinner=False)
def get_background():

    image_url = (
        "https://images.unsplash.com/"
        "photo-1522778119026-d647f0596c20"
        "?auto=format&fit=crop&w=1920&q=85"
    )

    try:
        response = requests.get(image_url, timeout=10)
        response.raise_for_status()

        return base64.b64encode(
            response.content
        ).decode()

    except requests.RequestException:
        return ""

background = get_background()

st.markdown(f"""
<style>

.stApp {{
    background-image:
    linear-gradient(
        rgba(5,15,28,0.78),
        rgba(5,15,28,0.78)
    ),
    url("data:image/jpeg;base64,{background}");

    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}}

[data-testid="stSidebar"] {{
    background-color: rgba(8,19,33,0.96);
    border-right: 1px solid #294359;
}}

[data-testid="stMetric"] {{
    background: rgba(20,36,56,0.85);
    border: 1px solid #294359;
    padding: 20px;
    border-radius: 16px;
}}

[data-testid="stMetricValue"] {{
    color: #2DD4BF;
    font-weight: bold;
}}

.main-title {{
    font-family: Georgia, serif;
    font-style: italic;
    font-size: 40px;
    font-weight: bold;
    color: #F1F5F9;
    text-align: center;
}}

.subtitle {{
    color: #94A3B8;
    font-size: 17px;
    text-align: center;
    margin-bottom: 25px;
}}

h2, h3 {{
    color: #2DD4BF !important;
}}

[data-testid="stDataFrame"] {{
    border: 1px solid #294359;
    border-radius: 12px;
}}

</style>
""", unsafe_allow_html=True)

# CHART DESIGN

def style_chart(fig):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#F1F5F9",
        margin=dict(l=20, r=20, t=45, b=20)
    )

    return fig

# MAIN TITLE

st.markdown(
    '<div class="main-title">'
    '⚽ FOOTBALL PLAYER ANALYTICS'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Player Performance Analytics and Intelligent '
    'Recommendation System Using Data Science'
    '</div>',
    unsafe_allow_html=True
)

# SIDEBAR

st.sidebar.title("⚽ Football Analytics")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Club Analysis",
        "Player Analysis",
        "Position Prediction",
        "Market Value Prediction",
        "Player Comparison",
        "Model Evaluation"
    ]
)

st.sidebar.markdown("---")

st.sidebar.subheader("Project Information")

st.sidebar.write("**Dataset:** FIFA 20")
st.sidebar.write("**Classification:** NB, LDA, QDA")
st.sidebar.write("**Best Model:** QDA")
st.sidebar.write("**Regression:** Simple Linear Regression")
st.sidebar.write("**Course:** Fundamentals of Data Science")

st.sidebar.markdown("---")

st.sidebar.caption("M.Tech Data Science Mini Project")

# ==========================================
# MODULE 1: OVERVIEW
# ==========================================


# SHARED REPLACEMENT RECOMMENDATION

def show_player_replacements(player, prefix):

    st.markdown("---")
    st.subheader("Replacement Requirements")

    c1, c2, c3 = st.columns(3)

    with c1:
        budget = st.slider(
            "Maximum Budget (€M)",
            1, 200, 50,
            key=f"{prefix}_budget"
        )

        max_age = st.slider(
            "Maximum Age",
            16, 45, 35,
            key=f"{prefix}_age"
        )

    with c2:
        min_overall = st.slider(
            "Minimum Overall Rating",
            40, 94, int(player["overall"]),
            key=f"{prefix}_overall"
        )

        required_skill = st.selectbox(
            "Required Skill",
            features,
            format_func=lambda x: x.title(),
            key=f"{prefix}_skill"
        )

    with c3:
        min_skill = st.slider(
            "Minimum Skill Rating",
            0, 100, 60,
            key=f"{prefix}_min_skill"
        )

        st.write(
            f"**Required Position:** "
            f"{player['position_category']}"
        )

    position = player["position_category"]

    candidates = df[
        (df["sofifa_id"] != player["sofifa_id"]) &
        (df["club"] != player["club"]) &
        (df["position_category"] == position) &
        (df["value_eur"] > 0) &
        (df["value_eur"] <= budget * 1e6) &
        (df["age"] <= max_age) &
        (df["overall"] >= min_overall) &
        (df[required_skill] >= min_skill)
    ].copy()

    candidates["Position Fit (%)"] = (
        candidates[f"{position}_probability"]
    )

    candidates["Market Value (€M)"] = (
        candidates["value_eur"] / 1e6
    )

    recommendations = candidates.sort_values(
        ["Position Fit (%)", "overall", required_skill],
        ascending=False
    ).head(5)

    st.markdown("---")
    st.subheader("🏆 Top 5 Replacement Recommendations")

    if recommendations.empty:
        st.warning(
            "No suitable players found. "
            "Increase the budget or relax the requirements."
        )
        return

    best = recommendations.iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric("Eligible Players", len(candidates))
    c2.metric("Best Replacement", best["short_name"])
    c3.metric(
        "Position Fit",
        f"{best['Position Fit (%)']:.2f}%"
    )

    result = recommendations[[
        "short_name",
        "club",
        "age",
        "player_positions",
        "overall",
        "potential",
        *features,
        "Market Value (€M)",
        "Position Fit (%)"
    ]].copy()

    result.columns = [
        "Player", "Club", "Age", "Position",
        "Overall", "Potential",
        "Pace", "Shooting", "Passing",
        "Dribbling", "Defending", "Physical",
        "Market Value (€M)", "Position Fit (%)"
    ]

    result.insert(0, "Rank", range(1, len(result) + 1))

    st.dataframe(
        result.round(2),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Position Fit (%)":
                st.column_config.ProgressColumn(
                    "Position Fit (%)",
                    min_value=0,
                    max_value=100,
                    format="%.2f%%"
                )
        }
    )

    st.markdown("---")
    st.subheader("Selected Player vs Best Replacement")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"### {player['short_name']}")
        st.write(f"**Club:** {player['club']}")
        st.write(f"**Position:** {player['player_positions']}")
        st.metric("Overall Rating", int(player["overall"]))
        st.metric("Potential", int(player["potential"]))
        st.metric("Age", int(player["age"]))
        st.metric(
            "Market Value",
            f"€{player['value_eur']/1e6:.2f}M"
        )

    with col2:
        st.markdown(f"### {best['short_name']}")
        st.write(f"**Club:** {best['club']}")
        st.write(f"**Position:** {best['player_positions']}")
        st.metric("Overall Rating", int(best["overall"]))
        st.metric("Potential", int(best["potential"]))
        st.metric("Age", int(best["age"]))
        st.metric(
            "Market Value",
            f"€{best['value_eur']/1e6:.2f}M"
        )

    labels = [
        "Pace", "Shooting", "Passing",
        "Dribbling", "Defending", "Physical"
    ]

    original = player[features].astype(float).tolist()
    replacement = best[features].astype(float).tolist()

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=original + [original[0]],
        theta=labels + [labels[0]],
        fill="toself",
        name=player["short_name"],
        line=dict(color="#3B82F6"),
        fillcolor="rgba(59,130,246,0.20)"
    ))

    fig.add_trace(go.Scatterpolar(
        r=replacement + [replacement[0]],
        theta=labels + [labels[0]],
        fill="toself",
        name=best["short_name"],
        line=dict(color="#2DD4BF"),
        fillcolor="rgba(45,212,191,0.20)"
    ))

    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(
                visible=True,
                range=[0, 100]
            )
        ),
        height=450
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    st.subheader("Detailed Replacement Comparison")

    attributes = ["overall", "potential"] + features

    original_values = player[attributes].astype(float).values
    replacement_values = best[attributes].astype(float).values

    comparison = pd.DataFrame({
        "Attribute": [a.title() for a in attributes],
        "Existing Player": original_values,
        "Replacement Player": replacement_values,
        "Difference": replacement_values - original_values
    })

    st.dataframe(
        comparison.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Recommendations use constraint-based filtering "
        "and QDA position probabilities. Position fit "
        "does not guarantee replacement success."
    )


if page == "Club Analysis":

    st.header("Club Analysis")

    st.caption(
        "Analyze football squads, positional strengths "
        "and potential areas for improvement."
    )

    clubs = sorted(df["club"].dropna().unique())

    selected_club = st.selectbox(
        "Select Football Club",
        clubs
    )

    club_data = df[
        df["club"] == selected_club
    ].copy()

    st.subheader(f"⚽ {selected_club}")

    # CLUB SUMMARY

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Squad Size",
        len(club_data)
    )

    c2.metric(
        "Average Rating",
        f"{club_data['overall'].mean():.2f}"
    )

    c3.metric(
        "Average Age",
        f"{club_data['age'].mean():.1f}"
    )

    c4.metric(
        "Total Squad Value",
        f"€{club_data['value_eur'].sum()/1e6:.2f}M"
    )

    st.markdown("---")

    # POSITION ANALYSIS

    position_analysis = club_data.groupby(
        "position_category"
    ).agg(
        Players=("overall", "count"),
        Average_Rating=("overall", "mean"),
        Average_Potential=("potential", "mean")
    ).reset_index()

    strongest = position_analysis.loc[
        position_analysis["Average_Rating"].idxmax()
    ]

    weakest = position_analysis.loc[
        position_analysis["Average_Rating"].idxmin()
    ]

    col1, col2 = st.columns(2)

    with col1:

        st.success(
            f"Strongest Position: "
            f"{strongest['position_category']} | "
            f"Rating: {strongest['Average_Rating']:.2f}"
        )

    with col2:

        st.warning(
            f"Weakest Position: "
            f"{weakest['position_category']} | "
            f"Rating: {weakest['Average_Rating']:.2f}"
        )

    # POSITION CHARTS

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Position-wise Squad Strength")

        fig = px.bar(
            position_analysis,
            x="position_category",
            y="Average_Rating",
            color="position_category",
            text_auto=".2f",
            color_discrete_sequence=[
                "#2DD4BF",
                "#3B82F6",
                "#F59E0B",
                "#A78BFA"
            ]
        )

        fig.update_layout(
            xaxis_title="Position",
            yaxis_title="Average Rating",
            showlegend=False,
            yaxis_range=[0, 100]
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    with col2:

        st.subheader("Squad Position Distribution")

        fig = px.pie(
            position_analysis,
            names="position_category",
            values="Players",
            hole=0.55,
            color_discrete_sequence=[
                "#2DD4BF",
                "#3B82F6",
                "#F59E0B",
                "#A78BFA"
            ]
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    st.markdown("---")

    # CLUB ATTRIBUTE PROFILE

    st.subheader("Squad Attribute Profile")

    club_attributes = club_data[features].mean()

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=club_attributes.tolist() +
          [club_attributes.iloc[0]],

        theta=[f.title() for f in features] +
              [features[0].title()],

        fill="toself",
        name=selected_club,
        line=dict(color="#2DD4BF"),
        fillcolor="rgba(45,212,191,0.25)"
    ))

    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(
                visible=True,
                range=[0, 100]
            )
        ),
        height=400
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    st.markdown("---")

    # PLAYERS REQUIRING REVIEW

    st.subheader("Players to Review for Replacement")

    st.caption(
        "Players with the lowest overall ratings "
        "in the weakest position category."
    )

    weak_players = club_data[
        club_data["position_category"] ==
        weakest["position_category"]
    ].nsmallest(5, "overall")

    st.dataframe(
        weak_players[[
            "short_name",
            "age",
            "player_positions",
            "overall",
            "potential"
        ]].rename(columns={
            "short_name": "Player",
            "age": "Age",
            "player_positions": "Position",
            "overall": "Overall",
            "potential": "Potential"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")


    st.markdown("---")
    st.subheader("Select Weak Player for Replacement")

    weak_labels = {
        row["sofifa_id"]:
            f"{row['short_name']} | "
            f"{row['player_positions']} | "
            f"Overall: {row['overall']}"
        for _, row in weak_players.iterrows()
    }

    selected_weak_id = st.selectbox(
        "Select Weak Player",
        list(weak_labels.keys()),
        format_func=lambda x: weak_labels[x],
        key="club_weak_player"
    )

    selected_weak_player = weak_players[
        weak_players["sofifa_id"] == selected_weak_id
    ].iloc[0]

    show_player_replacements(
        selected_weak_player,
        "club"
    )


    # COMPLETE SQUAD

    st.subheader("Complete Squad")

    position_filter = st.selectbox(
        "Filter Squad by Position",
        ["All Positions"] +
        sorted(
            club_data["position_category"]
            .unique().tolist()
        )
    )

    if position_filter == "All Positions":

        squad = club_data.copy()

    else:

        squad = club_data[
            club_data["position_category"] ==
            position_filter
        ].copy()

    squad = squad.sort_values(
        "overall",
        ascending=False
    )

    squad["value_eur"] = (
        squad["value_eur"] / 1000000
    ).round(2)

    st.dataframe(
        squad[[
            "short_name",
            "nationality",
            "age",
            "player_positions",
            "overall",
            "potential",
            "value_eur"
        ]].rename(columns={
            "short_name": "Player",
            "nationality": "Nationality",
            "age": "Age",
            "player_positions": "Position",
            "overall": "Overall",
            "potential": "Potential",
            "value_eur": "Market Value (€M)"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Analysis is based on FIFA 20 outfield players. "
        "Goalkeepers are excluded."
    )
# ==========================================
# MODULE 4: PLAYER ANALYSIS
# ==========================================

elif page == "Player Analysis":

    st.header("Player Analysis")

    st.caption(
        "Explore individual football player attributes "
        "and position-wise performance."
    )

    # PLAYER SELECTION

    player_id = st.selectbox(
        "Select Football Player",
        df.sort_values("short_name")["sofifa_id"].tolist(),
        format_func=lambda x: (
            df.loc[df["sofifa_id"] == x, "short_name"].iloc[0]
            + " | " +
            df.loc[df["sofifa_id"] == x, "club"].iloc[0]
        )
    )

    player = df[
        df["sofifa_id"] == player_id
    ].iloc[0]

    # PLAYER PROFILE

    st.subheader(f"⚽ {player['short_name']}")

    c1, c2, c3, c4 = st.columns(4)

    c1.write(f"**Club:** {player['club']}")

    c2.write(f"**Nationality:** {player['nationality']}")

    c3.write(f"**Age:** {player['age']}")

    c4.write(f"**Position:** {player['player_positions']}")

    # PLAYER SUMMARY

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Overall Rating",
        int(player["overall"])
    )

    c2.metric(
        "Potential",
        int(player["potential"])
    )

    c3.metric(
        "Market Value",
        f"€{player['value_eur']/1e6:.2f}M"
    )

    c4.metric(
        "Weekly Wage",
        f"€{player['wage_eur']:,.0f}"
    )

    st.markdown("---")

    # POSITION AVERAGE

    position = player["position_category"]

    position_data = df[
        df["position_category"] == position
    ]

    position_average = position_data[features].mean()

    player_attributes = player[features].astype(float)

    col1, col2 = st.columns(2)

    # PLAYER ATTRIBUTE CHART

    with col1:

        st.subheader("Player Skill Ratings")

        skill_data = pd.DataFrame({
            "Attribute": [
                f.title() for f in features
            ],
            "Rating": player_attributes.values
        })

        fig = px.bar(
            skill_data,
            x="Rating",
            y="Attribute",
            orientation="h",
            text="Rating",
            color="Rating",
            color_continuous_scale=[
                "#F59E0B",
                "#3B82F6",
                "#2DD4BF"
            ],
            range_color=[0, 100]
        )

        fig.update_layout(
            xaxis_range=[0, 100],
            coloraxis_showscale=False,
            height=420
        )

        fig.update_yaxes(autorange="reversed")

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    # RADAR COMPARISON

    with col2:

        st.subheader("Player vs Position Average")

        labels = [f.title() for f in features]

        fig = go.Figure()

        fig.add_trace(go.Scatterpolar(
            r=player_attributes.tolist() +
              [player_attributes.iloc[0]],

            theta=labels + [labels[0]],

            fill="toself",
            name=player["short_name"],
            line=dict(color="#2DD4BF"),
            fillcolor="rgba(45,212,191,0.20)"
        ))

        fig.add_trace(go.Scatterpolar(
            r=position_average.tolist() +
              [position_average.iloc[0]],

            theta=labels + [labels[0]],

            fill="toself",
            name=f"{position} Average",
            line=dict(color="#F59E0B"),
            fillcolor="rgba(245,158,11,0.15)"
        ))

        fig.update_layout(
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(
                    visible=True,
                    range=[0, 100]
                )
            ),
            height=420
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    st.markdown("---")

    # STRENGTH AND WEAKNESS ANALYSIS

    st.subheader("Player Strengths and Weaknesses")

    difference = (
        player_attributes - position_average
    )

    strongest_skill = difference.idxmax()

    weakest_skill = difference.idxmin()

    c1, c2 = st.columns(2)

    with c1:

        st.success(
            f"Highest Relative Attribute: "
            f"{strongest_skill.title()} | "
            f"Difference: "
            f"{difference[strongest_skill]:+.2f}"
        )

    with c2:

        st.warning(
            f"Lowest Relative Attribute: "
            f"{weakest_skill.title()} | "
            f"Difference: "
            f"{difference[weakest_skill]:+.2f}"
        )

    # DETAILED COMPARISON TABLE

    st.subheader("Detailed Attribute Analysis")

    comparison = pd.DataFrame({
        "Attribute": [
            f.title() for f in features
        ],
        "Player Rating": player_attributes.values,
        "Position Average": position_average.values,
        "Difference": difference.values
    })

    st.dataframe(
        comparison.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Positive differences indicate above-average "
        "attributes for the player's position. "
        "Negative differences indicate below-average "
        "attributes."
    )
# ==========================================
# MODULE 5: POSITION PREDICTION
# ==========================================


    show_player_replacements(player, "individual")

elif page == "Position Prediction":

    st.header("Football Player Position Prediction")

    st.caption(
        "Predict a player's position category using "
        "Quadratic Discriminant Analysis (QDA)."
    )

    st.subheader("Enter Player Attributes")

    col1, col2, col3 = st.columns(3)

    with col1:

        pace = st.slider(
            "Pace", 0, 100, 85
        )

        shooting = st.slider(
            "Shooting", 0, 100, 88
        )

    with col2:

        passing = st.slider(
            "Passing", 0, 100, 75
        )

        dribbling = st.slider(
            "Dribbling", 0, 100, 86
        )

    with col3:

        defending = st.slider(
            "Defending", 0, 100, 32
        )

        physic = st.slider(
            "Physical", 0, 100, 74
        )

    # PREPARE INPUT

    input_data = pd.DataFrame({
        "pace": [pace],
        "shooting": [shooting],
        "passing": [passing],
        "dribbling": [dribbling],
        "defending": [defending],
        "physic": [physic]
    })

    # QDA PREDICTION

    predicted_position = best_model.predict(
        input_data
    )[0]

    probabilities = best_model.predict_proba(
        input_data
    )[0] * 100

    confidence = probabilities.max()

    st.markdown("---")

    # PREDICTION RESULTS

    st.subheader("Position Prediction Result")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Predicted Position",
        predicted_position
    )

    c2.metric(
        "Model Confidence",
        f"{confidence:.2f}%"
    )

    c3.metric(
        "Classification Model",
        "QDA"
    )

    st.markdown("---")

    col1, col2 = st.columns(2)

    # POSITION PROBABILITY CHART

    with col1:

        st.subheader("Position Probabilities")

        probability_data = pd.DataFrame({
            "Position": best_model.classes_,
            "Probability": probabilities
        })

        probability_data = probability_data.sort_values(
            "Probability",
            ascending=False
        )

        fig = px.bar(
            probability_data,
            x="Probability",
            y="Position",
            orientation="h",
            text_auto=".2f",
            color="Position",
            color_discrete_map={
                "Defender": "#2DD4BF",
                "Midfielder": "#3B82F6",
                "Winger": "#F59E0B",
                "Forward": "#A78BFA"
            }
        )

        fig.update_layout(
            xaxis_title="Probability (%)",
            yaxis_title="Position",
            xaxis_range=[0, 110],
            showlegend=False,
            height=400
        )

        fig.update_yaxes(
            autorange="reversed"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    # PLAYER ATTRIBUTE RADAR

    with col2:

        st.subheader("Input Player Attribute Profile")

        labels = [
            "Pace", "Shooting", "Passing",
            "Dribbling", "Defending", "Physical"
        ]

        ratings = [
            pace, shooting, passing,
            dribbling, defending, physic
        ]

        fig = go.Figure()

        fig.add_trace(go.Scatterpolar(
            r=ratings + [ratings[0]],
            theta=labels + [labels[0]],
            fill="toself",
            name="Player Attributes",
            line=dict(color="#2DD4BF"),
            fillcolor="rgba(45,212,191,0.25)"
        ))

        fig.update_layout(
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(
                    visible=True,
                    range=[0, 100]
                )
            ),
            height=400
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    st.markdown("---")

    st.subheader("Detailed Prediction Results")
    position_mapping = {
    "Forward": "ST, CF",
    "Winger": "LW, RW, LM, RM",
    "Midfielder": "CM, CAM, CDM",
    "Defender": "CB, LB, RB, LWB, RWB"
    }


    st.dataframe(
        probability_data.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "The prediction is based on FIFA 20 player "
        "attributes. Model confidence represents "
        "the estimated classification probability, "
        "not guaranteed positional suitability."
    )
# ==========================================
# MODULE 6: MARKET VALUE PREDICTION
# ==========================================

elif page == "Market Value Prediction":

    st.header("Football Player Market Value Prediction")

    st.caption(
        "Estimate player market value using "
        "Simple Linear Regression."
    )

    prediction_mode = st.radio(
        "Select Prediction Mode",
        ["Existing Player", "Manual Input"],
        horizontal=True
    )

    actual_value = None

    # EXISTING PLAYER MODE

    if prediction_mode == "Existing Player":

        player_labels = df.set_index("sofifa_id").apply(
            lambda row: (
                row["short_name"] + " | " + row["club"]
            ),
            axis=1
        ).to_dict()

        player_id = st.selectbox(
            "Select Football Player",
            df.sort_values("short_name")["sofifa_id"].tolist(),
            format_func=lambda x: player_labels[x]
        )

        player = df[
            df["sofifa_id"] == player_id
        ].iloc[0]

        overall = int(player["overall"])

        actual_value = player["value_eur"] / 1e6

        st.subheader(f"⚽ {player['short_name']}")

        st.write(
            f"**Club:** {player['club']} | "
            f"**Age:** {player['age']} | "
            f"**Position:** {player['player_positions']}"
        )

    # MANUAL INPUT MODE

    else:

        overall = st.slider(
            "Select Overall Rating",
            int(df["overall"].min()),
            int(df["overall"].max()),
            85
        )

    # MARKET VALUE PREDICTION

    input_data = pd.DataFrame({
        "overall": [overall]
    })

    predicted_value = reg_model.predict(
        input_data
    )[0]

    st.markdown("---")

    st.subheader("Market Value Estimation")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Overall Rating",
        overall
    )

    c2.metric(
        "Predicted Market Value",
        f"€{predicted_value:.2f}M"
        if predicted_value >= 0
        else "Not Reliable"
    )

    if actual_value is not None:

        c3.metric(
            "Actual Market Value",
            f"€{actual_value:.2f}M"
            if actual_value > 0
            else "Not Available"
        )

    else:

        c3.metric(
            "Regression Model",
            "Linear"
        )

    if predicted_value < 0:

        st.warning(
            f"The raw model prediction is "
            f"€{predicted_value:.2f}M. "
            "Negative market values are not realistic. "
            "The model is unreliable for this rating."
        )

    elif actual_value is not None and actual_value > 0:

        difference = actual_value - predicted_value

        st.metric(
            "Absolute Prediction Error",
            f"€{abs(difference):.2f}M"
        )

    st.markdown("---")

    # REGRESSION GRAPH

    st.subheader("Overall Rating vs Market Value")

    regression_data = df[
        df["value_eur"] > 0
    ].copy()

    regression_data["value_million"] = (
        regression_data["value_eur"] / 1e6
    )

    rating_range = pd.DataFrame({
        "overall": np.arange(
            regression_data["overall"].min(),
            regression_data["overall"].max() + 1
        )
    })

    regression_line = reg_model.predict(
        rating_range
    )

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=regression_data["overall"],
        y=regression_data["value_million"],
        mode="markers",
        name="Actual Player Values",
        marker=dict(
            color="#3B82F6",
            size=5,
            opacity=0.35
        ),
        text=regression_data["short_name"]
    ))

    fig.add_trace(go.Scatter(
        x=rating_range["overall"],
        y=regression_line,
        mode="lines",
        name="Regression Line",
        line=dict(
            color="#2DD4BF",
            width=3
        )
    ))

    fig.add_trace(go.Scatter(
        x=[overall],
        y=[predicted_value],
        mode="markers",
        name="Selected Prediction",
        marker=dict(
            color="#F59E0B",
            size=16,
            symbol="diamond"
        )
    ))

    if actual_value is not None and actual_value > 0:

        fig.add_trace(go.Scatter(
            x=[overall],
            y=[actual_value],
            mode="markers",
            name="Selected Player Actual Value",
            marker=dict(
                color="#A78BFA",
                size=14
            )
        ))

    fig.update_layout(
        xaxis_title="Overall Rating",
        yaxis_title="Market Value (€ Million)",
        height=500
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    st.markdown("---")

    # REGRESSION MODEL PERFORMANCE

    st.subheader("Regression Model Performance")

    metrics = pd.read_csv(
        "regression_evaluation.csv"
    ).set_index("Metric")["Value"]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "MAE",
        f"€{metrics['MAE']:.2f}M"
    )

    c2.metric(
        "MSE (€M²)",
        f"{metrics['MSE']:.2f}"
    )

    c3.metric(
        "RMSE",
        f"€{metrics['RMSE']:.2f}M"
    )

    c4.metric(
        "R² Score",
        f"{metrics['R2 Score']:.4f}"
    )

    st.info(
        "This model estimates historical FIFA 20 "
        "market values using overall rating alone. "
        "Actual market values also depend on age, "
        "potential, contracts and market demand."
    )
# ==========================================
# MODULE 7: REPLACEMENT RECOMMENDATION
# ==========================================

elif page == "Player Comparison":

    st.header("Football Player Comparison")

    st.caption(
        "Compare two football players based on "
        "their attributes and performance ratings."
    )

    # PLAYER SELECTION

    player_labels = (
        df.set_index("sofifa_id")["short_name"] +
        " | " +
        df.set_index("sofifa_id")["club"]
    ).to_dict()

    player_ids = df.sort_values(
        "short_name"
    )["sofifa_id"].tolist()

    col1, col2 = st.columns(2)

    with col1:

        player1_id = st.selectbox(
            "Select First Player",
            player_ids,
            format_func=lambda x: player_labels[x],
            key="compare_player1"
        )

    with col2:

        player2_id = st.selectbox(
            "Select Second Player",
            player_ids,
            index=1,
            format_func=lambda x: player_labels[x],
            key="compare_player2"
        )

    player1 = df[
        df["sofifa_id"] == player1_id
    ].iloc[0]

    player2 = df[
        df["sofifa_id"] == player2_id
    ].iloc[0]

    if player1_id == player2_id:

        st.warning(
            "Select two different players for comparison."
        )

    else:

        st.markdown("---")

        # PLAYER PROFILES

        col1, col2 = st.columns(2)

        with col1:

            st.subheader(f"🔵 {player1['short_name']}")

            st.write(f"**Club:** {player1['club']}")
            st.write(f"**Nationality:** {player1['nationality']}")
            st.write(f"**Age:** {player1['age']}")
            st.write(f"**Position:** {player1['player_positions']}")

            c1, c2 = st.columns(2)

            c1.metric(
                "Overall Rating",
                int(player1["overall"])
            )

            c2.metric(
                "Potential",
                int(player1["potential"])
            )

            c1.metric(
                "Market Value",
                f"€{player1['value_eur']/1e6:.2f}M"
            )

            c2.metric(
                "Weekly Wage",
                f"€{player1['wage_eur']:,.0f}"
            )

        with col2:

            st.subheader(f"🟢 {player2['short_name']}")

            st.write(f"**Club:** {player2['club']}")
            st.write(f"**Nationality:** {player2['nationality']}")
            st.write(f"**Age:** {player2['age']}")
            st.write(f"**Position:** {player2['player_positions']}")

            c1, c2 = st.columns(2)

            c1.metric(
                "Overall Rating",
                int(player2["overall"])
            )

            c2.metric(
                "Potential",
                int(player2["potential"])
            )

            c1.metric(
                "Market Value",
                f"€{player2['value_eur']/1e6:.2f}M"
            )

            c2.metric(
                "Weekly Wage",
                f"€{player2['wage_eur']:,.0f}"
            )

        st.markdown("---")

        # ATTRIBUTE PREPARATION

        labels = [f.title() for f in features]

        ratings1 = player1[features].astype(float).tolist()

        ratings2 = player2[features].astype(float).tolist()

        name1 = player1["short_name"]
        name2 = player2["short_name"]

        if name1 == name2:
            name1 += f" ({player1_id})"
            name2 += f" ({player2_id})"

        col1, col2 = st.columns(2)

        # RADAR CHART

        with col1:

            st.subheader("Player Attribute Radar")

            fig = go.Figure()

            fig.add_trace(go.Scatterpolar(
                r=ratings1 + [ratings1[0]],
                theta=labels + [labels[0]],
                fill="toself",
                name=name1,
                line=dict(
                    color="#3B82F6",
                    width=3
                ),
                fillcolor="rgba(59,130,246,0.20)"
            ))

            fig.add_trace(go.Scatterpolar(
                r=ratings2 + [ratings2[0]],
                theta=labels + [labels[0]],
                fill="toself",
                name=name2,
                line=dict(
                    color="#2DD4BF",
                    width=3
                ),
                fillcolor="rgba(45,212,191,0.20)"
            ))

            fig.update_layout(
                polar=dict(
                    bgcolor="rgba(0,0,0,0)",
                    radialaxis=dict(
                        visible=True,
                        range=[0, 100]
                    )
                ),
                height=450
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        # GROUPED BAR CHART

        with col2:

            st.subheader("Skill-wise Comparison")

            fig = go.Figure()

            fig.add_trace(go.Bar(
                x=labels,
                y=ratings1,
                name=name1,
                marker_color="#3B82F6",
                text=ratings1,
                textposition="auto"
            ))

            fig.add_trace(go.Bar(
                x=labels,
                y=ratings2,
                name=name2,
                marker_color="#2DD4BF",
                text=ratings2,
                textposition="auto"
            ))

            fig.update_layout(
                barmode="group",
                yaxis_title="Attribute Rating",
                yaxis_range=[0, 100],
                height=450
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        st.markdown("---")

        # DETAILED COMPARISON

        st.subheader("Detailed Player Comparison")

        comparison_features = [
            "overall",
            "potential"
        ] + features

        comparison = pd.DataFrame({
            "Attribute": [
                f.title() for f in comparison_features
            ],

            f"Player 1: {name1}":
                player1[comparison_features].astype(int).values,

            f"Player 2: {name2}":
                player2[comparison_features].astype(int).values
        })

        comparison["Difference (P1 - P2)"] = (
            player1[comparison_features].astype(int).values -
            player2[comparison_features].astype(int).values
        )

        comparison["Higher Rating"] = np.where(
            comparison["Difference (P1 - P2)"] > 0,
            name1,
            np.where(
                comparison["Difference (P1 - P2)"] < 0,
                name2,
                "Equal"
            )
        )

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

        st.markdown("---")

        # COMPARISON SUMMARY

        st.subheader("Comparison Summary")

        wins1 = sum(
            a > b for a, b in zip(ratings1, ratings2)
        )

        wins2 = sum(
            b > a for a, b in zip(ratings1, ratings2)
        )

        ties = len(features) - wins1 - wins2

        c1, c2, c3 = st.columns(3)

        c1.metric(
            f"{name1} - Higher Skills",
            f"{wins1}/6"
        )

        c2.metric(
            f"{name2} - Higher Skills",
            f"{wins2}/6"
        )

        c3.metric(
            "Equal Skill Ratings",
            ties
        )

        if player1["position_category"] != player2["position_category"]:

            st.info(
                "These players belong to different position "
                "categories. Their attributes should be "
                "interpreted according to their playing roles."
            )

        st.caption(
            "Comparison is based on historical FIFA 20 "
            "attributes. Higher ratings in more skills "
            "do not necessarily indicate a better player."
        )
# ==========================================
# MODULE 9: MODEL EVALUATION
# ==========================================

elif page == "Model Evaluation":

    from sklearn.metrics import (
        confusion_matrix,
        roc_curve,
        auc,
        precision_recall_curve,
        average_precision_score
    )

    from sklearn.preprocessing import label_binarize

    st.header("Model Performance Evaluation")

    st.caption(
        "Evaluate classification and regression "
        "models using statistical performance metrics."
    )

    classification_results = pd.read_csv(
        "classification_evaluation.csv"
    )

    cv_results = pd.read_csv(
        "cross_validation_results.csv"
    )

    regression_results = pd.read_csv(
        "regression_evaluation.csv"
    )

    evaluation_data = joblib.load(
        "evaluation_data.pkl"
    )

    X_test = evaluation_data["X_test"]
    y_test = evaluation_data["y_test"]

    y_test_reg = evaluation_data["y_test_reg"]
    y_pred_reg = evaluation_data["y_pred_reg"]

    tab1, tab2, tab3 = st.tabs([
        "Classification Evaluation",
        "Cross-Validation",
        "Regression Evaluation"
    ])

    # ======================================
    # CLASSIFICATION EVALUATION
    # ======================================

    with tab1:

        st.subheader("Classification Model Performance")

        c1, c2, c3 = st.columns(3)

        for col, (_, row) in zip(
            [c1, c2, c3],
            classification_results.iterrows()
        ):

            col.metric(
                row["Model"],
                f"{row['Accuracy (%)']:.2f}%"
            )

        st.dataframe(
            classification_results.round(2),
            use_container_width=True,
            hide_index=True
        )

        # MODEL COMPARISON CHART

        st.subheader("Classification Model Comparison")

        fig = px.bar(
            classification_results,
            x="Model",
            y=[
                "Accuracy (%)",
                "Precision (%)",
                "Recall (%)",
                "F1 Score (%)"
            ],
            barmode="group",
            color_discrete_sequence=[
                "#2DD4BF",
                "#3B82F6",
                "#F59E0B",
                "#A78BFA"
            ]
        )

        fig.update_layout(
            yaxis_title="Performance (%)",
            yaxis_range=[0, 100],
            legend_title="Evaluation Metric",
            height=450
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

        st.success(
            "QDA achieved the highest mean "
            "cross-validation accuracy and was "
            "selected for the recommendation system."
        )

        st.markdown("---")

        # CONFUSION MATRIX

        st.subheader("Confusion Matrix")

        selected_model = st.selectbox(
            "Select Classification Model",
            ["Naive Bayes", "LDA", "QDA"],
            index=2
        )

        model = models[selected_model]

        y_pred = model.predict(X_test)

        classes = model.classes_

        cm = confusion_matrix(
            y_test,
            y_pred,
            labels=classes
        )

        fig = px.imshow(
            cm,
            x=classes,
            y=classes,
            text_auto=True,
            color_continuous_scale="Teal"
        )

        fig.update_layout(
            xaxis_title="Predicted Position",
            yaxis_title="Actual Position",
            height=450
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

        st.caption(
            "Diagonal values represent correctly "
            "classified players. Other values "
            "represent classification errors."
        )

        st.markdown("---")

        # ROC AND PRECISION-RECALL CURVES

        y_binary = label_binarize(
            y_test,
            classes=classes
        )

        y_probability = model.predict_proba(
            X_test
        )

        col1, col2 = st.columns(2)

        colors = [
            "#2DD4BF",
            "#3B82F6",
            "#F59E0B",
            "#A78BFA"
        ]

        # ROC CURVE

        with col1:

            st.subheader("ROC Curve")

            fig = go.Figure()

            for i, position in enumerate(classes):

                fpr, tpr, _ = roc_curve(
                    y_binary[:, i],
                    y_probability[:, i]
                )

                roc_auc = auc(fpr, tpr)

                fig.add_trace(go.Scatter(
                    x=fpr,
                    y=tpr,
                    mode="lines",
                    name=f"{position} ({roc_auc:.2f})",
                    line=dict(
                        color=colors[i],
                        width=2
                    )
                ))

            fig.add_trace(go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Baseline",
                line=dict(
                    color="gray",
                    dash="dash"
                )
            ))

            fig.update_layout(
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                height=450
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        # PRECISION-RECALL CURVE

        with col2:

            st.subheader("Precision-Recall Curve")

            fig = go.Figure()

            for i, position in enumerate(classes):

                precision, recall, _ = (
                    precision_recall_curve(
                        y_binary[:, i],
                        y_probability[:, i]
                    )
                )

                ap = average_precision_score(
                    y_binary[:, i],
                    y_probability[:, i]
                )

                fig.add_trace(go.Scatter(
                    x=recall,
                    y=precision,
                    mode="lines",
                    name=f"{position} ({ap:.2f})",
                    line=dict(
                        color=colors[i],
                        width=2
                    )
                ))

            fig.update_layout(
                xaxis_title="Recall",
                yaxis_title="Precision",
                height=450
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        st.caption(
            "ROC and precision-recall curves use "
            "the One-vs-Rest approach for multiclass "
            "position classification."
        )

    # ======================================
    # CROSS-VALIDATION
    # ======================================

    with tab2:

        st.subheader("Five-Fold Cross-Validation")

        st.write(
            "Stratified five-fold cross-validation "
            "was performed on the training dataset "
            "to compare model performance."
        )

        st.dataframe(
            cv_results.round(2),
            use_container_width=True,
            hide_index=True
        )

        fig = px.bar(
            cv_results,
            x="Model",
            y="Mean CV Accuracy (%)",
            error_y="Standard Deviation (%)",
            text_auto=".2f",
            color="Model",
            color_discrete_sequence=[
                "#3B82F6",
                "#F59E0B",
                "#2DD4BF"
            ]
        )

        fig.update_layout(
            yaxis_range=[0, 100],
            yaxis_title="Mean CV Accuracy (%)",
            showlegend=False,
            height=450
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

        best_cv = cv_results.loc[
            cv_results["Mean CV Accuracy (%)"].idxmax()
        ]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Best Model",
            best_cv["Model"]
        )

        c2.metric(
            "Mean CV Accuracy",
            f"{best_cv['Mean CV Accuracy (%)']:.2f}%"
        )

        c3.metric(
            "Standard Deviation",
            f"{best_cv['Standard Deviation (%)']:.2f}%"
        )

        st.caption(
            "Error bars represent one standard "
            "deviation across the five folds."
        )

    # ======================================
    # REGRESSION EVALUATION
    # ======================================

    with tab3:

        st.subheader("Simple Linear Regression Evaluation")

        metrics = regression_results.set_index(
            "Metric"
        )["Value"]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "MAE",
            f"€{metrics['MAE']:.2f}M"
        )

        c2.metric(
            "MSE (€M²)",
            f"{metrics['MSE']:.2f}"
        )

        c3.metric(
            "RMSE",
            f"€{metrics['RMSE']:.2f}M"
        )

        c4.metric(
            "R² Score",
            f"{metrics['R2 Score']:.4f}"
        )

        actual = np.asarray(y_test_reg).ravel()

        predicted = np.asarray(y_pred_reg).ravel()

        residuals = actual - predicted

        col1, col2 = st.columns(2)

        # ACTUAL VS PREDICTED

        with col1:

            st.subheader("Actual vs Predicted Values")

            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=actual,
                y=predicted,
                mode="markers",
                name="Predictions",
                marker=dict(
                    color="#2DD4BF",
                    size=6,
                    opacity=0.5
                )
            ))

            lower = min(
                actual.min(),
                predicted.min()
            )

            upper = max(
                actual.max(),
                predicted.max()
            )

            fig.add_trace(go.Scatter(
                x=[lower, upper],
                y=[lower, upper],
                mode="lines",
                name="Perfect Prediction",
                line=dict(
                    color="#F59E0B",
                    dash="dash"
                )
            ))

            fig.update_layout(
                xaxis_title="Actual Value (€M)",
                yaxis_title="Predicted Value (€M)",
                height=450
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        # RESIDUAL ANALYSIS

        with col2:

            st.subheader("Residual Analysis")

            fig = go.Figure()

            fig.add_trace(go.Scatter(
                x=predicted,
                y=residuals,
                mode="markers",
                marker=dict(
                    color="#3B82F6",
                    size=6,
                    opacity=0.5
                )
            ))

            fig.add_hline(
                y=0,
                line_dash="dash",
                line_color="#F59E0B"
            )

            fig.update_layout(
                xaxis_title="Predicted Value (€M)",
                yaxis_title="Residual Error (€M)",
                height=450
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        st.markdown("---")

        st.subheader("Regression Model Interpretation")

        negative_count = int(
            np.sum(predicted < 0)
        )

        negative_percentage = (
            negative_count / len(predicted)
        ) * 100

        st.write(
            f"The regression model explains "
            f"approximately "
            f"{metrics['R2 Score'] * 100:.2f}% "
            "of the variation in player market values."
        )

        st.warning(
            f"{negative_count} test predictions "
            f"({negative_percentage:.2f}%) were negative. "
            "These unrealistic predictions demonstrate "
            "the limitations of Simple Linear Regression "
            "using overall rating alone."
        )

        st.caption(
            "Raw predictions are retained during "
            "evaluation to report actual model performance."
        )
else:

    st.header(page)

    st.info(
        "This module will be implemented "
        "in the next development step."
    )
