import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------
# 1. Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Kathmandu Valley Rotaract Analytics & Fairness Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("Kathmandu Valley Rotaract Projects: Analytics, ML & Fairness Dashboard")
st.markdown(
    "Decision-support platform analyzing **1,400 unique projects** across **54 Rotaract clubs** "
    "in **Kathmandu, Lalitpur, and Bhaktapur** using Machine Learning, Socioeconomic Fairness Benchmarking, and AI Gap Recommendations."
)

# ---------------------------------------------------------
# 2. Load Datasets & Trained Model Safely
# ---------------------------------------------------------
@st.cache_data
def load_data():
    # Support either filename from your Colab export
    proj_file = (
        "kathmandu_valley_rotaract_projects_analysis_ready.csv"
        if os.path.exists("kathmandu_valley_rotaract_projects_analysis_ready.csv")
        else "kathmandu_valley_rotaract_projects_clean.csv"
    )
    projects = pd.read_csv(proj_file)
    projects["Project Budget (NPR)"] = pd.to_numeric(projects["Project Budget (NPR)"], errors="coerce")

    clubs = pd.read_csv("club_ml_summary.csv")
    fairness = pd.read_csv("district_fairness_summary.csv")
    return projects, clubs, fairness

@st.cache_resource
def load_model():
    if os.path.exists("budget_model.pkl"):
        return joblib.load("budget_model.pkl")
    return None

try:
    df, club_df, district_fairness = load_data()
    model_bundle = load_model()
except Exception as e:
    st.error(f"Error loading dataset files. Please ensure all exported CSV/PKL files are in the same folder as dashboard.py.\n\nDetails: {e}")
    st.stop()

# ---------------------------------------------------------
# 3. Sidebar Filters
# ---------------------------------------------------------
st.sidebar.header("Filter Dashboard Data")
selected_districts = st.sidebar.multiselect(
    "Club District",
    options=sorted(df["District"].dropna().unique()),
    default=sorted(df["District"].dropna().unique())
)
selected_categories = st.sidebar.multiselect(
    "Project Category",
    options=sorted(df["Project Category"].dropna().unique()),
    default=sorted(df["Project Category"].dropna().unique())
)
selected_locations = st.sidebar.multiselect(
    "Location Type",
    options=sorted(df["Location Type"].dropna().unique()),
    default=sorted(df["Location Type"].dropna().unique())
)

filtered_df = df[
    df["District"].isin(selected_districts)
    & df["Project Category"].isin(selected_categories)
    & df["Location Type"].isin(selected_locations)
].copy()

filtered_clubs = club_df[club_df["District"].isin(selected_districts)].copy()

# ---------------------------------------------------------
# 4. Top KPI Metrics
# ---------------------------------------------------------
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Unique Projects", f"{len(filtered_df):,}")
k2.metric("Active Valley Clubs", filtered_df["Rotaract Club Name"].nunique())
k3.metric("Total Reported Spend", f"NPR {filtered_df['Project Budget (NPR)'].sum():,.0f}")
median_val = filtered_df["Project Budget (NPR)"].median()
k4.metric("Median Project Budget", f"NPR {median_val:,.0f}" if pd.notna(median_val) else "N/A")
outside_pct = (
    (filtered_df["Location Type"] == "Outside Kathmandu Valley").mean() * 100
    if len(filtered_df) > 0 else 0.0
)
k5.metric("Outside-Valley Share", f"{outside_pct:.1f}%")

st.divider()

# ---------------------------------------------------------
# 5. Main Navigation Tabs
# ---------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Exploratory Data Analysis",
    "2. Spatial Map & Anomalies",
    "3. Fairness & Inequality",
    "4. ML Clusters & Budget Predictor",
    "5. AI Recommendations Chatbot & Reports"
])

# =========================================================
# TAB 1: EXPLORATORY DATA ANALYSIS
# =========================================================
with tab1:
    st.subheader("Thematic, Spatial & Financial Overview")
    c1, c2 = st.columns(2)

    with c1:
        cat_counts = filtered_df["Project Category"].value_counts().reset_index()
        cat_counts.columns = ["Project Category", "Projects"]
        fig_cat = px.bar(
            cat_counts, x="Projects", y="Project Category", orientation="h",
            color="Project Category", text="Projects",
            title="Project Distribution by Category"
        )
        fig_cat.update_layout(showlegend=False, yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_cat, use_container_width=True)

    with c2:
        loc_counts = filtered_df["Location Type"].value_counts().reset_index()
        loc_counts.columns = ["Location Type", "Projects"]
        fig_loc = px.pie(
            loc_counts, names="Location Type", values="Projects", hole=0.45,
            title="Geographic Delivery Mode Share"
        )
        st.plotly_chart(fig_loc, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        spend_loc = filtered_df.groupby("Location Type", as_index=False).agg(
            Total_Spend_NPR=("Project Budget (NPR)", "sum"),
            Project_Count=("Project ID", "count")
        )
        fig_spend = px.bar(
            spend_loc, x="Location Type", y="Total_Spend_NPR", color="Location Type",
            text_auto=".2s", title="Total Reported Expenditure (NPR) by Location Type"
        )
        fig_spend.update_layout(showlegend=False)
        st.plotly_chart(fig_spend, use_container_width=True)

    with c4:
        top_clubs = (
            filtered_df.groupby(["District", "Rotaract Club Name"], as_index=False)
            .agg(Projects=("Project ID", "count"), Total_Spend=("Project Budget (NPR)", "sum"))
            .sort_values("Projects", ascending=False)
            .head(10)
        )
        fig_top = px.bar(
            top_clubs, x="Projects", y="Rotaract Club Name", color="District",
            orientation="h", text="Projects", title="Top 10 Most Active Rotaract Clubs"
        )
        fig_top.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_top, use_container_width=True)

# =========================================================
# TAB 2: SPATIAL MAP & GEOGRAPHIC ANOMALIES
# =========================================================
with tab2:
    st.subheader("Kathmandu Valley Spatial Distribution & Isolation Forest Anomalies")
    map_col, anom_col = st.columns([1.05, 1.15])

    with map_col:
        district_coords = pd.DataFrame({
            "District": ["Kathmandu", "Lalitpur", "Bhaktapur"],
            "lat": [27.7172, 27.6588, 27.6710],
            "lon": [85.3240, 85.3247, 85.4298]
        })
        map_df = (
            filtered_df.groupby("District", as_index=False)
            .agg(
                Projects=("Project ID", "count"),
                Outside_Valley=("Location Type", lambda x: (x == "Outside Kathmandu Valley").sum()),
                Total_Budget_NPR=("Project Budget (NPR)", "sum")
            )
            .merge(district_coords, on="District")
        )
        fig_map = px.scatter_map(
            map_df, lat="lat", lon="lon", size="Projects", color="Total_Budget_NPR",
            hover_name="District",
            hover_data={"Projects": True, "Outside_Valley": True, "Total_Budget_NPR": ":,.0f", "lat": False, "lon": False},
            size_max=45, zoom=10.2, map_style="open-street-map",
            title="District-Level Project Volume & Expenditure Map"
        )
        st.plotly_chart(fig_map, use_container_width=True)

    with anom_col:
        if "Geo_Pattern_Status" in filtered_clubs.columns:
            fig_anom = px.scatter(
                filtered_clubs,
                x="pct_inside_valley",
                y="pct_outside_valley",
                color="Geo_Pattern_Status",
                size="total_projects",
                hover_name="Rotaract Club Name",
                hover_data=["District", "pct_online", "Geo_Anomaly_Score"],
                color_discrete_map={"Normal": "#457b9d", "Unusual Geographic Pattern": "#e63946"},
                labels={
                    "pct_inside_valley": "Inside Valley Projects (%)",
                    "pct_outside_valley": "Outside Valley Projects (%)"
                },
                title="Isolation Forest: Unusual Geographic Distribution Detection"
            )
            st.plotly_chart(fig_anom, use_container_width=True)

            st.markdown("**Flagged Clubs with Unusual Geographic Patterns:**")
            flagged = filtered_clubs[filtered_clubs["Geo_Pattern_Status"] == "Unusual Geographic Pattern"][
                ["District", "Rotaract Club Name", "total_projects", "pct_inside_valley", "pct_outside_valley", "pct_online", "Geo_Anomaly_Score"]
            ].sort_values("Geo_Anomaly_Score")
            st.dataframe(flagged, use_container_width=True, hide_index=True)

# =========================================================
# TAB 3: FAIRNESS & INEQUALITY ANALYSIS
# =========================================================
with tab3:
    st.subheader("Resource Concentration & Socioeconomic Fairness Parity")

    def gini_coeff(values):
        arr = np.sort(np.array(values, dtype=float))
        n = len(arr)
        if n == 0 or arr.sum() == 0:
            return 0.0
        idx = np.arange(1, n + 1)
        return np.sum((2 * idx - n - 1) * arr) / (n * arr.sum())

    def hoover_idx(values):
        arr = np.array(values, dtype=float)
        if len(arr) == 0 or arr.sum() == 0:
            return 0.0
        return 0.5 * np.sum(np.abs(arr / arr.sum() - 1 / len(arr)))

    def theil_t(values):
        arr = np.array(values, dtype=float)
        arr = arr[arr > 0]
        if len(arr) == 0:
            return 0.0
        m = arr.mean()
        return np.mean((arr / m) * np.log(arr / m))

    m1, m2, m3 = st.columns(3)
    m1.metric("Gini Coefficient (Project Count)", f"{gini_coeff(filtered_clubs['total_projects']):.3f}")
    m2.metric("Gini Coefficient (Total Budget)", f"{gini_coeff(filtered_clubs['total_budget']):.3f}")
    m3.metric("Hoover / Theil T (Budget)", f"{hoover_idx(filtered_clubs['total_budget']):.3f} / {theil_t(filtered_clubs['total_budget']):.3f}")

    l_col, p_col = st.columns(2)
    with l_col:
        def get_lorenz(vals):
            arr = np.sort(np.array(vals, dtype=float))
            x = np.insert(np.arange(1, len(arr) + 1) / len(arr), 0, 0)
            y = np.insert(np.cumsum(arr) / arr.sum(), 0, 0) if arr.sum() > 0 else np.zeros(len(arr) + 1)
            return x, y

        xp, yp = get_lorenz(filtered_clubs["total_projects"])
        xb, yb = get_lorenz(filtered_clubs["total_budget"])

        fig_lorenz = go.Figure()
        fig_lorenz.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Line of Perfect Equality", line=dict(dash="dash", color="gray")))
        fig_lorenz.add_trace(go.Scatter(x=xp, y=yp, mode="lines", name="Club Project Volume", line=dict(color="#2b5c8f", width=3)))
        fig_lorenz.add_trace(go.Scatter(x=xb, y=yb, mode="lines", name="Club Total Expenditure", line=dict(color="#e63946", width=3)))
        fig_lorenz.update_layout(
            title="Lorenz Curve: Club Activity Volume vs. Financial Concentration",
            xaxis_title="Cumulative Share of Clubs",
            yaxis_title="Cumulative Share of Projects / Expenditure"
        )
        st.plotly_chart(fig_lorenz, use_container_width=True)

    with p_col:
        parity_melt = district_fairness.melt(
            id_vars="District",
            value_vars=["Population_Share_%", "Project_Share_%", "Budget_Share_%"],
            var_name="Indicator",
            value_name="Share (%)"
        )
        fig_parity = px.bar(
            parity_melt, x="District", y="Share (%)", color="Indicator", barmode="group",
            title="Nepal Census 2021 Population Share vs. Project & Budget Share"
        )
        st.plotly_chart(fig_parity, use_container_width=True)

    st.markdown("**District Fairness & Multidimensional Poverty Index (MPI) Parity Benchmarking:**")
    st.dataframe(district_fairness, use_container_width=True, hide_index=True)

# =========================================================
# TAB 4: ML CLUSTERS & BUDGET PREDICTOR
# =========================================================
with tab4:
    st.subheader("Machine Learning: K-Means Club Archetypes & Expenditure Predictor")
    left_col, right_col = st.columns([1.2, 1])

    with left_col:
        color_col = "Club_Archetype" if "Club_Archetype" in filtered_clubs.columns else "Cluster_ID"
        fig_cluster = px.scatter(
            filtered_clubs,
            x="total_projects",
            y="pct_outside_valley",
            color=filtered_clubs[color_col].astype(str),
            size="total_budget",
            hover_name="Rotaract Club Name",
            hover_data=["District", "pct_online", "pct_healthcare", "total_budget"],
            labels={
                color_col: "Club Archetype",
                "total_projects": "Total Projects Executed",
                "pct_outside_valley": "Outside Valley Projects (%)"
            },
            title="K-Means Club Segmentation (k = 3)"
        )
        st.plotly_chart(fig_cluster, use_container_width=True)

    with right_col:
        st.markdown("### Project Expenditure Estimator")
        st.caption("Estimates expected project budget (NPR) using your trained Random Forest Regression model.")

        if model_bundle is not None:
            pred_club = st.selectbox("Select Rotaract Club", sorted(club_df["Rotaract Club Name"].unique()))
            club_meta = club_df[club_df["Rotaract Club Name"] == pred_club].iloc[0]

            pred_dist = st.selectbox(
                "Club District",
                ["Kathmandu", "Lalitpur", "Bhaktapur"],
                index=["Kathmandu", "Lalitpur", "Bhaktapur"].index(club_meta["District"])
            )
            pred_cat = st.selectbox(
                "Project Category",
                ["Healthcare", "Education", "Community Development", "Environment", "Uncategorized / Other"]
            )
            pred_loc = st.selectbox(
                "Target Location Type",
                ["Inside Kathmandu Valley", "Outside Kathmandu Valley", "Online"]
            )

            if st.button("Predict Project Expenditure (NPR)", type="primary"):
                input_row = pd.DataFrame([{
                    "District": pred_dist,
                    "Project Category": pred_cat,
                    "Location Type": pred_loc,
                    "total_projects": club_meta["total_projects"],
                    "pct_outside_valley": club_meta["pct_outside_valley"],
                    "budget_reporting_rate": club_meta["budget_reporting_rate"]
                }])
                input_encoded = pd.get_dummies(input_row).reindex(columns=model_bundle["columns"], fill_value=0)
                pred_log = model_bundle["model"].predict(input_encoded)[0]
                pred_npr = np.expm1(pred_log)

                st.success(f"Estimated Expenditure: **NPR {pred_npr:,.2f}**")
                st.info(
                    f"**Club Profile ({pred_club}):** {int(club_meta['total_projects'])} total projects | "
                    f"{club_meta['pct_outside_valley']:.1f}% outside-Valley outreach."
                )
        else:
            st.warning("`budget_model.pkl` not found in the folder. Export it from your notebook to enable live predictions.")

# =========================================================
# TAB 5: AI RECOMMENDATIONS CHATBOT & REPORTS
# =========================================================
with tab5:
    st.subheader("AI Strategic Advisor Chatbot")
    st.caption(
        "Ask about any Rotaract club (e.g., *'Recommend projects for RAC Bhaktapur'*), "
        "district gaps (*'What are the gaps in Bhaktapur?'*), or top rural/healthcare clubs."
    )

    # Helper function to generate conversational answers from your thesis datasets
    def get_bot_reply(user_query: str) -> str:
        q = user_query.strip().lower()

        # 1. Check if the user mentioned a specific Rotaract club
        matched_clubs = [
            name for name in club_df["Rotaract Club Name"].dropna().unique()
            if name.lower() in q or name.lower().replace("rac ", "") in q
        ]
        if matched_clubs:
            # Pick the most specific (longest) club name match
            club_name = max(matched_clubs, key=len)
            row = club_df[club_df["Rotaract Club Name"] == club_name].iloc[0]
            recs = str(row.get("AI_Recommendations", "No specific gaps flagged.")).split(" | ")
            rec_bullets = "\n".join([f"- {r}" for r in recs])
            archetype = row.get("Club_Archetype", f"Cluster {row.get('Cluster_ID', 'N/A')}")
            geo_status = row.get("Geo_Pattern_Status", "Normal")

            return (
                f"### Strategic Profile: **{club_name}** ({row['District']} District)\n"
                f"- **Operational Archetype:** {archetype} ({geo_status})\n"
                f"- **Portfolio Scale:** {int(row['total_projects'])} projects | "
                f"**Outside-Valley Share:** {row['pct_outside_valley']:.1f}% | "
                f"**Online Share:** {row['pct_online']:.1f}%\n\n"
                f"**Tailored AI Recommendations:**\n{rec_bullets}"
            )

        # 2. Check if the user asked about a specific district (Kathmandu, Lalitpur, Bhaktapur)
        for dist in ["Kathmandu", "Lalitpur", "Bhaktapur"]:
            if dist.lower() in q:
                d_row = district_fairness[district_fairness["District"] == dist].iloc[0]
                baseline_cat = df["Project Category"].value_counts(normalize=True).mul(100)
                dist_cat = df[df["District"] == dist]["Project Category"].value_counts(normalize=True).mul(100)
                gaps = (dist_cat.subtract(baseline_cat, fill_value=0)).round(1)
                worst_cat = gaps.idxmin()
                worst_val = gaps.min()

                return (
                    f"### District Gap & Fairness Brief: **{dist}**\n"
                    f"- **Population Share (Census 2021):** {d_row['Population_Share_%']:.1f}% | "
                    f"**Project Share:** {d_row['Project_Share_%']:.1f}% | "
                    f"**Budget Share:** {d_row['Budget_Share_%']:.1f}%\n"
                    f"- **Primary Thematic Gap:** **{worst_cat}** ({worst_val:+.1f} percentage points vs. Valley average)\n"
                    f"- **Actionable Advice:** Mobilize {dist}-based clubs to co-host grant-backed **{worst_cat}** "
                    f"initiatives and expand outreach to underserved wards."
                )

        # 3. Check for rural / outside-valley outreach queries
        if any(k in q for k in ["rural", "outside", "outreach", "anomaly", "anomalies"]):
            top_rural = club_df.sort_values("pct_outside_valley", ascending=False).head(5)
            lines = "\n".join([
                f"- **{r['Rotaract Club Name']}** ({r['District']}): {r['pct_outside_valley']:.1f}% outside Valley ({int(r['total_projects'])} projects)"
                for _, r in top_rural.iterrows()
            ])
            return (
                "### Top Rural & Outside-Valley Outreach Clubs\n"
                "While the Valley average for outside-Valley projects is **16.4%**, these clubs lead rural delivery:\n"
                f"{lines}\n\n"
                "Clubs below **5%** outside-Valley reach are recommended to partner with these leaders on rural health or WASH camps."
            )

        # 4. Default helpful overview & prompt guide
        return (
            "I can give you tailored AI recommendations from your **1,400-project** dataset! Try asking:\n"
            "- *\"Give me recommendations for RAC Bhaktapur\"*\n"
            "- *\"Analyze RAC Kathmandu University Medical School\"*\n"
            "- *\"What are the fairness and thematic gaps in Bhaktapur?\"*\n"
            "- *\"Which clubs lead rural outreach outside the Valley?\"*"
        )

    # Initialize chat history in session state
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = [
            {
                "role": "assistant",
                "content": (
                    "Hello! I am your **Rotaract District 3292 Strategic Advisor**. "
                    "Ask me about any of the **54 clubs** or **3 Valley districts** to get tailored project and outreach recommendations."
                ),
            }
        ]

    # Quick-select club dropdown + clear chat button for easy live demos
    q_col1, q_col2 = st.columns([3, 1])
    with q_col1:
        quick_club = st.selectbox(
            "Quick-Ask about a Club (or type any question below):",
            options=["-- Select a club to ask --"] + sorted(club_df["Rotaract Club Name"].unique()),
            key="quick_club_select"
        )
    with q_col2:
        st.write("")
        st.write("")
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.chat_messages = st.session_state.chat_messages[:1]
            st.rerun()

    # Display conversation history
    chat_box = st.container(height=420)
    with chat_box:
        for msg in st.session_state.chat_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    # Handle either typed chat input or quick-select dropdown
    user_prompt = st.chat_input("Ask about a club, district gap, or rural outreach...")
    if not user_prompt and quick_club != "-- Select a club to ask --":
        if st.session_state.get("last_quick_club") != quick_club:
            st.session_state.last_quick_club = quick_club
            user_prompt = f"Give me AI recommendations for {quick_club}"

    if user_prompt:
        st.session_state.chat_messages.append({"role": "user", "content": user_prompt})
        reply = get_bot_reply(user_prompt)
        st.session_state.chat_messages.append({"role": "assistant", "content": reply})
        st.rerun()

    st.divider()
    st.subheader("Export Thesis Datasets & Reports")
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            label="Download Filtered Projects Dataset (CSV)",
            data=filtered_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="filtered_rotaract_projects.csv",
            mime="text/csv"
        )
    with d2:
        st.download_button(
            label="Download Club ML & AI Recommendations (CSV)",
            data=filtered_clubs.to_csv(index=False).encode("utf-8-sig"),
            file_name="club_ml_ai_recommendations.csv",
            mime="text/csv"
        )