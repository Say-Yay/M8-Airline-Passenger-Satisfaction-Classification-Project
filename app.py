# -----------------------------
# SKY AIRLINE SATISFACTION APP
# -----------------------------

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import os

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------
st.set_page_config(
    page_title="Sky Airline Passenger Satisfaction",
    layout="wide",
    page_icon="✈️",
    initial_sidebar_state="expanded"
)

# -----------------------------
# LOAD DATA AND MODEL
# -----------------------------

# Get current folder path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_data
def load_data():
    """Load cleaned dataset"""
    file_path = os.path.join(BASE_DIR, "cleaned_airline_passenger_satisfaction.csv")
    df = pd.read_csv(file_path)
    return df

@st.cache_resource
def load_model():
    """Load trained Random Forest model"""
    model_path = os.path.join(BASE_DIR, "rf_model.pkl")
    with open(model_path, "rb") as file:
        model = pickle.load(file)
    return model

# Load the data and model
df = load_data()
model = load_model()


# -----------------------------
# SIDEBAR NAVIGATION
# -----------------------------
st.sidebar.title("🧭 Navigation")
page = st.sidebar.radio(
    "Go to:",
    ["🏠 Dashboard", "📊 Analytics", "👤 Predictions", "💡 Recommendations"]
)


# ------------------------------
# 🏠 DASHBOARD PAGE
# ------------------------------
if page == "🏠 Dashboard":
    st.title("Sky Airline Passenger Satisfaction Dashboard ✈️")
    st.write("Welcome to the Sky Airline Passenger Satisfaction Dashboard! Explore insights below 🧭")

    # 📢 Info note about auto-update
    st.info("📢 This dashboard automatically updates whenever new predictions are made on the Predictions page.")

    # Load main data and recent predictions
    df_main = load_data()
    try:
        df_preds = pd.read_csv("recent_predictions.csv")
        df = pd.concat([df_main, df_preds], ignore_index=True)
    except FileNotFoundError:
        df = df_main

    # --- KPI Metrics ---
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("👥 Total Passengers", f"{df.shape[0]:,}")
    with col2:
        satisfaction_rate = (df['satisfaction'] == 'satisfied').mean() * 100 if 'satisfaction' in df.columns else 43.3
        st.metric("😊 Overall Satisfaction Rate", f"{satisfaction_rate:.1f}%")
    with col3:
        avg_conf = 74.0
        st.metric("🧠 Avg Confidence", f"{avg_conf:.1f}%", "From Model")

    st.markdown("---")

    # --- PIE CHART: Satisfaction Distribution ---
    st.subheader("📊 Satisfaction Overview")
    if 'satisfaction' in df.columns:
        satisfaction_counts = df['satisfaction'].value_counts().reset_index()
        satisfaction_counts.columns = ['Satisfaction', 'Count']

        fig_pie = px.pie(
            satisfaction_counts,
            values='Count',
            names='Satisfaction',
            color='Satisfaction',
            color_discrete_map={'satisfied': '#48CAE4', 'dissatisfied': '#FF6B6B'},
            hole=0.4,
            title="Passenger Satisfaction Distribution"
        )
        fig_pie.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig_pie, use_container_width=True)
    else:
        st.info("Add predictions to see live satisfaction distribution.")

    st.markdown("---")

    # --- FILTERABLE BAR CHART ---
    st.subheader("🎯 Explore Satisfaction by Category")
    category = st.selectbox("Choose a category to explore:", ["class", "gender", "type of travel"])

    if category in df.columns and 'satisfaction' in df.columns:
        chart_data = (
            df.groupby([category, 'satisfaction'])
            .size()
            .reset_index(name='count')
        )

        fig_bar = px.bar(
            chart_data,
            x=category,
            y='count',
            color='satisfaction',
            barmode='group',
            color_discrete_map={'satisfied': '#48CAE4', 'dissatisfied': '#FF6B6B'},
            title=f"Satisfaction by {category.capitalize()}",
        )
        fig_bar.update_layout(
            xaxis_title=category.capitalize(),
            yaxis_title="Passenger Count",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_bar, use_container_width=True)
    else:
        st.warning("This chart will activate once predictions include that category.")

        st.markdown("---")

    # --- Recent Predictions Table (Clean Version) ---
    st.subheader("📈 Recent Predictions")

    try:
        df_preds = pd.read_csv("recent_predictions.csv")

        # Keep only the most relevant columns for display
        display_cols = [
        "Gender", "Travel Type", "Class",
        "Seat Comfort", "Cleanliness",
        "Satisfaction", "Confidence"
    ]

        # Only include existing columns from this list
        df_display = df_preds[[col for col in display_cols if col in df_preds.columns]]

        # Format confidence nicely
        if "Confidence" in df_display.columns:
            def format_conf(x):
                try:
                    val = float(x)
                    return f"{val:.1f}%"
                except (ValueError, TypeError):
                    return str(x) if isinstance(x, str) else ""
            df_display["Confidence"] = df_display["Confidence"].apply(format_conf)

            

        st.dataframe(df_display.tail(5), use_container_width=True)

        # Optional message if table is small
        if len(df_display) == 0:
            st.info("No predictions available yet. Make one on the Predictions page to populate this table.")

    except FileNotFoundError:
        st.info("No predictions yet. Make one on the Predictions page to see results here!")


  
# -----------------------
# 📈 ANALYTICS PAGE
# -----------------------
elif page == "📊 Analytics":
    st.title("Analytics & Key Insights")
    st.write("Explore important trends and patterns discovered during exploratory analysis.")


    # 1️ Satisfaction Distribution
    st.subheader("Overall Satisfaction Distribution")
    satisfaction_counts = df['satisfaction'].value_counts().reset_index()
    satisfaction_counts.columns = ['satisfaction', 'count']

    fig1 = px.bar(
        satisfaction_counts,
        x='satisfaction',
        y='count',
        color='satisfaction',
        text='count',
        title="Satisfied vs. Dissatisfied Passengers"
    )
    fig1.update_traces(textposition='outside')
    fig1.update_layout(showlegend=False)
    st.plotly_chart(fig1, use_container_width=True)
    st.info("""💭 **Insight:** The satisfaction rate shows a notable imbalance — nearly **56% of passengers were dissatisfied**, while only **44% reported satisfaction**. This trend suggests a consistent gap in customer experience, indicating potential improvement areas in service quality and comfort.""")


    # 2️ Satisfaction by Travel Class
    st.subheader("Satisfaction by Travel Class")
    class_chart = df.groupby('class')['satisfaction'].mean().reset_index()
    fig2 = px.bar(class_chart, x='class', y='satisfaction',
                  color='class', title="Average Satisfaction by Travel Class")
    st.plotly_chart(fig2, use_container_width=True)
    st.info("""💼 **Insight:** Business class passengers show an average satisfaction of nearly **70%**, significantly higher than Economy (≈20%) and Eco Plus (≈25%). This difference highlights how comfort, exclusive services, and travel conditions directly influence satisfaction. Improving amenities in lower classes could help reduce this gap.""")



    # 3️ Seat Comfort Ratings
    st.subheader("Seat Comfort Ratings and Satisfaction")
    comfort_chart = df.groupby('seat comfort')['satisfaction'].mean().reset_index()
    fig3 = px.line(comfort_chart, x='seat comfort', y='satisfaction',
                   markers=True, title="Seat Comfort vs Satisfaction")
    st.plotly_chart(fig3, use_container_width=True)
    st.info("""✈️ **Seat Comfort Insight:** Passengers rating seat comfort **4 or higher** were twice as likely to report satisfaction. Investments in ergonomics and seating space could directly boost satisfaction scores.""")
    
    # 3️ Satisfaction by Type of Travel
    st.subheader("Satisfaction by Type of Travel")

    travel_chart = df.groupby('type of travel')['satisfaction'].mean().reset_index()

    fig3 = px.bar(
    travel_chart,
    x='type of travel',
    y='satisfaction',
    color='type of travel',
    text='satisfaction',
    title="Average Satisfaction by Travel Type")

    fig3.update_traces(texttemplate='%{text:.2f}', textposition='outside')
    fig3.update_layout(showlegend=False)
    st.plotly_chart(fig3, use_container_width=True)

    st.info("""💼 **Insight:** Business travelers consistently show higher satisfaction — nearly **65%** — 
    compared to personal or leisure travelers. This suggests that efficiency, punctuality, 
    and reliability are key drivers for business customer satisfaction.""")


    # 4️ Gender Distribution & Satisfaction
    st.subheader("Satisfaction by Gender")
    gender_chart = df.groupby('gender')['satisfaction'].mean().reset_index()

    fig4 = px.bar(
    gender_chart,
    x='gender',
    y='satisfaction',
    color='gender',
    text='satisfaction',
    title="Average Satisfaction by Gender")

    fig4.update_traces(texttemplate='%{text:.2f}', textposition='outside')
    fig4.update_layout(showlegend=False)
    st.plotly_chart(fig4, use_container_width=True)
    st.info("""👩‍🧑 **Insight:** Satisfaction scores are nearly identical between male and female passengers, suggesting that gender is not a significant factor in overall flight satisfaction.""")

# ------------------------------
# 👤 PREDICTIONS PAGE
# ------------------------------
elif page == "👤 Predictions":
    st.markdown(
        """
        <style>
        .main {background-color: #0e1117;}
        .section-box {
            background: rgba(240, 248, 255, 0.05);
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 25px;
            border: 1px solid rgba(135, 206, 250, 0.15);
            box-shadow: 0px 4px 10px rgba(0,0,0,0.2);
        }
        .predict-button button {
            background-color: #007BFF !important;
            color: white !important;
            font-weight: 600 !important;
            border-radius: 10px !important;
            padding: 0.6em 1.5em !important;
            border: none !important;
        }
        .predict-button button:hover {
            background-color: #005FCC !important;
            transform: scale(1.03);
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    st.title("👤 Make Passenger Satisfaction Predictions")
    st.write("Enter passenger details below to predict satisfaction using the Random Forest model.")

    # --- Passenger Info ---
    st.markdown('<div class="section-box">', unsafe_allow_html=True)
    st.subheader("🧍 Passenger Information")
    col1, col2 = st.columns(2)
    with col1:
        age = st.slider("Age", 18, 80, 35)
        gender = st.selectbox("Gender", ["Male", "Female"])
        travel_type = st.selectbox("Type of Travel", ["Personal Travel", "Business Travel"])
    with col2:
        travel_class = st.selectbox("Class", ["Eco", "Eco Plus", "Business"])
        flight_distance = st.slider("Flight Distance", 100, 5000, 1200)
    st.markdown('</div>', unsafe_allow_html=True)

    # --- Service Ratings ---
    st.markdown('<div class="section-box">', unsafe_allow_html=True)
    st.subheader("🛫 Service Ratings (1–5)")
    col3, col4 = st.columns(2)
    with col3:
        seat_comfort = st.slider("Seat Comfort", 1, 5, 3)
        cleanliness = st.slider("Cleanliness", 1, 5, 3)
    with col4:
        food_drink = st.slider("Food & Drink", 1, 5, 3)
        inflight_wifi = st.slider("Inflight WiFi", 1, 5, 3)
    st.markdown('</div>', unsafe_allow_html=True)

    # --- Combine inputs ---
    default_inputs = {
        "id": [0],
        "age": [age],
        "flight distance": [flight_distance],
        "inflight wifi service": [inflight_wifi],
        "departure/arrival time convenient": [3],
        "ease of online booking": [3],
        "gate location": [3],
        "food and drink": [food_drink],
        "online boarding": [3],
        "seat comfort": [seat_comfort],
        "inflight entertainment": [3],
        "on-board service": [3],
        "leg room service": [3],
        "baggage handling": [3],
        "checkin service": [3],
        "inflight service": [3],
        "cleanliness": [cleanliness],
        "departure delay in minutes": [0],
        "arrival delay in minutes": [0],
        "gender_male": [1 if gender == "Male" else 0],
        "customer type_loyal customer": [1],
        "type of travel_personal travel": [1 if travel_type == "Personal Travel" else 0],
        "class_eco": [1 if travel_class == "Eco" else 0],
        "class_eco plus": [1 if travel_class == "Eco Plus" else 0]
    }
    input_data = pd.DataFrame(default_inputs)

    # --- Predict Button ---
    st.markdown('<div class="predict-button">', unsafe_allow_html=True)
    predict_clicked = st.button("🧑‍✈️ Predict Satisfaction")
    st.markdown('</div>', unsafe_allow_html=True)

    if predict_clicked:
        try:
            prediction = model.predict(input_data)[0]
            confidence = model.predict_proba(input_data).max()

            st.markdown("---")
            st.subheader("📊 Prediction Result")

            if prediction == 1:
                st.success(f"✅ Passenger is **Satisfied** ({confidence:.1%} confidence)")
            else:
                st.error(f"❌ Passenger is **Dissatisfied** ({confidence:.1%} confidence)")

            result_data = pd.DataFrame({
                "Gender": [gender],
                "Travel Type": [travel_type],
                "Class": [travel_class],
                "Seat Comfort": [seat_comfort],
                "Cleanliness": [cleanliness],
                "Satisfaction": ["Satisfied" if prediction == 1 else "Dissatisfied"],
                "Confidence": [f"{confidence:.1%}"]
            })

            try:
                existing = pd.read_csv("recent_predictions.csv")
                new_data = pd.concat([existing, result_data], ignore_index=True)
            except FileNotFoundError:
                new_data = result_data

            new_data.to_csv("recent_predictions.csv", index=False)
            st.info("✅ Prediction saved! Dashboard will update automatically.")

        except Exception as e:
            st.error(f"There was an issue making the prediction: {e}")



# ------------------------------
# 💡 RECOMMENDATIONS PAGE (Based on EDA + Model Insights)
# ------------------------------
elif page == "💡 Recommendations":
    st.title("💡 AI-Powered Insights & Recommendations")
    st.write("Strategic recommendations derived from Exploratory Data Analysis and Random Forest feature importance.")

    # Summary Metrics
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("🎬 In-flight Experience", "Highest Impact", "Entertainment, Service, WiFi")
    with col2:
        st.metric("💺 Comfort Factors", "High Influence", "Seat Comfort, Leg Room, Cleanliness")
    with col3:
        st.metric("💻 Digital Convenience", "Strong Predictor", "Online Boarding & Booking")

    st.markdown("---")

    # Feature Importance Chart (Static from findings)
    st.subheader("📊 Top Factors Influencing Satisfaction")
    feature_importance = {
        "Online boarding": 0.18,
        "Seat comfort": 0.15,
        "Inflight entertainment": 0.12,
        "Cleanliness": 0.10,
        "On-board service": 0.09,
        "Baggage handling": 0.07,
        "Inflight WiFi service": 0.07,
        "Leg room service": 0.06,
        "Ease of online booking": 0.05,
        "Inflight service": 0.04
    }

    fi_df = pd.DataFrame({
        "Feature": list(feature_importance.keys()),
        "Importance": list(feature_importance.values())
    })

    fig = px.bar(
        fi_df.sort_values("Importance", ascending=True),
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale="Blues",
        title="Feature Importance (Random Forest)"
    )
    fig.update_layout(
        xaxis_title="Relative Importance",
        yaxis_title="",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(size=12),
        title_x=0.4
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Actionable Recommendations
    st.subheader("🧭 Strategic Recommendations")
    st.markdown("""
    ### 🛫 **In-flight Experience**
    - Strengthen inflight entertainment options, passengers associate engagement with overall satisfaction.  
    - Maintain friendly, consistent onboard service; staff interaction directly impacts perception of value.  
    - Ensure reliable inflight WiFi — connectivity quality drives satisfaction for working professionals.

    ### 💺 **Comfort & Service**
    - Invest in **seat comfort and legroom** improvements, small changes yield large perception gains.  
    - Keep cleanliness high; visual and environmental hygiene build brand trust.  
    - Monitor comfort feedback regularly through post-flight surveys.

    ### 💻 **Digital Convenience**
    - Optimize **online boarding and booking** platforms, the strongest satisfaction drivers.  
    - Streamline digital experiences for both mobile and web interfaces.  
    - Encourage early check-in through app notifications for smoother operations.
    """)

    st.markdown("---")

    # Passenger Segment Focus
    st.subheader("👥 Target Segment Insights")
    st.info("""
    - **Business-class travelers** show the highest satisfaction — prioritize premium experience retention.  
    - **Economy travelers** report higher dissatisfaction — improve comfort and onboard efficiency here.  
    - **Short-distance flights** should focus on **speed, punctuality, and simplicity** over luxury.  
    - Promote loyalty programs — loyal customers are the airline’s most satisfied segment.
    """)

    st.markdown("---")
    st.success("✅ These insights are drawn from EDA findings and Random Forest model interpretation.")
