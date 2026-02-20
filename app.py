import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Set Page Config
st.set_page_config(page_title="Prosperity Prognosticator", layout="wide")

# Load Model and Scaler
@st.cache_resource
def load_assets():
    model = joblib.load('random_forest_model.pkl')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

model, scaler = load_assets()

# Sidebar Navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Predict Startup Success"])

# --- PAGE 1: HOME ---
if page == "Home":
    st.title("🚀 Prosperity Prognosticator")
    st.markdown("### Machine Learning for Startup Success Prediction")
    
    st.info("""
    This project provides insights into the potential success of new ventures by analyzing startup 
    characteristics, market trends, and funding data.
    """)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("🏦 Investors")
        st.write("Evaluate investment opportunities and assess the potential for returns.")
    with col2:
        st.subheader("🚀 Entrepreneurs")
        st.write("Incorporate success prediction insights into business planning and strategy.")
    with col3:
        st.subheader("🏛️ Policy Makers")
        st.write("Identify factors influencing startup success to design targeted support programs.")

# --- PAGE 2: PREDICTION ---
elif page == "Predict Startup Success":
    st.title("📊 Prediction Dashboard")
    st.write("Enter the startup's details below to predict if it will be **Acquired** or **Closed**.")

    with st.form("prediction_form"):
        # Section 1: Funding Info
        st.header("Funding & Milestones")
        c1, c2, c3 = st.columns(3)
        with c1:
            total_funding = st.number_input("Total Funding (USD)", min_value=0, value=1000000)
            rounds = st.number_input("Number of Funding Rounds", min_value=1, value=1)
        with c2:
            age_first = st.number_input("Age at First Funding (Years)", min_value=0.0, value=1.5)
            age_last = st.number_input("Age at Last Funding (Years)", min_value=0.0, value=3.0)
        with c3:
            milestones = st.number_input("Number of Milestones", min_value=0, value=2)
            relationships = st.number_input("Number of Relationships", min_value=0, value=5)

        # Section 2: Binary Flags
        st.header("Investment & Status")
        c4, c5, c6 = st.columns(3)
        with c4:
            has_vc = st.toggle("Has VC Funding?")
            has_angel = st.toggle("Has Angel Funding?")
        with c5:
            is_top500 = st.toggle("Is in Top 500?")
            avg_participants = st.number_input("Avg. Participants", min_value=1.0, value=2.0)
        with c6:
            st.write("Rounds Participated:")
            round_a = st.checkbox("Round A")
            round_b = st.checkbox("Round B")
            round_c = st.checkbox("Round C")
            round_d = st.checkbox("Round D")

        # Section 3: Location & Category
        st.header("Location & Category")
        c7, c8 = st.columns(2)
        with c7:
            state = st.selectbox("State Code", ["CA", "NY", "MA", "TX", "Other"])
        with c8:
            category = st.selectbox("Category", ["Software", "Web", "Mobile", "Enterprise", "Advertising", "Games/Video", "E-commerce", "Biotech", "Consulting", "Other"])

        submit = st.form_submit_button("Predict Result")

    if submit:
        # Prepare Feature Vector (Must match the 29 features used in training)
        # Location encoding
        states = [1 if state == s else 0 for s in ["CA", "NY", "MA", "TX", "Other"]]
        # Category encoding
        cats = [1 if category == c else 0 for c in ["Software", "Web", "Mobile", "Enterprise", "Advertising", "Games/Video", "E-commerce", "Biotech", "Consulting", "Other"]]
        
        # Assemble feature array
        input_data = [
            age_first, age_last, relationships, rounds, total_funding, milestones,
            *states, *cats,
            1 if has_vc else 0, 1 if has_angel else 0,
            1 if round_a else 0, 1 if round_b else 0, 1 if round_c else 0, 1 if round_d else 0,
            avg_participants, 1 if is_top500 else 0
        ]

        # Scale and Predict
        scaled_data = scaler.transform([input_data])
        prediction = model.predict(scaled_data)
        
        # Result UI
        st.divider()
        if prediction[0] == 1:
            st.balloons()
            st.success("### Prediction: **ACQUIRED** 🎉")
            st.write("This startup has high potential for success and growth.")
        else:
            st.error("### Prediction: **CLOSED** ⚠️")
            st.write("The model suggests a high risk of failure based on current metrics.")