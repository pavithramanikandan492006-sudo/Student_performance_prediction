import streamlit as st
import pandas as pd
import pickle

# Set up page layout
st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓")

st.title("🎓 Student Performance Index Predictor")
st.write("Enter the student's details below to predict their performance index using the ElasticNet model.")

# Load model and scaler safely
@st.cache_resource
def load_assets():
    try:
        with open('model_pickle.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('scaler_pickle.pkl', 'rb') as f:
            scaler = pickle.load(f)
        return model, scaler
    except FileNotFoundError:
        st.error("⚠️ Files not found! Please ensure 'model_pickle.pkl' and 'scaler_pickle.pkl' are in the same folder as app.py.")
        return None, None

model, scaler = load_assets()

if model is not None and scaler is not None:
    # Create input fields for user
    col1, col2 = st.columns(2)
    
    with col1:
        hours_studied = st.number_input("Hours Studied", min_value=1, max_value=12, value=5)
        previous_scores = st.number_input("Previous Scores (out of 100)", min_value=10, max_value=100, value=70)
        sleep_hours = st.number_input("Sleep Hours", min_value=2, max_value=12, value=7)
        
    with col2:
        papers_practiced = st.number_input("Sample Question Papers Practiced", min_value=0, max_value=20, value=3)
        extracurricular = st.selectbox("Extracurricular Activities", options=["No", "Yes"])
    
    # Map 'Yes'/'No' to 1/0 to match your notebook training data format
    extracurricular_encoded = 1 if extracurricular == "Yes" else 0
    
    # Predict Button
    if st.button("Predict Performance", type="primary"):
        # Put user input into a DataFrame exactly like the original dataset structure
        user_features = pd.DataFrame([[
            hours_studied, 
            previous_scores, 
            sleep_hours, 
            papers_practiced, 
            extracurricular_encoded
        ]])
        
        # 1. Scale inputs using the loaded training scaler
        user_features_scaled = scaler.transform(user_features)
        
        # 2. Predict using the loaded model
        prediction = model.predict(user_features_scaled)[0]
        
        # Clip values to valid percentage ranges if necessary (e.g., between 10 and 100)
        prediction = max(10.0, min(100.0, prediction))
        
        st.success(f"### Predicted Performance Index: **{prediction:.2f}**")
