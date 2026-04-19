import streamlit as st
import pickle
import numpy as np
import pandas as pd

# Load model and columns
model = pickle.load(open("ipl_model.pkl","rb"))
columns = pickle.load(open("columns.pkl","rb"))

st.title("🏏 IPL Score Predictor (Accurate Model)")

# Inputs
batting_team = st.selectbox("Batting Team", [
    'Mumbai Indians','Chennai Super Kings','Royal Challengers Bangalore',
    'Kolkata Knight Riders','Delhi Capitals','Rajasthan Royals',
    'Sunrisers Hyderabad','Punjab Kings'
])

bowling_team = st.selectbox("Bowling Team", [
    'Mumbai Indians','Chennai Super Kings','Royal Challengers Bangalore',
    'Kolkata Knight Riders','Delhi Capitals','Rajasthan Royals',
    'Sunrisers Hyderabad','Punjab Kings'
])

venue = st.selectbox("Venue",[ "Wankhede Stadium","Eden Gardens","Indore Stadium","Chepauk Stadium","Chennnaswami Stadium","Arun Jetli Stadium","Rajiv Gandhi Stadium"])

overs = st.number_input("Overs completed", 1, 20)
runs = st.number_input("Current runs", 0, 300)
wickets = st.number_input("Wickets fallen", 0, 10)

if st.button("Predict Score"):

    balls_left = 120 - (overs * 6)
    crr = (runs * 6) / (120 - balls_left)

    input_dict = {
        'current_score': runs,
        'balls_left': balls_left,
        'wickets': wickets,
        'crr': crr
    }

    # Convert to dataframe
    input_df = pd.DataFrame([input_dict])

    # Add missing columns
    for col in columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[columns]

    prediction = model.predict(input_df)[0]

    st.success(f"🎯 Predicted Final Score: {int(prediction)}")