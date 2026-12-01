
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import mlflow




st.title(":yellow[Personality Test App]")
st.write("Welcome to the Personality Test App! This app will help you determine your personality type based on your responses to a series of questions. Please answer the questions honestly for the most accurate results.")

st.divider(width="stretch")

st.write("1=Disagree")
st.write("2=Slightly Disagree")
st.write("3=Neutral")
st.write("4=Slightly Agree")
st.write("5=Agree")

st.divider(width="stretch")

n1 = st.slider("I get stressed out easily.", min_value=1, max_value=5, value=3)
st.write("you selected:", n1)
n2 = st.slider("I am relaxed most of the time.", min_value=1, max_value=5, value=3)
st.write("you selected:", n2)
n3 = st.slider("I worry about things.", min_value=1, max_value=5, value=3)
st.write("you selected:", n3)
n4 = st.slider("I seldom feel blue.", min_value=1, max_value=5, value=3)
st.write("you selected:", n4)
n5 = st.slider("I am easily disturbed.", min_value=1, max_value=5, value=3)
st.write("you selected:", n5)
n6 = st.slider("I get upset easily.", min_value=1, max_value=5, value=3)
st.write("you selected:", n6)
n7 = st.slider("I change my mood a lot.", min_value=1, max_value=5, value=3)
st.write("you selected:", n7)
n8 = st.slider("I have frequent mood swings.", min_value=1, max_value=5, value=3)
st.write("you selected:", n8)
n9 = st.slider("I get irritated easily.", min_value=1, max_value=5, value=3)
st.write("you selected:", n9)
n10 = st.slider("I often feel blue.", min_value=1, max_value=5, value=3)
st.write("you selected:", n10)
e1 = st.slider("I am the life of the party.", min_value=1, max_value=5, value=3)
st.write("you selected:", e1)
e3 = st.slider("I feel comfortable around people.",min_value=1, max_value=5, value=3)
st.write("you selected:", e3)
e4 = st.slider("I keep in the background.", min_value=1, max_value=5, value=3)
st.write("you selected:", e4)
e5 = st.slider("I start conversations.", min_value=1, max_value=5, value=3)
st.write("you selected:", e5)
e7 = st.slider("I talk to a lot of different people at parties.",min_value=1, max_value=5, value=3)
st.write("you selected:", e7)
e9 = st.slider("I don't mind being the center of attention.", min_value=1, max_value=5, value=3)
st.write("you selected:", e9)
e10 = st.slider("I am quiet around strangers.",min_value=1, max_value=5, value=3)
st.write("you selected:", e10)
c4 = st.slider("I make a mess of things.", min_value=1, max_value=5, value=3)
st.write("you selected:", c4)
a4 = st.slider("I sympathize with others' feelings.", min_value=1, max_value=5, value=3)
st.write("you selected:", a4)
age = st.number_input("Age", min_value=12, max_value=150)

st.write("Age:", age)

gender = st.radio(

                "what are you",
                ["Male", "Female", "Other"],
                index=None

)
hand = st.radio(

                "what is your dominant Hand",
                ["Right", "Left", "Both"],
                index=None

)


model = joblib.load("pipeline.pkl")


person_survey = pd.DataFrame({
    "age": [age],
    "gender": [gender],
    "hand": [hand],
    "N6": [n6],
    "N8": [n8],
    "N7": [n7],
    "N1": [n1],
    "N10": [n10],
    "N3": [n3],
    'N9': [n9],
    'N5': [n5],
    'E3': [e3],
    'N2': [n2],
    'E5': [e5],
    'N4': [n4],
    'E7': [e7],
    'E4': [e4],
    'C4': [c4],
    'E1': [e1],
    'A4': [a4],
    'E10': [e10],
    'E9': [e9]

})


if st.button(":blue[Predict]"):
    if gender is None or hand is None:
        st.warning("Please choose your gender and dominant hand.")
    else:    
        st.write("Survey Data:")
        st.write(person_survey)
        st.write(model.predict(person_survey))










