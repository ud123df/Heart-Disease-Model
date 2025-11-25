import pandas as pd 
import numpy as np
import streamlit as st
import joblib
from sklearn.metrics import r2_score, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns 

#load the files 

Heart_Disease = joblib.load('heart_disease_model.joblib')
heart_disease_data = pd.read_csv('heart_disease1.csv')

#title
st.title('Heart Disease Prediction')
st.write('Find if you have heart disease or not.')

#creating the list of the column's categories
hypertension = {
    'Yes':1,
    'No':0
}
diabities = {
    'Yes':1,
    'No':0
}
previous_heartattacks = {
    'Yes':1, 
    'No':0
}



Age = st.number_input('Age', 0)
Hypertension = st.selectbox('Hypertension',list(hypertension.keys()))
Diabities = st.selectbox('Diabetes',list(diabities.keys()))
Previous_Heart_Attack = st.selectbox('Previous_Heart_Attack',list(previous_heartattacks.keys()))
Cholestrol_Total = st.number_input('Cholestrol', 0)

# Hypertension_val = hypertension[Hypertension]
# Diabities_val = diabities[Diabities]
# Previous_Heart_Attack_val = previous_heartattacks[Previous_Heart_Attack]

if st.button('Check'):

    Hypertension_val = hypertension[Hypertension]
    Diabities_val = diabities[Diabities]
    Previous_Heart_Attack_val = previous_heartattacks[Previous_Heart_Attack]



    input_data = np.array([[
        float(Age), 
        float(Hypertension_val),
        float(Diabities_val), 
        float(Previous_Heart_Attack_val), 
        float(Cholestrol_Total)
    ]])

    prediction = Heart_Disease.predict(input_data)[0]

    proba = Heart_Disease.predict_proba(input_data)[0]
    confidence = np.max(proba)*100

    if prediction == 1:
        st.success('You have heart disease💀')
    else:
        st.success('You dont have Heart Disease😊')

    st.info(f"## Prediction Confidence: {confidence:2f}%")    


#data visualization 

st.bar_chart(heart_disease_data[['Hypertension', 'Heart_Disease']].head(20))
x = 'Hypertension'
y = 'Heart_Disease'

    

