import pickle
import streamlit as st
from streamlit_option_menu import option_menu

dia_model = pickle.load(open("diabetes.sav",'rb'))

with st.sidebar:
    
  selected = option_menu('Multiple Disease Prediction System',
                         ['Diabeties Prediction'],
                         icons = ['activity'],
                         default_index=0)
  
if(selected == 'Diabeties Prediction'):
    
        st.title('Diabetes Prediction Using ML')
    
        col1, col2, col3 = st.columns(3)
    
        with col1:
            Pregnancies = st.text_input('Number of Pregnanacies')
        with col2:
            Glucose = st.text_input('Glucose Level')
        with col3:
            BloodPressure = st.text_input('Blood Pressure Level')
        with col1:
            SkinThickness = st.text_input('Skin Thickness value')
        with col2:
            Insulin = st.text_input('Insulin Level')
        with col3:
            BMI = st.text_input('BMI value')
        with col1:
            DiabetiesPedigreeFunction = st.text_input('Diabeties Padgree Function value')
        with col2:
            Age = st.text_input('Age of a Person')
  
        diab_diagnosis = ''

        if st.button('Diabeties Test Result'):
            diab_prediction = dia_model.predict([[Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetiesPedigreeFunction, Age]])
        
            if(diab_prediction[0]==1):
                diab_diagnosis = 'The person is Diabetic'
            else:
                diab_diagnosis = 'The person is not Diabetic'
        st.success(diab_diagnosis)