# from flask import Flask, render_template, request
# import pickle
# import numpy as np

# app = Flask(__name__)

# # Load the trained model and scaler
# model = pickle.load(open('diabetes_model.pkl', 'rb'))
# scaler = pickle.load(open('scaler.pkl', 'rb'))

# @app.route('/')
# def home():
#     return render_template('index.html')

# @app.route('/predict', methods=['POST'])
# def predict():
#     # Get form data
#     try:
#         features = [float(x) for x in request.form.values()]
#     except ValueError:
#         return render_template('result.html', prediction_text="Invalid input! Please enter numeric values.")

#     # Convert to numpy array and reshape
#     final_features = np.array(features).reshape(1, -1)
    
#     # Scale features
#     final_features_scaled = scaler.transform(final_features)
    
#     # Make prediction
#     prediction = model.predict(final_features_scaled)[0]
#     probability = model.predict_proba(final_features_scaled)[0][1]  # probability of diabetes

#     if prediction == 1:
#         result = f"High risk of diabetes ({probability*100:.2f}%)"
#     else:
#         result = f"Low risk of diabetes ({(1-probability)*100:.2f}%)"

#     return render_template('result.html', prediction_text=result)

# if __name__ == "__main__":
#     app.run(debug=True)

import streamlit as st
import pickle
import numpy as np

# Load the model and scaler
model = pickle.load(open('diabetes_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

# Streamlit app
st.title("🩺 Diabetes Prediction App")
st.write("Enter the patient details below to predict diabetes risk.")

# Create input fields
pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
glucose = st.number_input("Glucose Level", min_value=0, max_value=300, value=120)
blood_pressure = st.number_input("Blood Pressure", min_value=0, max_value=200, value=70)
skin_thickness = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)
insulin = st.number_input("Insulin Level", min_value=0, max_value=900, value=85)
bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0)
dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.4)
age = st.number_input("Age", min_value=0, max_value=120, value=35)

# Predict button
if st.button("🔍 Predict Diabetes Risk"):
    try:
        features = np.array([[pregnancies, glucose, blood_pressure, skin_thickness,
                              insulin, bmi, dpf, age]])
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]
        probability = model.predict_proba(features_scaled)[0][1]

        if prediction == 1:
            st.error(f"⚠️ High risk of diabetes ({probability*100:.2f}%)")
        else:
            st.success(f"✅ Low risk of diabetes ({(1-probability)*100:.2f}%)")
    except Exception as e:
        st.warning(f"Error: {e}")
