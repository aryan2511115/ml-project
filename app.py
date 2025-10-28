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


import json
import pickle
import numpy as np
import os

# Load model & scaler (load once when function starts)
model_path = os.path.join(os.path.dirname(__file__), '../model/diabetes_model.pkl')
scaler_path = os.path.join(os.path.dirname(__file__), '../model/scaler.pkl')

model = pickle.load(open(model_path, 'rb'))
scaler = pickle.load(open(scaler_path, 'rb'))

def handler(request):
    if request.method == "POST":
        try:
            data = request.json
            features = np.array([[
                data["Pregnancies"], data["Glucose"], data["BloodPressure"],
                data["SkinThickness"], data["Insulin"], data["BMI"],
                data["DiabetesPedigreeFunction"], data["Age"]
            ]])

            features_scaled = scaler.transform(features)
            prediction = model.predict(features_scaled)[0]
            probability = model.predict_proba(features_scaled)[0][1]

            if prediction == 1:
                result = f"High risk of diabetes ({probability*100:.2f}%)"
            else:
                result = f"Low risk of diabetes ({(1-probability)*100:.2f}%)"

            return json.dumps({"result": result})
        except Exception as e:
            return json.dumps({"error": str(e)})
    return json.dumps({"message": "Send a POST request with feature data"})
