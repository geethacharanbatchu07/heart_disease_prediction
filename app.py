import joblib
import numpy as np
from flask import Flask, request, jsonify, render_template
import pandas as pd

app = Flask(__name__)

# Load the model and scaler
model = joblib.load('random_forest_model.joblib')
scaler = joblib.load('standard_scaler.joblib')

# Define the feature names in the correct order as used during training
# This is crucial for consistent input to the scaler and model
feature_names = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
    'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
]

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from the form
        data = request.form.to_dict()
        input_values = [float(data[feature]) for feature in feature_names]

        # Convert to numpy array and reshape for single sample prediction
        input_array = np.array(input_values).reshape(1, -1)

        # Scale the input features
        scaled_input = scaler.transform(input_array)

        # Make prediction
        prediction = model.predict(scaled_input)
        prediction_proba = model.predict_proba(scaled_input)

        result = 'Heart Disease' if prediction[0] == 1 else 'No Heart Disease'
        confidence = round(prediction_proba[0][prediction[0]] * 100, 2)

        return render_template('index.html', prediction_text=f'Prediction: {result} with {confidence}% confidence')

    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {e}')

if __name__ == '__main__':
    app.run(debug=True)