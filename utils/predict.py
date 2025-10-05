# predict.py

from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import os

# Initialize Flask app
app = Flask(__name__)

# Load models and scaler once when the server starts
MODEL_PATH = os.path.join("..", "models", "planet_classifier.pkl")
SCALER_PATH = os.path.join("..", "models", "scaler.pkl")


model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

@app.route('/')
def home():
    return render_template('index.html')  # Your input form

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Extract features from POST request
        features = request.form.to_dict()
        feature_values = [float(features[key]) for key in features]

        # Convert to numpy array and reshape for scaler
        feature_array = np.array(feature_values).reshape(1, -1)
        scaled_features = scaler.transform(feature_array)

        # Make prediction
        prediction = model.predict(scaled_features)[0]
        prediction_proba = model.predict_proba(scaled_features).max()

        # Return result to template
        return render_template(
            'result.html',
            prediction=prediction,
            probability=round(prediction_proba * 100, 2)
        )

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)
