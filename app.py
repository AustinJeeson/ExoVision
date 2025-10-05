from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# -----------------------
#   Load all model files
# -----------------------
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
model = joblib.load(os.path.join(MODEL_DIR, 'planet_classifier.pkl'))
scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
imputer = joblib.load(os.path.join(MODEL_DIR, 'imputer.pkl'))
encoder = joblib.load(os.path.join(MODEL_DIR, 'label_encoder.pkl'))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Dynamically collect all numeric inputs from form
        user_inputs = {}
        for key, value in request.form.items():
            try:
                user_inputs[key] = float(value)
            except ValueError:
                user_inputs[key] = np.nan  # handle missing or invalid inputs

        # Convert to numpy array for model
        X = np.array(list(user_inputs.values())).reshape(1, -1)

        # Impute missing values, scale features
        X = imputer.transform(X)
        X = scaler.transform(X)

        # Predict class and confidence
        y_pred = model.predict(X)
        if hasattr(model, 'predict_proba'):
            confidence = np.max(model.predict_proba(X)) * 100
        else:
            confidence = None

        # Decode label
        label = encoder.inverse_transform(y_pred)[0]

        # Send all inputs dynamically to template
        return render_template(
            'result.html',
            prediction=label,
            confidence=round(confidence, 2) if confidence else None,
            inputs=user_inputs
        )

    except Exception as e:
        return f"Error during prediction: {e}"

if __name__ == "__main__":
    app.run(debug=True)
