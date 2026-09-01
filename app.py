from flask import Flask, request, render_template, jsonify
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load the trained model and model info
model = pickle.load(open('model.pkl', 'rb'))
model_info = pickle.load(open('model_info.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html',
                        feature_names=model_info['feature_names'],
                        target_names=model_info['target_names'])

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        features = []
        feature_names = model_info['feature_names']

        # Process each feature according to its type
        for feature_name in feature_names:
            form_value = request.form[feature_name]

            # Check if this feature was encoded (categorical)
            if feature_name in model_info['encoders']:
                # Use the encoder to transform the value
                encoder = model_info['encoders'][feature_name]
                try:
                    encoded_value = encoder.transform([form_value])[0]
                except ValueError:
                    # If value not in encoder, use the first class
                    encoded_value = encoder.transform([encoder.classes_[0]])[0]
                features.append(float(encoded_value))
            else:
                # Numerical feature
                features.append(float(form_value))

        # Convert to numpy array and scale
        features_array = np.array(features).reshape(1, -1)
        features_scaled = model_info['scaler'].transform(features_array)

        # Make prediction
        prediction = model.predict(features_scaled)

        # For regression, we don't have prediction_proba
        # We'll use R² as a confidence measure
        confidence = model_info['r2_score'] * 100

        # Prepare results
        results = {
            'prediction': float(prediction[0]),  # The predicted salary
            'confidence': f"{confidence:.2f}%",
            'input_features': dict(zip(feature_names, features))
        }

        return render_template('index.html',
                            feature_names=feature_names,
                            target_names=model_info['target_names'],
                            prediction_result=results)

    except Exception as e:
        error_msg = f"Error making prediction: {str(e)}"
        return render_template('index.html',
                            feature_names=model_info['feature_names'],
                            target_names=model_info['target_names'],
                            error=error_msg)

if __name__ == '__main__':
    print("=" * 50)
    print("STARTING SALARY PREDICTOR APP")
    print("=" * 50)
    print("Model loaded successfully!")
    print(f"Features: {model_info['feature_names']}")
    print(f"Model R2 Score: {model_info['r2_score']:.4f}")
    print(f"Model RMSE: {model_info['rmse']:.2f}")
    print("")
    print("Open your browser and go to: http://127.0.0.1:5000")
    print("=" * 50)
    app.run(debug=True, host='0.0.0.0', port=5000)
