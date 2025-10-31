# app.py
from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np


app = Flask(__name__)

# Load the trained model and feature names
try:
    model = joblib.load('house_price_model.pkl')
    feature_names = joblib.load('feature_names.pkl')
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    feature_names = []

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return render_template('result.html', 
                             prediction="Error: Model not loaded properly",
                             error=True)
    
    try:
        # Get form data
        form_data = request.form
        
        # Create feature array in the exact order the model expects
        features = []
        for feature in feature_names:
            value = float(form_data.get(feature, 0))
            features.append(value)
        
        # Convert to numpy array and reshape for prediction
        features_array = np.array(features).reshape(1, -1)
        
        # Make prediction
        prediction = model.predict(features_array)[0]
        
        # Format the prediction
        formatted_prediction = f"${prediction:,.2f}"
        
        return render_template('result.html', 
                             prediction=formatted_prediction,
                             error=False)
    
    except Exception as e:
        return render_template('result.html', 
                             prediction=f"Error: {str(e)}",
                             error=True)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for JSON requests"""
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        data = request.get_json()
        features = []
        
        for feature in feature_names:
            value = float(data.get(feature, 0))
            features.append(value)
        
        features_array = np.array(features).reshape(1, -1)
        prediction = model.predict(features_array)[0]
        
        return jsonify({
            'predicted_price': float(prediction),
            'formatted_price': f"${prediction:,.2f}"
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)