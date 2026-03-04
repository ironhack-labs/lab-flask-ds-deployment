# Step 2: Flask Web Application 
from flask import Flask, request, render_template, jsonify
import pickle
import numpy as np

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
        
        for feature_name in feature_names:
            # Convert feature names to form field names (replace spaces and special chars)
            form_field = feature_name.replace(' ', '_').replace('(', '').replace(')', '')
            features.append(float(request.form[form_field]))
        
        # Make prediction
        prediction = model.predict(np.array(features).reshape(1, -1))
        prediction_proba = model.predict_proba(np.array(features).reshape(1, -1))
        
        # Get the predicted class name
        predicted_class = model_info['target_names'][prediction[0]]
        confidence = max(prediction_proba[0]) * 100
        
        # Prepare results
        results = {
            'prediction': predicted_class,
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

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions"""
    try:
        data = request.json
        features = [data[f'feature_{i}'] for i in range(4)]
        
        prediction = model.predict(np.array(features).reshape(1, -1))
        prediction_proba = model.predict_proba(np.array(features).reshape(1, -1))
        
        return jsonify({
            'prediction': model_info['target_names'][prediction[0]],
            'confidence': float(max(prediction_proba[0])),
            'probabilities': dict(zip(model_info['target_names'], prediction_proba[0].tolist()))
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    print("Starting Flask application...")
    print("Model loaded successfully!")
    print(f"Features: {model_info['feature_names']}")
    print(f"Classes: {model_info['target_names']}")
    app.run(debug=True, host='0.0.0.0', port=5000)
