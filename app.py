from flask import Flask, render_template, request
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load your trained model
model = pickle.load(open('model.pkl', 'rb'))

# Define the expected feature names (same order as training)
num_features = ['Age', 'RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
cat_features = ['HomePlanet', 'CryoSleep', 'Cabin', 'Destination', 'VIP']

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Collect form inputs
        form_data = request.form

        # Separate numerical and categorical inputs
        num_values = [float(form_data[f]) for f in num_features]
        cat_values = [form_data[f] for f in cat_features]

        # Create DataFrame with correct column names
        data_dict = {**dict(zip(num_features, num_values)), **dict(zip(cat_features, cat_values))}
        input_df = pd.DataFrame([data_dict])

        # Predict
        prediction = model.predict(input_df)[0]

        result = "🟢 Transported" if prediction == 1 else "🔴 Not Transported"
        return render_template('result.html', prediction=result)

    except Exception as e:
        return render_template('result.html', prediction=f"Error: {e}")

if __name__ == "__main__":
    app.run(debug=True)