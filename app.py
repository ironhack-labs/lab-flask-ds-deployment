from flask import Flask, render_template, request
import joblib
import numpy as np


app = Flask(__name__)


# Load the trained machine learning model
model = joblib.load("iris_model.pkl")


# Iris species names
iris_species = [
    "Iris Setosa",
    "Iris Versicolor",
    "Iris Virginica"
]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        # Get values from the form
        sepal_length = float(request.form["sepal_length"])
        sepal_width = float(request.form["sepal_width"])
        petal_length = float(request.form["petal_length"])
        petal_width = float(request.form["petal_width"])

        # Validate that measurements are positive
        if (
            sepal_length <= 0
            or sepal_width <= 0
            or petal_length <= 0
            or petal_width <= 0
        ):
            raise ValueError("Measurements must be greater than zero.")

        # Create input array
        features = np.array([[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]])

        # Make prediction
        prediction = model.predict(features)[0]

        # Convert prediction to species name
        species = iris_species[prediction]

        # Calculate prediction probabilities
        probabilities = model.predict_proba(features)[0]
        confidence = probabilities[prediction] * 100

        return render_template(
            "result.html",
            species=species,
            confidence=confidence,
            sepal_length=sepal_length,
            sepal_width=sepal_width,
            petal_length=petal_length,
            petal_width=petal_width
        )

    except (ValueError, KeyError, TypeError):
        return render_template(
            "index.html",
            error="Please enter valid positive numbers for all measurements."
        )


if __name__ == "__main__":
    app.run(debug=True)