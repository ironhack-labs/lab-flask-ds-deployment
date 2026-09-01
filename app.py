import pickle

import pandas as pd
from flask import Flask, render_template, request


app = Flask(__name__)


# Load trained model
with open("model.pkl", "rb") as file:
    model = pickle.load(file)


# Features expected by the model
FEATURES = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol"
]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        values = []

        for feature in FEATURES:
            values.append(float(request.form[feature]))

        input_data = pd.DataFrame(
            [values],
            columns=FEATURES
        )

        prediction = model.predict(input_data)[0]

        return render_template(
            "index.html",
            prediction=prediction
        )

    except (ValueError, KeyError):
        return render_template(
            "index.html",
            error="Please enter valid numerical values for all fields."
        )


if __name__ == "__main__":
    app.run(debug=True)