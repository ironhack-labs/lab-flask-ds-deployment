from dotenv import load_dotenv
import os

load_dotenv()

print("CLIENT_ID:", os.getenv("SPOTIPY_CLIENT_ID"))
print("CLIENT_SECRET:", os.getenv("SPOTIPY_CLIENT_SECRET"))

from flask import Flask, render_template, request
import pickle
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

import spotipy
from spotipy.oauth2 import SpotifyClientCredentials


# -------------------------
# Spotify API Setup
# -------------------------

auth_manager = SpotifyClientCredentials()

sp = spotipy.Spotify(auth_manager=auth_manager)

# confirm token works
try:
    token = auth_manager.get_access_token(as_dict=False)
    print("Spotify token acquired:", bool(token))
except Exception as e:
    print("Spotify authentication failed:", e)


# -------------------------
# Flask App
# -------------------------

app = Flask(__name__)


# -------------------------
# Load ML Models
# -------------------------

model = pickle.load(open("model.pkl", "rb"))
pca = pickle.load(open("pca.pkl", "rb"))

df_map = pd.read_csv("data/pca_projection.csv")


# -------------------------
# Model Features
# -------------------------

features = [
    "tempo",
    "energy",
    "danceability",
    "loudness",
    "valence",
    "acousticness",
    "instrumentalness"
]


# -------------------------
# Indie Baseline Profile
# -------------------------

indie_df = df_map[df_map["track_genre"] == "indie"]
indie_profile = indie_df[features].mean()


# -------------------------
# Extract Spotify Track ID
# -------------------------

def extract_track_id(url):

    if "track/" in url:
        return url.split("track/")[1].split("?")[0]

    return url


# -------------------------
# Spotify Feature Extraction
# -------------------------

def get_spotify_features(track_url):

    track_id = extract_track_id(track_url)

    audio = sp.audio_features(track_id)[0]

    if audio is None:
        raise Exception("Spotify returned no audio features.")

    return [
        audio["tempo"],
        audio["energy"],
        audio["danceability"],
        audio["loudness"],
        audio["valence"],
        audio["acousticness"],
        audio["instrumentalness"]
    ]


# -------------------------
# PCA Genre Map Visualization
# -------------------------

def create_user_plot(user_pc1, user_pc2):

    plt.figure(figsize=(8,6))

    sample = df_map.sample(3000)

    for genre in sample["track_genre"].unique():

        subset = sample[sample["track_genre"] == genre]

        plt.scatter(
            subset["pc1"],
            subset["pc2"],
            alpha=0.2
        )

    plt.scatter(
        user_pc1,
        user_pc2,
        color="red",
        marker="*",
        s=300
    )

    plt.title("Music Genre Map (PCA)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")

    plt.savefig("static/user_map.png")
    plt.close()


# -------------------------
# Radar Chart Visualization
# -------------------------

def create_radar_chart(user_values):

    labels = features

    user = np.array(user_values)
    baseline = np.array(indie_profile)

    angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False)

    user = np.concatenate((user, [user[0]]))
    baseline = np.concatenate((baseline, [baseline[0]]))
    angles = np.concatenate((angles, [angles[0]]))

    fig = plt.figure(figsize=(6,6))
    ax = fig.add_subplot(111, polar=True)

    ax.plot(angles, user, linewidth=2, label="Your Track")
    ax.fill(angles, user, alpha=0.25)

    ax.plot(angles, baseline, linewidth=2, label="Indie Avg")

    ax.set_thetagrids(angles[:-1] * 180/np.pi, labels)

    ax.set_title("Audio Profile Comparison")

    ax.legend(loc="upper right")

    plt.savefig("static/radar_chart.png")
    plt.close()


# -------------------------
# Home Page
# -------------------------

@app.route("/")
def home():

    return render_template("index.html")


# -------------------------
# Manual Feature Prediction
# -------------------------

@app.route("/predict", methods=["POST"])
def predict():

    try:

        values = [float(request.form[f]) for f in features]

        X = np.array(values).reshape(1, -1)

        probs = model.predict_proba(X)[0]
        classes = model.classes_

        genre_index = list(classes).index("indie")

        probability = round(probs[genre_index] * 100, 1)

        coords = pca.transform(X)

        create_user_plot(coords[0][0], coords[0][1])
        create_radar_chart(values)

        return render_template(
            "index.html",
            prediction=probability,
            show_result=True
        )

    except Exception as e:

        return render_template(
            "index.html",
            error=str(e)
        )


# -------------------------
# Spotify Track Prediction
# -------------------------

@app.route("/spotify_predict", methods=["POST"])
def spotify_predict():

    try:

        url = request.form["spotify_url"]

        values = get_spotify_features(url)

        X = np.array(values).reshape(1, -1)

        probs = model.predict_proba(X)[0]
        classes = model.classes_

        genre_index = list(classes).index("indie")

        probability = round(probs[genre_index] * 100, 1)

        coords = pca.transform(X)

        create_user_plot(coords[0][0], coords[0][1])
        create_radar_chart(values)

        return render_template(
            "index.html",
            prediction=probability,
            show_result=True
        )

    except Exception as e:

        print("Spotify error:", e)

        return render_template(
            "index.html",
            error=str(e)
        )


# -------------------------
# Run Flask Server
# -------------------------

if __name__ == "__main__":

    app.run(debug=True)