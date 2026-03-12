import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
import pickle

# -------------------------
# Load dataset
# -------------------------

df = pd.read_csv("data/dataset.csv")

# Keep dataset small so the model stays lightweight
df = df.sample(5000, random_state=42)

features = [
    "tempo",
    "energy",
    "danceability",
    "loudness",
    "valence",
    "acousticness",
    "instrumentalness"
]

# Remove rows with missing values
df = df.dropna(subset=features + ["track_genre"])

# -------------------------
# Prepare training data
# -------------------------

X = df[features]
y = df["track_genre"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------
# Train model
# -------------------------

model = RandomForestClassifier(
    n_estimators=50,
    max_depth=15,
    n_jobs=-1,
    random_state=42
)

model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)

print("Model accuracy:", accuracy)

# -------------------------
# PCA for visualization
# -------------------------

pca = PCA(n_components=2)

pca_features = pca.fit_transform(X)

df["pc1"] = pca_features[:, 0]
df["pc2"] = pca_features[:, 1]

df.to_csv("data/pca_projection.csv", index=False)

# -------------------------
# Save models
# -------------------------

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("pca.pkl", "wb") as f:
    pickle.dump(pca, f)

print("Model and PCA saved.")