import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/pca_projection.csv")

# Sample points for speed
df = df.sample(3000)

plt.figure(figsize=(8,6))

for genre in df["track_genre"].unique():
    subset = df[df["track_genre"] == genre]
    plt.scatter(
        subset["pc1"],
        subset["pc2"],
        alpha=0.3,
        label=genre
    )

plt.title("Music Genre Map (PCA)")
plt.xlabel("PC1")
plt.ylabel("PC2")

plt.legend(fontsize=6)

plt.savefig("static/genre_map.png")