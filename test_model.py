import pickle
import numpy as np

model = pickle.load(open("model.pkl","rb"))

features = np.array([[130,0.8,0.65,-5,0.25,0.12,0.4]])

probs = model.predict_proba(features)[0]
classes = model.classes_

genre_index = list(classes).index("indie")

print("Indie probability:", probs[genre_index])