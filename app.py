import os
from pathlib import Path
import pickle

from flask import Flask, render_template, request, redirect, url_for
from PIL import Image, ImageOps
import numpy as np
from tensorflow.keras.models import load_model


ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / 'models'
MODEL_FILE = MODELS_DIR / 'fashion_model.h5'
MODEL_INFO_FILE = MODELS_DIR / 'model_info.pkl'

app = Flask(__name__)
UPLOAD_FOLDER = ROOT / 'static' / 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = str(UPLOAD_FOLDER)

# load model
model = None
model_info = {}
if MODEL_FILE.exists():
    model = load_model(MODEL_FILE)

if MODEL_INFO_FILE.exists():
    with open(MODEL_INFO_FILE, 'rb') as f:
        model_info = pickle.load(f)


def prepare_image(path):
    img = Image.open(path).convert('L')
    # center-crop to square
    w, h = img.size
    min_side = min(w, h)
    left = (w - min_side) // 2
    top = (h - min_side) // 2
    img = img.crop((left, top, left + min_side, top + min_side))
    # improve contrast, then invert so dark-on-light becomes white-on-black
    # (Fashion-MNIST uses white objects on black backgrounds)
    img = ImageOps.autocontrast(img)
    img = ImageOps.invert(img)
    img = img.resize((28, 28))
    arr = np.array(img).astype('float32') / 255.0
    arr = np.expand_dims(arr, axis=(0, -1))  # shape (1,28,28,1)
    return arr


@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            return render_template('index.html', error='No file part')
        file = request.files['file']
        if file.filename == '':
            return render_template('index.html', error='No selected file')

        filename = file.filename
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(save_path)

        if model is None:
            return render_template('index.html', error='Model not found on server.')

        x = prepare_image(save_path)
        probs = model.predict(x)[0]
        top3_idx = probs.argsort()[-3:][::-1]
        classes = model_info.get('classes', [])
        top3 = []
        for idx in top3_idx:
            name = classes[idx] if classes and idx < len(classes) else str(idx)
            top3.append({'label': name, 'confidence': float(probs[idx]) * 100.0})

        # primary result is the top1
        return render_template('result.html', top3=top3, filename=filename)

    return render_template('index.html')


if __name__ == '__main__':
    app.run(debug=True)
