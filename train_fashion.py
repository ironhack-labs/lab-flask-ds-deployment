"""Train a small CNN on Fashion-MNIST and save the model + model_info.

This script downloads the dataset using Keras, trains a lightweight CNN
for demonstration, and writes the model to `models/fashion_model.h5` and
`models/model_info.pkl`.

Run: python train_fashion.py
"""
import os
from pathlib import Path
import pickle

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers


ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / 'models'
MODELS_DIR.mkdir(exist_ok=True)


def load_data():
    (x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
    # normalize and add channel axis
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    x_train = np.expand_dims(x_train, -1)
    x_test = np.expand_dims(x_test, -1)
    return (x_train, y_train), (x_test, y_test)


def build_model(input_shape=(28, 28, 1), n_classes=10):
    model = keras.Sequential([
        layers.Conv2D(32, 3, activation='relu', input_shape=input_shape),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation='relu'),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(n_classes, activation='softmax')
    ])
    from tensorflow.keras import optimizers
    opt = optimizers.Adam(learning_rate=5e-4)
    model.compile(optimizer=opt, loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


def main(epochs=30):
    (x_train, y_train), (x_test, y_test) = load_data()
    model = build_model()
    model.summary()

    # create explicit validation split from train set
    from sklearn.model_selection import train_test_split
    x_tr, x_val, y_tr, y_val = train_test_split(x_train, y_train, test_size=0.1, random_state=42)

    # data augmentation to improve robustness on real photos
    # NOTE: brightness_range removed — it uses PIL internally and corrupts
    #       float32 [0,1] images, causing training accuracy to collapse to ~10%.
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.08,
        height_shift_range=0.08,
        zoom_range=0.08,
        horizontal_flip=False,
    )
    datagen.fit(x_tr)

    batch_size = 128
    steps_per_epoch = max(1, len(x_tr) // batch_size)

    # callbacks to avoid overfitting and save best model
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
    best_path = MODELS_DIR / 'fashion_model_best.h5'
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3),
        # save best by validation accuracy which is often more robust when collapse occurs
        ModelCheckpoint(str(best_path), monitor='val_accuracy', save_best_only=True, verbose=1)
    ]

    # Quick sanity training on clean data to verify the model can learn
    print('\nRunning quick sanity training (3 epochs) on clean data...')
    model.fit(x_tr, y_tr, validation_data=(x_val, y_val), epochs=3, batch_size=batch_size, verbose=2)

    # Then continue with augmented training
    model.fit(datagen.flow(x_tr, y_tr, batch_size=batch_size),
              epochs=epochs,
              steps_per_epoch=steps_per_epoch,
              validation_data=(x_val, y_val),
              callbacks=callbacks)

    # evaluate on test set
    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    print(f'Test accuracy: {acc:.4f}  loss: {loss:.4f}')

    # ensure the app uses the best model
    final_path = MODELS_DIR / 'fashion_model.h5'
    if best_path.exists():
        import shutil
        shutil.copy(best_path, final_path)
        print(f'Best model copied to {final_path}')
    else:
        model.save(final_path)
        print(f'Model saved to {final_path}')

    model_info = {
        'classes': [
            'T-shirt/top','Trouser','Pullover','Dress','Coat',
            'Sandal','Shirt','Sneaker','Bag','Ankle boot'
        ]
    }
    info_path = MODELS_DIR / 'model_info.pkl'
    with open(info_path, 'wb') as f:
        pickle.dump(model_info, f)
    print(f'Model info saved to {info_path}')


if __name__ == '__main__':
    main()
