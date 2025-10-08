import os
import pandas as pd
import numpy as np
import librosa
import librosa.display
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import matplotlib.pyplot as plt

DATASET_PATH = "UrbanSound8k"
metadata = pd.read_csv(os.path.join(DATASET_PATH, 'metadata/UrbanSound8k.csv'))

SAMPLES_TO_CONSIDER = 22050 * 4

def extract_mel_spectrogram(file_path, n_mels=64, n_fft=2048, hop_length=512):
    y, sr = librosa.load(file_path, sr=22050, duration=4)
    if len(y) < SAMPLES_TO_CONSIDER:
        y = np.pad(y, (0, SAMPLES_TO_CONSIDER - len(y)))
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db

X, y = [], []

for i in tqdm(range(len(metadata))):
    file = metadata.iloc[i]
    file_path = os.path.join(DATASET_PATH, 'audio', f'fold{file.fold}', file.slice_file_name)
    try:
        mel = extract_mel_spectrogram(file_path)
        X.append(mel)
        y.append(file.classID)
    except Exception as e:
        print(f"Error processing {file_path}: {e}")

X = np.array(X)
y = np.array(y)
X = X[..., np.newaxis]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=X_train[0].shape),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()


history = model.fit(X_train, y_train, epochs=25, batch_size=32, validation_data=(X_test, y_test))
model.save("urban_sound_classifier.h5")

plt.plot(history.history['accuracy'], label='train acc')
plt.plot(history.history['val_accuracy'], label='val acc')
plt.legend()
plt.title("Model accuracy")
plt.show()

loss, acc = model.evaluate(X_test, y_test)
print(f"Test accuracy: {acc:.2f}")