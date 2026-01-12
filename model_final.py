# HANDWRITTEN DIGIT RECOGNITION (MNIST-Custom)
import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt
import glob
import os

print("TensorFlow version:", tf.__version__)

# 1. MUAT DATA MNIST
mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalisasi 
x_train = x_train / 255.0
x_test = x_test / 255.0

# Tambah channel grayscale 
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

# 2. BANGUN MODEL CNN
model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 3. LATIH MODEL
model.fit(x_train, y_train, epochs=5, validation_data=(x_test, y_test))
model.save("handwrite_final.keras")

def preprocess_image(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Gagal membaca gambar: {path}")

    # Deteksi otomatis apakah background terang
    if np.mean(img) > 127:
        # Invert threshold agar digit putih di atas background hitam (sesuai MNIST)
        _, img = cv2.threshold(img, 120, 255, cv2.THRESH_BINARY_INV)
    else:
        _, img = cv2.threshold(img, 120, 255, cv2.THRESH_BINARY)

    # Resize ke 28x28 tanpa dilasi agar lubang '0' tidak tertutup
    img = cv2.resize(img, (28, 28), interpolation=cv2.INTER_AREA)

    # Centering angka
    x, y, w, h = cv2.boundingRect(img)
    roi = img[y:y+h, x:x+w]

    centered = np.zeros((28, 28), dtype=np.uint8)
    start_y = max(0, (14 - h // 2))
    start_x = max(0, (14 - w // 2))
    centered[start_y:start_y+h, start_x:start_x+w] = roi

    # Normalisasi dan reshape
    img = centered.astype('float32') / 255.0
    img = np.expand_dims(img, axis=(0, -1))
    return img, centered

# 4. PREDIKSI SEMUA GAMBAR DIGIT

image_files = sorted(glob.glob("digits/digit*.png"))

if not image_files:
    print("❌ Tidak ditemukan file digit di folder 'digits/'.")
else:
    print(f"🔍 Menemukan {len(image_files)} gambar untuk diprediksi.\n")

for img_path in image_files:
    try:
        processed, show_img = preprocess_image(img_path)
        prediction = model.predict(processed)
        predicted_digit = np.argmax(prediction)
        confidence = np.max(prediction)

        print(f"{os.path.basename(img_path)} ➜ Prediksi: {predicted_digit} (Keyakinan: {confidence:.2f})")

        # Tampilkan hasil visual
        plt.imshow(show_img, cmap='gray')
        plt.title(f"{os.path.basename(img_path)} → Prediksi: {predicted_digit}\nConfidence: {confidence:.2f}")
        plt.axis('off')
        plt.show()

    except Exception as e:
        print(f"⚠️ Error memproses {img_path}: {e}")

print("\n✅ Selesai memprediksi semua gambar digit.")
