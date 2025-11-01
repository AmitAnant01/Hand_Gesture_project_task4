
import os
import cv2
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report, confusion_matrix

ROOT_DIR = r"C:\Users\abhia\OneDrive\Desktop\ProdigyTask\leapGestRecog"  
IMAGE_SIZE = 64
EPOCHS = 10
BATCH_SIZE = 32
RANDOM_STATE = 42


def load_data(root_dir, image_size):
    images = []
    labels = []


    for subject in os.listdir(root_dir):
        subject_path = os.path.join(root_dir, subject)
        if not os.path.isdir(subject_path):
            continue

        for gesture in os.listdir(subject_path):
            gesture_path = os.path.join(subject_path, gesture)
            if not os.path.isdir(gesture_path):
                continue


            for img_name in os.listdir(gesture_path):
                img_path = os.path.join(gesture_path, img_name)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

                if img is None:
                    continue

                img = cv2.resize(img, (image_size, image_size))
                images.append(img)
                labels.append(gesture)

    images = np.array(images).astype('float32') / 255.0 
    labels = np.array(labels)

    print(f"Loaded {len(images)} images and {len(labels)} labels.")
    return images, labels


print("\n--- Starting Data Loading ---")
images, labels = load_data(ROOT_DIR, IMAGE_SIZE)

if len(images) == 0:
    raise ValueError("No images loaded! Please check your ROOT_DIR path and folder structure.")


from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
labels_encoded = le.fit_transform(labels)
labels_categorical = to_categorical(labels_encoded)


X_train, X_test, y_train, y_test = train_test_split(
    images, labels_categorical, test_size=0.2, random_state=RANDOM_STATE, stratify=labels_encoded
)

X_train = X_train.reshape(-1, IMAGE_SIZE, IMAGE_SIZE, 1)
X_test = X_test.reshape(-1, IMAGE_SIZE, IMAGE_SIZE, 1)

print(f"Training samples: {X_train.shape[0]}, Testing samples: {X_test.shape[0]}")

model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(IMAGE_SIZE, IMAGE_SIZE, 1)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(len(np.unique(labels_encoded)), activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

print("\n--- Training Model ---")
history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=1
)


print("\n--- Evaluating Model ---")
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Test Accuracy: {acc*100:.2f}%")


y_pred = np.argmax(model.predict(X_test), axis=1)
y_true = np.argmax(y_test, axis=1)

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=le.classes_))


model.save("hand_gesture_model.h5")
print("Model saved as 'hand_gesture_model.h5'")
