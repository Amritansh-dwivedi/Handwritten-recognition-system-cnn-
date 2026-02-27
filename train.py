import os
import json
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def load_and_preprocess_data():
    """Loads the EMNIST 'byclass' dataset using tensorflow-datasets."""
    print("Loading EMNIST 'byclass' dataset via tfds...")
    # Load dataset as numpy arrays
    dataset, info = tfds.load('emnist/byclass', split=['train', 'test'], batch_size=-1, as_supervised=True, with_info=True)
    
    train_data, test_data = tfds.as_numpy(dataset)
    x_train, y_train = train_data[0], train_data[1]
    x_test, y_test = test_data[0], test_data[1]
    
    # EMNIST via tfds is also transposed, we need to transpose (rotate/flip)
    print("Transposing images...")
    # Rotate 90 degrees and flip
    x_train = np.array([np.fliplr(np.rot90(img, axes=(1,0))) for img in x_train])
    x_test = np.array([np.fliplr(np.rot90(img, axes=(1,0))) for img in x_test])
    
    # Ensure shape is (28, 28, 1)
    if len(x_train.shape) == 3:
        x_train = np.expand_dims(x_train, axis=-1)
        x_test = np.expand_dims(x_test, axis=-1)
        
    # Normalize pixel values
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    
    # One-hot encode the labels (62 total classes)
    num_classes = 62
    y_train = to_categorical(y_train, num_classes)
    y_test = to_categorical(y_test, num_classes)
    
    print(f"Training data shape: {x_train.shape}")
    print(f"Testing data shape: {x_test.shape}")
    
    return (x_train, y_train), (x_test, y_test)

def build_cnn_model(num_classes=62):
    """Defines and compiles the CNN architecture for 62 classes."""
    model = Sequential([
        # First Convolutional Block
        Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=(28, 28, 1)),
        MaxPooling2D(pool_size=(2, 2)),
        
        # Second Convolutional Block
        Conv2D(64, kernel_size=(3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        Dropout(0.25),
        
        # Fully Connected Classifier
        Flatten(),
        Dense(256, activation='relu'), # Increased capacity for more classes
        Dropout(0.5),
        
        # Output layer with 62 units
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    print("\nModel Architecture:")
    model.summary()
    
    return model

def plot_training_history(history):
    """Plots and saves the training and validation accuracy and loss graphs."""
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('model/emnist_training_history.png')
    print("Saved training history plot to model/emnist_training_history.png")
    plt.close()

def save_class_mapping():
    """Saves the EMNIST byclass mapping to a JSON file for the frontend to use."""
    # EMNIST byclass mapping:
    # 0-9: digits
    # 10-35: uppercase letters (A-Z)
    # 36-61: lowercase letters (a-z)
    mapping = {}
    
    # Digits
    for i in range(10):
        mapping[i] = str(i)
        
    # Uppercase
    for i in range(26):
        mapping[i + 10] = chr(65 + i) # ASCII 65 is 'A'
        
    # Lowercase
    for i in range(26):
        mapping[i + 36] = chr(97 + i) # ASCII 97 is 'a'
        
    with open('model/emnist_mapping.json', 'w') as f:
        json.dump(mapping, f, indent=4)
    print("Saved EMNIST class mapping to model/emnist_mapping.json")

def main():
    os.makedirs('model', exist_ok=True)
    
    # Save the mapping immediately
    save_class_mapping()
    
    # Load & Preprocess
    (x_train, y_train), (x_test, y_test) = load_and_preprocess_data()
    
    # Build Model
    model = build_cnn_model(num_classes=62)
    
    # Train Model (Using 5 epochs for EMNIST as dataset is huge: ~700k images)
    print("\nStarting training...")
    history = model.fit(
        x_train, y_train,
        batch_size=256,
        epochs=5,
        validation_data=(x_test, y_test),
        verbose=1
    )
    
    # Save History
    plot_training_history(history)
    
    # Save Model
    model_path = 'model/emnist_cnn_model.h5'
    model.save(model_path)
    print(f"\nModel successfully saved to {model_path}")

if __name__ == '__main__':
    main()
