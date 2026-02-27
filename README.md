# Handwritten Digit Recognition System

This project is a complete end-to-end Machine Learning web application that recognizes handwritten digits (0-9) using a Convolutional Neural Network (CNN).

## Project Features
- **CNN Architecture**: Built with TensorFlow/Keras, utilizing Convolutional layers, MaxPooling, and Dropout for regularization.
- **Data Preprocessing**: Images are automatically converted to Grayscale, inverted, resized to 28x28, and normalized.
- **Interactive UI**: A Streamlit frontend allows users to upload their own handwritten digit images and receive instant predictions with confidence score distributions.
- **Performance Evaluation**: The training script automatically generates Accuracy/Loss graphs and a Confusion Matrix plot.

## Project Structure
```
dataset/                  # Placeholder for any raw datasets downloaded
model/                    # Contains the saved `.h5` model and evaluation plots
app.py                    # Streamlit responsive web application frontend
train.py                  # Script to build, train, evaluate, and save the CNN model
requirements.txt          # Python dependencies
README.md                 # Project documentation
```

## Getting Started

### 1. Install Dependencies
You will need Python installed on your system. Run the following command to install the necessary packages:
```bash
pip install -r requirements.txt
```

### 2. Train the Model
Before running the web app, you need to train the CNN and save the weights. 
```bash
python train.py
```
This script will download the MNIST dataset, train the CNN model for 10 epochs (achieving high accuracy), print out the classification report, save evaluation plots (e.g., `confusion_matrix.png`, `training_history.png`), and save the final model at `model/mnist_cnn_model.h5`.

### 3. Run the Web Interface
Once the model is saved, you can run the Streamlit application to interact with it:
```bash
streamlit run app.py
```
This will start a local web server (usually at `http://localhost:8501`) where you can upload an image of a handwritten digit to see the CNN's prediction.


## 🚀 Project Preview

<p align="center">
  <img width="1740" height="897" alt="Screenshot 2026-02-27 225232" src="https://github.com/user-attachments/assets/9867c597-5b43-4dfb-b052-89b74192e0c1" />

  
</p>


