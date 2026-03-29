# Handwritten Digit Recognition

A multi-model approach to recognising handwritten digits (0–9) using the MNIST dataset. Three models are implemented and compared: CNN, SVM, and KNN.

## About

The MNIST dataset is a standard benchmark for image classification. This project trains and compares three different models on the same data, and includes a separate inference notebook for predicting digits from custom images.

## Dataset

- MNIST — 70,000 grayscale images (28×28 pixels)
- 60,000 training + 10,000 test images
- 10 classes: digits 0 to 9
- Loaded directly from `tensorflow.keras.datasets`

## Models and Results

| Model | Training samples | Test accuracy |
|---|---|---|
| CNN | 60,000 | **99.27%** |
| SVM (RBF kernel) | 10,000 | 95.94% |
| KNN (k=3) | 10,000 | 94.63% |

CNN is the recommended model. SVM and KNN were limited to 10,000 training samples due to memory/speed constraints — their accuracy would be higher with the full dataset.

## CNN Architecture

- Conv2D(32, 3×3, ReLU) → MaxPooling → Dropout(0.25)
- Conv2D(64, 3×3, ReLU) → MaxPooling → Dropout(0.25)
- Flatten → Dense(128, ReLU) → Dropout(0.5)
- Dense(10, Softmax)
- Optimizer: Adam | Loss: categorical crossentropy | Epochs: 10 | Batch: 64

Total parameters: 225,034

## Notebooks

- `Handwritten_Digits.ipynb` — main notebook: EDA, CNN, SVM, KNN
- `CNN.ipynb` — standalone CNN training
- `Classification.ipynb` — inference on custom images using saved models

## Saved Models

- `cnn_model.h5` — trained CNN model
- `svm_model.pkl` — trained SVM model (saved via joblib)

## Tech Stack

- Python, TensorFlow/Keras, scikit-learn, NumPy, Matplotlib, seaborn, Pillow, joblib

## Setup

```bash
git clone https://github.com/<your-username>/handwritten-digit-recognition.git
cd handwritten-digit-recognition
pip install tensorflow scikit-learn numpy matplotlib seaborn pillow joblib
```

## Run

**Train models:**

Open `Handwritten_Digits.ipynb` and run all cells. MNIST downloads automatically on first run.

**Predict on a custom image:**

Open `Classification.ipynb`. Update the image path and run:

```python
image_path = r"path/to/your/image.png"
```

The notebook loads the saved CNN and SVM models and prints the predicted digit.

## Project Structure

```
handwritten-digit-recognition/
├── Handwritten_Digits.ipynb  # Main notebook
├── CNN.ipynb                 # CNN training only
├── Classification.ipynb      # Inference on custom images
├── cnn_model.h5              # Saved CNN model
├── svm_model.pkl             # Saved SVM model
└── README.md
```

## Author

K Manoj
