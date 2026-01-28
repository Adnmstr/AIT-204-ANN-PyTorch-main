# 20 Newsgroups Text Classification with ANN (PyTorch + Streamlit)

## Overview

This project implements an **Artificial Neural Network (ANN)** to classify text documents into predefined categories using the **20 Newsgroups dataset**. The model is trained using **TF-IDF features** and a **feed-forward neural network with two hidden layers**, then deployed as an interactive **Streamlit web application** for inference and evaluation visualization.

The system follows a realistic machine-learning workflow:

1. **Offline training and evaluation**
2. **Exporting trained artifacts**
3. **Online inference and visualization via Streamlit**

---

## Objective

The objective of this project is to:

* Build and train an ANN with **at least two hidden layers**
* Classify text documents into one of 20 categories
* Evaluate the model using **accuracy, precision, recall, F1-score**, and a **confusion matrix**
* Deploy the trained model in a Streamlit web app

---

## Dataset

* **20 Newsgroups Dataset**
* ~20,000 documents across 20 topic categories
* Loaded using `sklearn.datasets.fetch_20newsgroups`
* Headers, footers, and quoted text are removed for cleaner classification

Reference:
[https://scikit-learn.org/0.19/datasets/twenty_newsgroups.html](https://scikit-learn.org/0.19/datasets/twenty_newsgroups.html)

---

## Model Architecture

The ANN is implemented in PyTorch and uses the following architecture:

* **Input layer:** TF-IDF feature vector (5,000 features)
* **Hidden Layer 1:** 512 neurons, ReLU activation, Dropout (0.3)
* **Hidden Layer 2:** 256 neurons, ReLU activation, Dropout (0.3)
* **Output Layer:** 20 neurons (one per class), Softmax applied during inference

This design satisfies the assignment requirement of **at least two hidden layers** while maintaining good generalization performance.

---

## Project Structure

```
AIT-204-ANN-PyTorch-main/
│
├── text_classification_20newsgroups_pytorch_skeleton.py
│   └─ Educational skeleton used to demonstrate ANN construction concepts
│
├── convert-to-streamlit-app/
│   ├── train_export.py        # Trains, evaluates, and exports the ANN
│   ├── streamlit_app.py       # Streamlit web application (inference + metrics)
│   ├── requirements.txt       # Python dependencies
│   └── README.md              # This file
│
├── model_state_dict.pt        # Trained PyTorch model weights
├── vectorizer.pkl             # Fitted TF-IDF vectorizer
├── label_names.json           # Class label names
└── confusion_matrix.png       # Confusion matrix visualization
```

---

## Training and Evaluation

### Training

Training is performed using `train_export.py`:

* Loss function: **CrossEntropyLoss**
* Optimizer: **Adam**
* Training is performed for a fixed number of epochs
* Backpropagation is used to update weights

### Evaluation Metrics

After training, the model is evaluated on a held-out test set using:

* **Accuracy**
* **Precision (macro and weighted)**
* **Recall (macro and weighted)**
* **F1-score (macro and weighted)**
* **Confusion Matrix** (visualized with a seaborn heatmap)

All evaluation results are printed to the console and exported for use in the Streamlit app.

---

## Streamlit Application

The Streamlit app provides:

* A text input box to classify new documents
* Predicted category and top-k class probabilities
* A metrics dashboard displaying:

  * Accuracy
  * Precision, Recall, and F1-score
  * Classification report
  * Confusion matrix heatmap with annotated counts

The app **does not retrain the model**. It loads pre-trained artifacts for fast inference.

---

## How to Run the Project

### 1. Install Dependencies

```bash
pip install torch scikit-learn matplotlib seaborn streamlit
```

### 2. Train and Export the Model

Run this once:

```bash
python train_export.py
```

This will generate:

* `model_state_dict.pt`
* `vectorizer.pkl`
* `label_names.json`
* `confusion_matrix.png`

### 3. Launch the Streamlit App

```bash
streamlit run streamlit_app.py
```

---

## Notes

* Training is separated from deployment to reflect real-world ML systems.
* Streamlit loads artifacts once at startup for efficiency.
* The confusion matrix includes numeric annotations to improve interpretability.
* The architecture in `streamlit_app.py` must match the training architecture exactly.

---

## Conclusion

This project demonstrates the full lifecycle of a text classification system:

* Feature extraction with TF-IDF
* ANN training with multiple hidden layers
* Quantitative evaluation using standard metrics
* Deployment as an interactive web application

The design emphasizes clarity, reproducibility, and alignment with machine-learning best practices.

---

If you want, I can also:

* tighten this to a **1-page academic README**
* add a **“Results & Discussion”** section
* or tailor it exactly to your professor’s rubric language
