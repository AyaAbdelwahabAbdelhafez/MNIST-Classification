# 🧠 MNIST Digit Classification

A simple deep learning project for **handwritten digit recognition** using the [MNIST dataset](http://yann.lecun.com/exdb/mnist/).  
We compare different models (Dense, Dropout,  CNN + Dropout) to see how architecture and regularization affect performance.

---

## 📌 Project Structure
- `MNIST.ipynb` → Jupyter Notebook with training, evaluation, and plots.
- `model.py` → Python script to train models directly.
- `requirements.txt` → Dependencies needed to run the project.
- `README.md` → Project documentation.

---

## 🚀 Models
We trained and compared the following models:
1. **Dense (baseline)**
2. **Dense + Dropout**
3. **CNN + Dropout**

---

## 📊 Results

| Model            | Validation Accuracy | Validation Loss |
|------------------|---------------------|-----------------|
| Dense            | 97.78%              |  0.0791          |
| Dense + Dropout  | 98.2%               | 0.0605          |
| CNN + Dropout    | 99.2%               | 0.021           |

✅ Best model: **CNN + Dropout**

---

## 🔧 Installation
Clone the repo:
```bash
git clone https://github.com/USERNAME/MNIST-Digit-Classification.git
cd MNIST-Digit-Classification
