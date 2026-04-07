# 💳 Credit Card Fraud Detection using Logistic Regression

## 📌 Overview

This project builds a machine learning model to detect fraudulent credit card transactions using **Logistic Regression**.

The dataset contains anonymized transaction features and a binary target variable:

* `0` → Normal transaction
* `1` → Fraudulent transaction

---

## ⚙️ Features

* Data loading and preprocessing
* Train-test split
* Feature scaling using StandardScaler
* Logistic Regression model training
* Model evaluation using:

  * Accuracy
  * Confusion Matrix
  * Classification Report
* Data visualization using Seaborn

---

## 📊 Dataset

The dataset used is the **Credit Card Fraud Detection dataset**.

* Contains transactions made by European cardholders
* Highly imbalanced dataset
* Features: `V1` to `V28`, `Time`, `Amount`

🔗 Download from Kaggle:
https://www.kaggle.com/mlg-ulb/creditcardfraud

Place the dataset file as:

```
creditcard.csv
```

in the project root directory.

---

## 🛠️ Tech Stack

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn

---

## 🚀 Installation

```bash
git clone https://github.com/yourusername/credit-card-fraud-detection.git
cd credit-card-fraud-detection
pip install pandas numpy seaborn matplotlib scikit-learn
```

---

## ▶️ Usage

Run the Python script:

```bash
python fraud_detection.py
```

---

## 📈 Output

The script will display:

### 1. Transaction Distribution

* Count of normal vs fraudulent transactions

### 2. Model Performance

* Accuracy score
* Confusion matrix
* Precision, Recall, F1-score

### 3. Visualization

* Bar chart showing fraud vs normal transactions

---

## ⚠️ Note on Imbalanced Data

This dataset is highly imbalanced, meaning fraud cases are very rare compared to normal transactions.

For better performance, future improvements may include:

* SMOTE (oversampling)
* Undersampling
* Advanced models like Random Forest or XGBoost

---

## 🔮 Future Improvements

* Improve recall for fraud detection
* Use advanced ML models
* Deploy as a web app using Flask or FastAPI
* Real-time fraud detection system

---

## 🤝 Contributing

Contributions are welcome!
Feel free to fork this repo and submit a pull request.

---

