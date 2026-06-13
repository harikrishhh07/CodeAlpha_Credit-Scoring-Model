# 🏦 Credit Scoring Model

## 📌 Overview
This project builds a **Credit Scoring Model** that predicts an individual's creditworthiness based on financial data.  
It applies **classification algorithms** (Logistic Regression, Decision Tree, Random Forest) and evaluates them with standard metrics.

---

## 🚀 Features
- Data preprocessing (handling missing values, encoding categorical variables, scaling).
- Multiple ML models trained & compared.
- Evaluation using Accuracy, Precision, Recall, F1-Score, ROC-AUC.
- Modular, production-ready pipeline.
- Results displayed in a performance summary table.

---

## 📂 Project Structure
credit_scoring_model/
│── data/ # Dataset (credit_data.csv)
│── notebooks/ # Jupyter notebook for EDA
│── src/ # Source code
│ ├── data_loader.py # Load dataset
│ ├── preprocessing.py # Data preprocessing
│ ├── model.py # ML models
│ ├── evaluate.py # Evaluation metrics
│ ├── utils.py # Helper functions
│── main.py # Run the full pipeline
│── requirements.txt # Dependencies
│── README.md # Project documentation


---

## ⚙️ Installation
git clone https://github.com/yourusername/credit_scoring_model.git
cd credit_scoring_model
python -m venv venv
venv\Scripts\activate   # (Windows)
source venv/bin/activate # (Linux/Mac)
pip install -r requirements.txt
▶️ Usage

Place dataset inside data/credit_data.csv.

Run:python main.py

---

📊 Example Output
===== CREDIT SCORING MODEL PIPELINE =====
Dataset Loaded: (1000, 10)
[INFO] Target column 'default' not found. Creating synthetic target...
Data Preprocessed.
Models Trained.

===== Model Performance Summary =====



              Model  Accuracy  Precision   Recall  F1-Score  ROC-AUC
Logistic Regression  0.952381       0.96 0.857143  0.905660 0.994434
      Decision Tree  1.000000       1.00 1.000000  1.000000 1.000000
      Random Forest  0.990476       1.00 0.964286  0.981818 1.000000


📚 Dataset

German Credit dataset (modified).
Synthetic target column added for training (Risk: High if Credit Amount > 4000, else Low).

🛠️ Technologies

Python, Pandas, NumPy
Scikit-learn
Matplotlib, Seaborn (optional for plots)

---

📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

Copyright © 2026 Harikrishna

