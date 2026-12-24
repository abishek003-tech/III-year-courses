# 🎓 EduPredict AI — Student Performance Prediction System

> **Understand Performance. Predict Potential.**

An AI/ML-powered web application that predicts student final exam scores using machine learning. Built with Python, Scikit-learn, and Streamlit.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40-red)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.5-orange)

---

## 📋 Table of Contents

- [Features](#-features)
- [Screenshots](#-screenshots)
- [Technology Stack](#-technology-stack)
- [Project Structure](#-project-structure)
- [Setup & Installation](#-setup--installation)
- [Usage](#-usage)
- [ML Pipeline](#-ml-pipeline)
- [Test Cases](#-test-cases)
- [Viva Questions](#-viva-questions)
- [Disclaimer](#-disclaimer)

---

## ✨ Features

- **Score Prediction** — Predict final exam scores from 7 academic/lifestyle inputs
- **Three ML Models** — Linear Regression, Decision Tree, Random Forest compared
- **Interactive Dashboard** — Summary cards, scatter plots, correlation heatmap, model comparison
- **Model Insights** — Actual vs predicted, residual analysis, feature importance, permutation importance
- **Dataset Explorer** — Filter, search, and download the student dataset
- **Premium UI** — Dark navy glassmorphism theme with gradient accents and smooth animations
- **Downloadable Reports** — Export prediction results as CSV or text
- **Sample Profiles** — Quick-load five pre-built student profiles for testing

---

## 🛠 Technology Stack

| Component | Technology |
|-----------|-----------|
| Backend & ML | Python 3.10+ |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| EDA Visualization | Matplotlib, Seaborn |
| Interactive Charts | Plotly |
| Web Framework | Streamlit |
| Model Persistence | Joblib |
| Styling | Custom CSS (glassmorphism dark theme) |

---

## 📁 Project Structure

```
EduPredict-AI/
├── app.py                  # Main Streamlit application (5 pages)
├── train_model.py          # ML training pipeline
├── requirements.txt        # Python dependencies
├── README.md               # This file
├── data/
│   └── student_performance.csv   # Generated synthetic dataset
├── models/
│   ├── best_model.joblib         # Best trained model
│   ├── all_models.joblib         # All three models
│   ├── scaler.joblib             # Fitted StandardScaler
│   └── evaluation_results.json   # Metrics, predictions, importances
├── src/
│   ├── __init__.py
│   ├── data_generator.py   # Synthetic dataset generator
│   ├── preprocessing.py    # Data loading, validation, scaling
│   ├── evaluation.py       # Model evaluation & comparison
│   └── prediction.py       # Prediction, validation, formatting
└── assets/
    └── custom.css           # Premium dark theme stylesheet
```

---

## 🚀 Setup & Installation

### Prerequisites
- Python 3.10 or later
- pip (Python package manager)
- VS Code (recommended)

### Step-by-Step

**1. Open a terminal in the project folder:**
```bash
cd EduPredict-AI
```

**2. (Optional) Create a virtual environment:**
```bash
python -m venv venv

# Windows:
venv\Scripts\activate

# macOS/Linux:
source venv/bin/activate
```

**3. Install dependencies:**
```bash
pip install -r requirements.txt
```

**4. Generate dataset and train models:**
```bash
python train_model.py
```
This will:
- Generate 500 synthetic student records → `data/student_performance.csv`
- Train Linear Regression, Decision Tree, and Random Forest
- Evaluate all models and save the best one
- Save artifacts to the `models/` folder

**5. Launch the application:**
```bash
streamlit run app.py
```
The app will open in your browser at `http://localhost:8501`.

### Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` again |
| `FileNotFoundError: model not found` | Run `python train_model.py` first |
| Streamlit not opening | Try `python -m streamlit run app.py` |
| Port 8501 in use | Run `streamlit run app.py --server.port 8502` |
| Permission error on Windows | Run terminal as Administrator |

---

## 📖 Usage

### Pages

1. **📊 Dashboard** — Overview with summary cards, score distributions, scatter plots, correlation heatmap, and model comparison chart
2. **🎯 Predict Score** — Enter student data and get a predicted score with gauge visualization, performance band, and downloadable report
3. **🔬 Model Insights** — Compare models, view actual vs predicted plots, residual analysis, feature importance (model-specific + permutation)
4. **📋 Dataset Explorer** — Browse, filter by score/attendance, search by student ID, and download the dataset
5. **ℹ️ About Project** — Problem statement, objectives, technology stack, workflow diagram, limitations, and disclaimer

### Making a Prediction

1. Navigate to **Predict Score**
2. Adjust the sliders and inputs (or click **Load Sample Student**)
3. Click **Predict Score**
4. View the predicted score gauge, performance band, and input summary
5. Download the report as text or CSV

---

## 🤖 ML Pipeline

### Input Features

| Feature | Range | Description |
|---------|-------|-------------|
| Study Hours/Day | 0–16 | Average daily study hours |
| Attendance (%) | 0–100 | Class attendance percentage |
| Internal Marks | 0–100 | Internal assessment score |
| Previous Score | 0–100 | Previous exam score |
| Assignment Score | 0–100 | Assignment marks |
| Class Participation | 0–10 | Participation rating |
| Sleep Hours/Day | 0–24 | Average daily sleep hours |

### Target
- **Final Score** (0–100)

### Models
1. **Linear Regression** — Baseline linear model
2. **Decision Tree Regressor** — Non-linear tree-based model (max_depth=10)
3. **Random Forest Regressor** — Ensemble of 100 trees (max_depth=12)

### Evaluation Metrics
- MAE (Mean Absolute Error)
- MSE (Mean Squared Error)
- RMSE (Root Mean Squared Error)
- R² Score (Coefficient of Determination)

### Pipeline Steps
1. Generate synthetic data with controlled linear correlations + Gaussian noise
2. Validate dataset (missing values, ranges, duplicates)
3. Split data 80/20 (train/test) with fixed random seed
4. Fit StandardScaler on training data only
5. Train all three models on scaled training data
6. Evaluate on scaled test data
7. Compute permutation importance on test set
8. Save best model, all models, scaler, and evaluation results

---

## 🧪 Test Cases

| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 1 | Dataset generation | Run `python -c "from src.data_generator import generate_student_dataset; df = generate_student_dataset(500); print(len(df))"` | Prints 500 (or close, after dedup) |
| 2 | Model training | Run `python train_model.py` | Prints metrics, saves files to `models/` |
| 3 | Model file loading | Check `models/` folder for `.joblib` files | Files exist: best_model.joblib, scaler.joblib, all_models.joblib |
| 4 | High performer prediction | Enter: Study=8, Attendance=95, Internal=90, Previous=88, Assignment=92, Participation=9, Sleep=7.5 | Score ≥ 80, band = "Excellent" |
| 5 | Low performer prediction | Enter: Study=1, Attendance=40, Internal=30, Previous=25, Assignment=35, Participation=2, Sleep=4 | Score ≤ 50, band = "Needs Support" |
| 6 | Input validation | Enter negative study hours via code | Error message displayed |
| 7 | Charts render | Open Dashboard page | All 6 charts render with real data |
| 8 | Dataset CSV download | Go to Dataset Explorer, click Download | CSV file downloads with correct data |
| 9 | Prediction report download | Make prediction, click Download Report | Text file downloads with correct values |
| 10 | Page navigation | Click each sidebar option | All 5 pages load without errors |

> **Note:** Tests 4–10 require running the Streamlit app. Verify these manually.

---

## 📝 Viva Questions & Answers

**1. What is the objective of this project?**
To predict student final exam scores using machine learning based on academic and lifestyle factors, and to display the results through an interactive web application.

**2. Why did you choose Linear Regression as the baseline model?**
Linear Regression is simple, interpretable, and fast. It works well when the relationship between features and target is approximately linear. It served as our baseline to compare against more complex models.

**3. What is the difference between MAE and RMSE?**
MAE is the average of absolute errors — it treats all errors equally. RMSE is the square root of the average squared errors — it penalizes larger errors more heavily. RMSE is always ≥ MAE.

**4. What is R² score and what does it tell us?**
R² (coefficient of determination) measures the proportion of variance in the target explained by the model. R²=1.0 means perfect prediction, R²=0 means the model is no better than predicting the mean.

**5. How do you prevent data leakage in this project?**
We fit the StandardScaler only on the training set and use `transform()` on the test set. We also split data before any preprocessing to ensure test data is never seen during training.

**6. What is the difference between feature importance in Random Forest and Linear Regression?**
Random Forest uses impurity-based importance (how much each feature reduces prediction variance across all trees). Linear Regression coefficients show the change in prediction per unit change in feature — they're not directly comparable to tree-based importance.

**7. What is permutation importance and why is it useful?**
Permutation importance measures how much the model's performance drops when a feature's values are randomly shuffled. It's model-agnostic, computed on the test set, and avoids the bias of impurity-based importance toward high-cardinality features.

**8. Why is the dataset synthetic? Does that affect the results?**
We used synthetic data because real student data requires ethical approvals and privacy considerations. Synthetic data lets us demonstrate the ML workflow, but the model's metrics don't reflect real-world predictive accuracy.

**9. What happens if the model predicts a score outside 0–100?**
The predicted value is clipped to [0, 100] for display. We clearly note that clipping is a display adjustment and does not improve the model's actual accuracy.

**10. How would you improve this project for real-world use?**
Use real (anonymized) student data with ethical approval, add more features (socioeconomic, psychological), implement SHAP for individual prediction explanations, add user authentication, and deploy to a cloud platform.

---

## ⚠️ Disclaimer

This application provides **estimated scores** generated by machine learning models trained on **synthetic data**. It should **not** be used as the sole basis for academic decisions, student evaluations, or institutional policies.

- Performance bands are illustrative categories, not official academic classifications.
- Observed feature correlations do not imply causal relationships.
- The model's predictions carry inherent uncertainty.
- This project is designed for educational and demonstration purposes.

---

## 📄 License

This project is created for academic purposes as a college mini-project.

---

<div align="center">
  <strong>EduPredict AI</strong> · Understand Performance. Predict Potential.<br>
  Built with Machine Learning · Streamlit + Scikit-learn
</div>
