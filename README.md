# 🎓 GCE A/L Z-Score What-If & Probabilistic Simulator

A Streamlit web application built on top of the **G.C.E. Advanced Level 2020 Sri Lanka** national exam dataset. It allows students, educators, and analysts to explore predicted Z-scores interactively, run probabilistic simulations, and understand model performance — all within a clean, browser-based interface.

---

## 🖥️ App Pages

| Page | Description |
|------|-------------|
| **Overview** | Dataset summary and national Z-score distribution histogram |
| **Regression Model** | Ridge Regression R² and MAE metrics with Actual vs Predicted scatter plot |
| **What-If Simulator** | Enter a student profile and instantly see the predicted Z-score |
| **Probabilistic Simulation** | Monte Carlo simulation with mean Z-score and probability of exceeding Z > 1.0 |
| **Assumptions & Limitations** | Transparent documentation of model assumptions and known limitations |

---

## ⚙️ How It Works

The app trains a **Ridge Regression** model on the cleaned GCE A/L dataset using the following features:

| Feature | Type | Description |
|---------|------|-------------|
| `stream` | Categorical | Academic stream (e.g., Physical Science, Arts, Commerce) |
| `gender` | Categorical | Student gender |
| `syllabus` | Categorical | New vs Old syllabus |
| `sub1_r` | Ordinal (encoded) | Subject 1 grade (A=4, B=3, C=2, S=1, F=0) |
| `sub2_r` | Ordinal (encoded) | Subject 2 grade |
| `sub3_r` | Ordinal (encoded) | Subject 3 grade |

**Target variable:** Continuous Z-score (`Zscore`)

The preprocessing pipeline applies:
- `StandardScaler` on numeric grade features
- `OneHotEncoder` (drop first) on categorical features
- `SimpleImputer` (median / most frequent) for missing values

---

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| R² Score | ~0.922 |
| Mean Absolute Error | ~0.164 |

---

## 🎲 Probabilistic Simulation

The simulator adds Gaussian noise — calibrated from the model's **residual standard deviation** on the test set — to the predicted Z-score across N simulations (configurable from 100 to 5,000):

```
simulated_z = predicted_z + N(0, residual_std)
```

This yields:
- A **distribution of possible Z-scores** for the given profile
- The **probability** that the student's Z-score exceeds **1.0** (a common competitive threshold for university admission)

---

## 🚀 Running the App

### Prerequisites

- Python 3.8 or higher
- Internet connection (dataset loaded from Google Drive)

### Installation

```bash
git clone https://github.com/shenuriperera/student_performance_gce_al.git
cd student_performance_gce_al
pip install -r requirements.txt
```

### Launch

```bash
streamlit run individual.py
```

The app will open at `http://localhost:8501` in your browser.

---

## 📦 Dependencies

```
pandas
numpy
streamlit
matplotlib
seaborn
scikit-learn
```

Install all at once:

```bash
pip install pandas numpy streamlit matplotlib seaborn scikit-learn
```

---

## 📂 Related Files

| File | Description |
|------|-------------|
| `individual.py` | Streamlit app (this file) |
| `data/cleaned_data.csv` | Cleaned dataset used for training |
| `notebooks_and_scripts/al_student_performance_analysis.ipynb` | Full EDA, statistical analysis, and ML model comparison notebook |
| `reports/student_performance_report.pdf` | Detailed written project report |

---

## ⚠️ Assumptions & Limitations

- The model assumes a stable relationship between subject grades and Z-scores based on 2020 data.
- Probabilistic simulations assume residuals are normally distributed.
- External factors (exam stress, marking variation, syllabus changes) are not modelled.
- University cutoff Z-scores vary yearly and are **not** incorporated into predictions.

> This application is intended as a **decision-support tool** and should not be used as a definitive predictor of examination outcomes.

---

## 📄 Dataset

**G.C.E. A/L Exam 2020 — Sri Lanka**  
Source: [Kaggle](https://www.kaggle.com/datasets/sasikaamarasinghe/student-performance-gce-al-exam-2020-sri-lanka)

---

## 👩‍💻 Author

**Shenuri Perera**  
GitHub: [shenuriperera](https://github.com/shenuriperera)
