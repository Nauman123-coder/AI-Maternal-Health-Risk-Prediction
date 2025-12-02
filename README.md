# 🤰 AI-Based Maternal Health Risk Predictor

## 🌟 Overview

This project develops and compares two machine learning models—a **Random Forest Classifier** and a **Dense Neural Network (DNN)**—to predict the risk level of pregnant patients based on critical physiological and health parameters. The goal is to provide a robust, interpretable decision support system for timely clinical intervention.

The target variable, `RiskLevel`, is treated as a binary classification problem: **1 = High Risk** (including 'high risk' and 'mid risk') and **0 = Low Risk**.

---

## 💡 Motivation: The Need for AI in Maternal Care

Maternal and neonatal health outcomes are critically dependent on timely risk identification. Traditional methods can be subjective or rely on infrequent testing. An AI model, trained on key clinical indicators, provides a non-invasive, instant, and objective risk assessment tool.

This system is designed to act as a **triage tool**, rapidly identifying patients who require immediate attention to prevent severe complications like pre-eclampsia or gestational diabetes, thereby improving patient safety and optimizing the use of clinical resources.

---

## 🗃️ Dataset

The project utilizes the **Maternal Health Risk Dataset**, which contains various health metrics for pregnant patients.

### Features:
The models are trained on 6 features:
* **Age:** Patient's age (years)
* **SystolicBP, DiastolicBP:** Blood pressure readings (mmHg)
* **BS:** Blood Sugar (mmol/L)
* **BodyTemp:** Body Temperature (°F)
* **HeartRate:** Heart Rate (bpm)

### Data Preprocessing & Cleaning:
Crucial steps were taken to ensure data quality and model robustness:
1.  **Duplicate Removal:** All duplicate entries were dropped.
2.  **PII Removal:** The `CitizenID` column was removed.
3.  **Missing Value Imputation:** Missing numerical feature values were imputed using the **median**.
4.  **Target Consistency (Critical Fix):** The `RiskLevel` column was standardized to lowercase (`.str.lower()`) to correct for case-sensitivity issues (`'HIGH risk'`) and missing values were handled using **mode imputation** before binary encoding.

---

## 🧠 Model Architectures & Performance

Two distinct model architectures were implemented and evaluated on an 80:20 stratified train-test split:

### 1. Random Forest Classifier
* Trained on **unscaled data**.
* Used for the final Gradio application due to its inherent feature importance capabilities.

### 2. Dense Neural Network (DNN)
* Trained on **StandardScaled** data.
* Architecture: `Input Layer` $\rightarrow$ `64 (ReLU)` $\rightarrow$ `32 (ReLU)` $\rightarrow$ `1 (Sigmoid)`
* Used a standard $\text{Sequential}$ model compiled with `binary_crossentropy` and $\text{Adam}$ optimizer.

### Performance Comparison (Focusing on High Risk/Class 1)

| Metric | Random Forest (RF) | Deep Neural Network (DNN) | Clinical Preference |
| :--- | :--- | :--- | :--- |
| **Accuracy (Overall)** | $0.94$ | $\mathbf{0.96}$ | DNN |
| **Precision (High Risk)** | $0.90$ | $\mathbf{0.96}$ | DNN |
| **Recall (High Risk)** | $\mathbf{0.96}$ | $0.94$ | RF (for safety) |
| **F1-score (High Risk)** | $0.93$ | $\mathbf{0.95}$ | DNN |

---

## 🏆 Conclusion & Best Model Selection

The **Deep Neural Network** model is selected as the superior overall predictor for deployment:
![Bar Chart comparing RF and DNN performance](model_performance_comparison_bar_chart.png)
* **Overall Strength:** The DNN achieves a higher **Overall Accuracy ($0.96$)** and a better combined **F1-score ($0.95$)** for the critical High Risk class.
* **Trustworthiness (Precision):** The DNN's high **Precision ($0.96$)** means that when it predicts a high risk, the clinician can trust that assessment ($96\%$ of the time), minimizing unnecessary anxiety and interventions.
* **Trade-off:** While the RF has a slightly better **Recall ($0.96$)** (minimizing missed high-risk cases), the DNN's performance is highly competitive and its robust Precision and Accuracy are crucial for system reliability.

### Feature Importance (Random Forest)
The model identified the most influential features globally:
1.  **SystolicBP**
2.  **HeartRate**
3.  **BS** (Blood Sugar)

```bash
pip install joblib pandas scikit-learn tensorflow matplotlib gradio
