# 🛠️ Predictive Maintenance System (RUL + Anomaly Detection)

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/sklearn-latest-orange.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Status](https://img.shields.io/badge/status-active-success.svg)

An end-to-end industrial health monitoring system for aircraft engines using the **NASA CMAPSS (FD001)** dataset. This project integrates regression for life expectancy and unsupervised learning for real-time anomaly flagging.

---

## 📖 Table of Contents
* [Overview](#-overview)
* [Problem Statement](#-problem-statement)
* [Key Features](#-key-features)
* [System Architecture](#-system-architecture)
* [Dataset](#-dataset)
* [Model Performance](#-model-performance)
* [Project Structure](#-project-structure)
* [Tech Stack](#-tech-stack)
* [How to Run](#-how-to-run)

---

## 🔎 Overview
This system predicts the **Remaining Useful Life (RUL)** of turbofan engines and detects deviations in sensor behavior before they lead to catastrophic failure. By combining a **Random Forest Regressor** with an **Isolation Forest**, the system generates a unified **Risk Score** to assist maintenance engineers in decision-making.

---

## 🚨 Problem Statement
Unexpected industrial equipment failure leads to:
* **High Operational Costs:** Unplanned repairs are 3-5x more expensive than scheduled ones.
* **Safety Risks:** Critical component failure in aviation can be life-threatening.
* **Downtime:** Revenue loss during inactive periods.

This project addresses these by providing **early warning signs** through automated failure alerts based on sensor degradation patterns.

---

## ✨ Key Features

### 1. RUL Prediction
* **Model:** Random Forest Regressor.
* **Logic:** Maps current sensor trends to historical failure patterns to predict cycles remaining.

### 2. Anomaly Detection
* **Model:** Isolation Forest.
* **Logic:** Detects "unseen" sensor combinations that indicate a unique or rapid failure mode.

### 3. Smart Alert System
Classification based on health thresholds:
* 🔴 **CRITICAL:** RUL < 30 cycles.
* 🟠 **HIGH RISK:** High anomaly score + low RUL.
* 🟡 **WARNING:** Statistical anomaly detected.
* 🟢 **NORMAL:** Healthy operation.

---

## ⚙️ System Architecture
The pipeline transforms raw, noisy sensor data into high-level maintenance alerts:
1. **Feature Engineering:** Calculation of rolling means and standard deviations.
2. **Dual-Model Processing:** Parallel execution of Regression (RUL) and Outlier Detection (Anomaly).
3. **Risk Scoring:** Fusing both model outputs into a 0.0 - 1.0 risk scale.

---

## 📊 Dataset
**NASA CMAPSS Turbofan Engine Dataset (FD001)**
* **Inputs:** 21 sensor readings and 3 operational settings.
* **Nature:** Multi-variate time-series data.
* **Target:** Time-to-failure (Cycles).

---

## 📈 Model Performance
Based on the FD001 Test Set:
* **RMSE (Root Mean Squared Error):** ~37.10
* **MAE (Mean Absolute Error):** ~26.06

**Key Insight:** Feature Importance analysis reveals that **Sensor 11** and **Sensor 4** are the strongest predictors of engine wear.

---

## 📂 Project Structure

predictive_maintenance/
│
├── src/
│   ├── data_loader.py  # Data ingestion and cleaning
│   ├── features.py     # Rolling windows & feature scaling
│   ├── model.py        # RF and Isolation Forest definitions
│   └── train.py        # Model training and evaluation logic
│
├── main.py             # Main execution script
├── requirements.txt    # Dependency list
├── README.md           # Documentation
└── .gitignore          # Files to exclude from Git

---

## 🛠️ Tech Stack
* **Language:** Python 3.9+
* **Libraries:** Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn

---

## 🚀 How to Run

### 1. Clone the repository
git clone https://github.com/AlgorithmicDhruv/predictive-maintenance-system.git

cd predictive-maintenance-system.git 

### 2. Install Dependencies
pip install -r requirements.txt

### 3. Run the Pipeline
python main.py

---

## ⚖️ License
Distributed under the MIT License. See LICENSE for more information.