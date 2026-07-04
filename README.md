# Explainable Network Intrusion Detection System (x-NIDS)

An end-to-end Machine Learning powered Network Intrusion Detection System (NIDS) built with **Python**, **Scikit-learn**, **SHAP (Shapley Additive exPlanations)**, and **Streamlit**.

This system classifies network flows as **Normal** or **Attack** and provides transparent, plain-English explanations showing *why* each decision was made.

---

## 🌟 Why Explainability Matters in IDS

Traditional Machine Learning models are "black boxes" — they output an alert (e.g., "Attack, 99% probability") but do not explain *which* packet characteristics triggered it. In cybersecurity operations:
1. **Alert Fatigue**: Security Analysts ignore alerts if they cannot quickly verify the root cause.
2. **False Positives**: Understanding *why* a normal connection was flagged as an attack allows network engineers to refine rules and trust predictions.
3. **Triaging Speed**: Knowing that a flow was flagged due to "100% SYN error rate on source port" immediately points analysts to a SYN flood attack vector, speeding up remediation.

This project implements **SHAP TreeExplainer** to calculate localized feature importance, highlighting the specific network features driving individual intrusion alerts.

---

## 📁 Project Structure

```
explainable-nids/
├── data/
│   ├── KDDTrain+.txt        # Dataset files (cached or auto-generated fallback)
│   └── KDDTest+.txt
├── src/
│   ├── data_loader.py       # loads, cleans, encodes, and scales dataset
│   ├── train_model.py       # trains RandomForestClassifier & saves metrics
│   ├── explain.py           # calculates SHAP values and translates to English
│   └── utils.py             # defines schema and human-readable feature descriptions
├── app.py                   # Streamlit dashboard interface
├── models/                  # trained pickles (model, preprocessors, metrics)
├── requirements.txt         # dependency list
├── sample_data/
│   └── sample_flows.csv     # representative flows for UI upload demo
└── README.md                # this file
```

---

## 🚀 Setup & Installation

### 1. Prerequisites
Make sure you have **Python 3.10+** (tested on Python 3.14.0) installed.

### 2. Create a Virtual Environment (Optional but Recommended)
```bash
python -m venv venv
venv\Scripts\activate       # On Windows
source venv/bin/activate    # On macOS/Linux
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🛠️ Usage Instructions

### Step 1: Preprocess Data & Train the Model
Run the training script to ingest the dataset (will auto-download NSL-KDD or generate high-fidelity synthetic fallback datasets if download endpoints are offline), train the Random Forest Classifier, and save the binary classifiers/scalers:

```bash
python src/train_model.py
```

Upon successful execution, you will see a detailed classification report, confusion matrix, and category isolation rates. All outputs are serialized to `models/`.

### Step 2: Launch the Streamlit Dashboard
Run the following command to deploy the interactive dashboard locally:

```bash
streamlit run app.py
```

Open the URL (typically `http://localhost:8501`) in your browser to interact with the dashboard.

---

## 🖥️ Dashboard Features

### 1. Flow Analyzer Tab
- **Sidebar Data Ingestion**: Load the bundled representative flow CSV or upload custom flow logs.
- **Dynamic Verdict Badges**: View predicted labels (🚨 Attack vs ✅ Normal) along with confidence metrics.
- **SHAP Feature Importance Plot**: View a horizontal bar chart displaying exactly how much each feature contributed towards the attack verdict (red) or normal classification (blue).
- **Plain-English Explanations**: Review human-readable summary statements translating mathematical SHAP parameters into network diagnostic summaries.

### 2. Global Explanations Tab
- View a chart representing the global importance of network features across the entire test set.
- Provides insights into what characteristics (e.g., Login Status, SYN error rates) the model relies on overall.

---

## 📸 Screenshots

*(Placeholder for dashboard screenshot)*

![x-NIDS Dashboard Mockup](https://raw.githubusercontent.com/streamlit/streamlit/develop/assets/streamlit-logo-primary-colormark-darktext.png)

---

## ⚠️ Dataset Limitations

This project utilizes the **NSL-KDD** dataset (an updated, cleaned version of KDD Cup 99). Note the following limitations for production deployment:
- **Dated Traffic**: The dataset is derived from 1999 traffic. It lacks modern protocol representations (e.g., HTTP/2, HTTP/3, IPv6, modern VPN/Tor encapsulation).
- **Modern Attacks**: It does not contain modern attack patterns (such as advanced ransomware distribution, script-based botnets, or serverless API attacks).
- **Network Architecture**: Modern architectures (cloud containers, Kubernetes microservices) reflect different traffic distributions than the raw host-level statistics in NSL-KDD.
- *Recommendation*: For deployment on modern enterprise networks, retrain the pipelines on updated datasets like **CICIDS2017** or **CSE-CIC-IDS2018**.
