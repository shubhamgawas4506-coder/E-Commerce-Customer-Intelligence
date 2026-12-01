
# E-Commerce Customer Intelligence

### Customer Behaviour & Purchase Propensity Prediction Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=flat-square&logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-F7931E?style=flat-square)
![XGBoost](https://img.shields.io/badge/XGBoost-ML-orange?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-Application-FF4B4B?style=flat-square&logo=streamlit)
![DuckDB](https://img.shields.io/badge/DuckDB-Data%20Processing-FFF000?style=flat-square)
![Status](https://img.shields.io/badge/Status-Functional-success?style=flat-square)

## Overview

E-Commerce Customer Intelligence is an end-to-end machine learning system designed to analyze customer shopping behaviour, predict purchase propensity, and support data-driven sales and marketing decisions.

The system analyzes historical customer interactions, including product views, cart additions, previous purchases, shopping frequency, and recency, to estimate the likelihood of a customer making a purchase within the next 24 hours.

An interactive Streamlit application translates machine learning predictions into actionable business insights, enabling stakeholders to identify potential buyers, prioritize customers, and evaluate targeted engagement opportunities.

Developed as part of my Data Science Internship at **Genius AI and Software Solutions**.

---

## Business Objectives

- Understand historical customer shopping behaviour.
- Predict customer purchase likelihood within the next 24 hours.
- Identify and prioritize high-potential customers.
- Support targeted sales and marketing strategies.
- Improve customer targeting efficiency.
- Enable data-driven business decision-making.
- Demonstrate the potential application of machine learning in e-commerce platforms.

---

## Project Highlights

| Metric | Result |
|---|---:|
| Raw records processed | 43,726,512 |
| Raw dataset size | 3.19 GiB |
| Processed records | 42,616,954 |
| Storage reduction | 73.87% |
| ML prediction samples | 4,174,352 |
| Positive prediction samples | 37,297 |
| Engineered ML features | 11 |
| Initial models trained | 6 |
| Final optimized models | 2 |
| Held-out test samples | 646,824 |
| Historical targeting lift | Up to 12.97x |
| Prediction horizon | 24 hours |
| Observation window | 7 days |

---

## Application — E-Sales Intelligence

The Streamlit application provides a business-oriented interface for exploring customer purchase opportunities without requiring technical machine learning knowledge.

### 1. Sales Overview

- Automatic customer purchase probability estimation.
- Potential buyer identification.
- Customer priority distribution.
- Historical targeting effectiveness.
- Recommended sales engagement actions.

### 2. Customer Intelligence

- Customer ranking based on purchase probability.
- Customer prioritization into four segments.
- Searchable customer identifiers.
- Priority and classification filters.
- Downloadable customer targeting reports.

### 3. Individual Customer Prediction

- Automatic retrieval of historical customer behaviour.
- Product views, cart additions, and previous purchase activity.
- Individual purchase probability estimation.
- Customer priority and ranking.
- Recommended engagement actions.

### 4. Model Effectiveness

- Historical model performance evaluation.
- Machine learning versus random customer targeting.
- Purchase case identification and targeting lift.
- Transparent model evaluation metrics.

---

## Datasets

The project utilizes two publicly available historical e-commerce datasets.

| Dataset | Records | Description |
|---|---:|---|
| Cosmetics Shop | 20,692,840 | Customer shopping and purchase interactions |
| Retailrocket Events | 2,756,101 | Customer browsing, cart and transaction events |
| Retailrocket Item Properties | 20,275,902 | Historical product metadata |
| Retailrocket Category Tree | 1,669 | Product category hierarchy |
| **Total** | **43,726,512** | |

### Dataset Sources

- [E-Commerce Events History in Cosmetics Shop](https://www.kaggle.com/datasets/mkechinov/ecommerce-events-history-in-cosmetics-shop)
- [Retailrocket E-Commerce Dataset](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset)

The datasets are processed independently to preserve their respective customer identities, product identifiers, and behavioural patterns.

Raw datasets are excluded from the repository due to their size.

---

## System Architecture

```mermaid
flowchart TD
    A[Historical E-Commerce Datasets] --> B[Data Collection and Validation]
    B --> C[Data Cleaning and Preprocessing]
    C --> D[Exploratory Data Analysis]
    D --> E[Customer Behaviour Feature Engineering]
    E --> F[Chronological Data Splitting]
    F --> G[Machine Learning Model Training]
    G --> H[Model Evaluation and Optimization]
    H --> I[Probability Adjustment and Threshold Selection]
    I --> J[Final Model Artifacts]
    J --> K[Machine Learning Inference Engine]
    K --> L[Streamlit Application]
    L --> M[Customer Purchase Predictions]
    M --> N[Customer Ranking and Prioritization]
    N --> O[Business Decision Support]
```

---

## Machine Learning Lifecycle

The project follows a structured end-to-end machine learning workflow.

1. Problem Definition
2. Data Collection and Understanding
3. Data Cleaning and Preprocessing
4. Exploratory Data Analysis
5. Feature Engineering and Selection
6. Model Selection and Data Splitting
7. Model Training
8. Model Evaluation and Hyperparameter Tuning
9. Model Explainability
10. Model Inference and Prediction
11. Model Deployment
12. Model Monitoring and Maintenance
13. Business Insights and Conclusion

---

## Feature Engineering

Customer-level behavioural features are generated using a seven-day historical observation window.

| Feature | Description |
|---|---|
| Total Events | Total historical shopping interactions |
| Product Views | Number of product viewing events |
| Cart Additions | Number of cart addition events |
| Previous Purchases | Historical purchase events |
| Active Days | Number of active shopping days |
| Average Daily Products | Average distinct products explored per active day |
| Recency | Time since the most recent interaction |
| Cart-to-View Ratio | Relationship between cart additions and product views |
| Purchase Event Ratio | Historical purchase events relative to total interactions |
| Events per Active Day | Customer engagement frequency |
| Day of Week | Prediction-day temporal feature |

### Prediction Target

The system performs binary classification:

- **1 — Purchase:** Customer makes a purchase within the prediction window.
- **0 — No Purchase:** Customer does not make a purchase within the prediction window.

Only historical information available before the prediction cutoff is used for model inference.

---

## Machine Learning Models

Three classification algorithms were evaluated independently across both datasets.

- Logistic Regression
- Random Forest
- XGBoost

### Final Selected Models

| Dataset | Selected Model |
|---|---|
| Cosmetics Shop | Optimized Random Forest |
| Retailrocket | XGBoost |

### Optimization Techniques

- Chronological training, validation, and testing.
- Deterministic majority-class undersampling.
- Hyperparameter optimization.
- Class-prior probability adjustment.
- Calibration method evaluation.
- Decision threshold optimization.
- Independent held-out test evaluation.

---

## Model Performance

The final models were evaluated using unseen chronological test records with their original class distributions.

| Evaluation Metric | Cosmetics Shop | Retailrocket |
|---|---:|---:|
| Final Model | Random Forest | XGBoost |
| Test Samples | 421,475 | 225,349 |
| ROC-AUC | 86.91% | 89.05% |
| Average Precision | 9.33% | 25.23% |
| Baseline Average Precision | 1.25% | 0.13% |
| Accuracy | 96.51% | 99.87% |
| F1-Score | 15.62% | 36.48% |
| Precision@5% | 9.50% | 1.70% |
| Recall@5% | 38.04% | 64.86% |
| Targeting Lift@5% | 7.61x | 12.97x |

Average Precision and ranking-based metrics are emphasized because purchase prediction involves highly imbalanced customer behaviour data.

Accuracy alone is not considered sufficient evidence of model effectiveness.

---

## Business Impact

### Intelligent Customer Targeting

By selecting the highest-scoring 5% of historical customer-day records, the system identified:

- **38.04%** of actual purchasing cases in the Cosmetics Shop dataset.
- **64.86%** of actual purchasing cases in the Retailrocket dataset.

This represents historical targeting effectiveness of approximately **7.61x** and **12.97x** compared with random selection.

### Customer Prioritization

| Priority | Customer Group | Suggested Business Action |
|---|---|---|
| Very High | Top 5% | Personalized sales follow-up |
| High | Next 15% | Relevant product recommendations |
| Moderate | Next 30% | Low-cost customer nurturing |
| Low | Remaining 50% | Monitor future shopping activity |

Customer priority is determined by relative purchase probability rankings.

These results demonstrate potential targeting efficiency rather than guaranteed sales growth or revenue improvement.

---

## Model Explainability

The project incorporates model interpretation techniques to improve prediction transparency.

- Native model feature importance.
- Permutation feature importance.
- XGBoost native TreeSHAP explanations.
- Individual customer prediction explanations.
- Feature perturbation analysis.
- Global and local behavioural interpretation.

These techniques help identify influential customer behaviour patterns without assuming causal relationships.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy, DuckDB |
| Machine Learning | Scikit-learn, XGBoost |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Application | Streamlit |
| Data Storage | Apache Parquet, CSV |
| Model Serialization | Joblib |
| Development | Jupyter Notebook |
| Version Control | Git, GitHub |

---

## Project Structure

```text
E-Commerce-Customer-Intelligence/
│
├── Ecommerce_Intelligence.ipynb
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── .streamlit/
│   └── config.toml
│
├── src/
│   └── inference/
│       ├── __init__.py
│       └── engine.py
│
├── models/
│   └── final/
│       ├── cosmetics_purchase_propensity.joblib
│       └── retail_purchase_propensity.joblib
│
├── artifacts/
│   └── deployment_data/
│       ├── cosmetics_prediction_data.parquet
│       └── retail_prediction_data.parquet
│
└── reports/
    └── final_test_results.csv
```

---

## Installation and Local Execution

### 1. Clone the Repository

```bash
git clone https://github.com/shubhamgawas4506-coder/E-Commerce-Customer-Intelligence.git

cd E-Commerce-Customer-Intelligence
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Launch the Streamlit Application

```bash
python -m streamlit run app.py
```

Open the application in your browser:

http://localhost:8501

The application uses the included trained models and processed prediction datasets. Retraining is not required to run the demonstration.

Python 3.14 was used in the original development environment.

---

## Reliability and Validation

The system incorporates several reliability measures:

- Historical data integrity verification.
- Feature schema validation.
- Missing and invalid feature rejection.
- Customer-date uniqueness verification.
- Target leakage prevention.
- Chronological data separation.
- Individual and batch inference consistency.
- Prediction probability validation.
- Serialized model compatibility checks.
- Resource-conscious batch inference.

---

## Limitations

- The application uses historical public e-commerce datasets rather than live company data.
- Customer identifiers are anonymous historical dataset identifiers.
- The system predicts purchase propensity, not revenue, order quantity, or order value.
- Business recommendations are rule-based decision-support suggestions.
- Performance on actual B2B customers requires separate validation.
- Historical targeting lift does not represent causal sales uplift.
- Production monitoring and integration require access to real business data.

---

## Future Scope

- Integration with real e-commerce customer databases.
- B2B customer purchase behaviour modeling.
- Real-time customer activity processing.
- Automated customer propensity scoring.
- Customer relationship management integration.
- Model drift detection and automated retraining.
- Revenue and customer lifetime value modeling.
- Personalized product recommendation systems.
- Controlled marketing experiments and conversion uplift measurement.

---

## Conclusion

E-Commerce Customer Intelligence demonstrates how machine learning can transform large-scale historical customer behaviour data into actionable purchase predictions and business decision support.

By combining scalable data processing, optimized classification models, model explainability, and an intuitive Streamlit interface, the system provides a foundation for intelligent customer targeting and data-driven e-commerce strategies.

---

## Author

**Shubham Gawas**

Data Science Intern | Software & AI/ML Developer

- GitHub: [shubhamgawas4506-coder](https://github.com/shubhamgawas4506-coder)
- Portfolio: [Developer Portfolio](https://portfolio-black-xi-20.vercel.app/)

---

Developed as part of a Data Science Internship at Genius AI and Software Solutions.

## Live Application

[![Launch Application](https://img.shields.io/badge/Launch-E--Sales%20Intelligence-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://e-commerce-customer-intelligence-fpgsxrgklsltqyidryzsnv.streamlit.app/)

Explore customer purchase predictions, intelligent customer targeting,
and business insights through the interactive Streamlit application.
