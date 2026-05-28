# Customer Churn AI

Streamlit app du doan customer churn bang model da train san.

## Cau truc chinh

- `app.py`: giao dien Streamlit de du doan tung khach hang hoac upload CSV.
- `models/churn_model.pkl`: model scikit-learn pipeline da train.
- `requirements.txt`: cac thu vien can cai.

## Chay app

```powershell
cd C:\Users\khanh\OneDrive\Documents\code\learnAI\customer-churn-ai
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Hoac chay script:

```powershell
.\run_app.ps1
```

Neu chua cai dependencies:

```powershell
pip install -r requirements.txt
```

## Schema CSV

File CSV upload can co du cac cot:

```text
gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService, MultipleLines,
InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport,
StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod,
MonthlyCharges, TotalCharges
```

Gia tri category nen dung format nhu dataset Telco churn, vi du:

- `gender`: `Female`, `Male`
- `Partner`, `Dependents`, `PhoneService`, `PaperlessBilling`: `Yes`, `No`
- `InternetService`: `DSL`, `Fiber optic`, `No`
- `Contract`: `Month-to-month`, `One year`, `Two year`
- `PaymentMethod`: `Electronic check`, `Mailed check`, `Bank transfer (automatic)`, `Credit card (automatic)`
