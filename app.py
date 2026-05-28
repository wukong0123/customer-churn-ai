from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"

FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

YES_NO_OPTIONS = ["No", "Yes"]
NO_INTERNET_OPTIONS = ["No", "Yes", "No internet service"]
NO_PHONE_OPTIONS = ["No", "Yes", "No phone service"]


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error(f"Khong tim thay model tai: {MODEL_PATH}")
        st.stop()
    return joblib.load(MODEL_PATH)


def build_customer_input() -> pd.DataFrame:
    st.subheader("Thong tin khach hang")

    left, right = st.columns(2)
    with left:
        gender = st.selectbox("Gioi tinh", ["Female", "Male"])
        senior_citizen = st.selectbox("Nguoi cao tuoi", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        partner = st.selectbox("Co vo/chong", YES_NO_OPTIONS)
        dependents = st.selectbox("Co nguoi phu thuoc", YES_NO_OPTIONS)
        tenure = st.number_input("So thang su dung dich vu", min_value=0, max_value=120, value=12, step=1)
        phone_service = st.selectbox("Dich vu dien thoai", YES_NO_OPTIONS)
        multiple_lines = st.selectbox("Nhieu duong day", NO_PHONE_OPTIONS)
        internet_service = st.selectbox("Dich vu Internet", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Bao mat truc tuyen", NO_INTERNET_OPTIONS)
        online_backup = st.selectbox("Sao luu truc tuyen", NO_INTERNET_OPTIONS)

    with right:
        device_protection = st.selectbox("Bao ve thiet bi", NO_INTERNET_OPTIONS)
        tech_support = st.selectbox("Ho tro ky thuat", NO_INTERNET_OPTIONS)
        streaming_tv = st.selectbox("Streaming TV", NO_INTERNET_OPTIONS)
        streaming_movies = st.selectbox("Streaming Movies", NO_INTERNET_OPTIONS)
        contract = st.selectbox("Loai hop dong", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Hoa don dien tu", YES_NO_OPTIONS)
        payment_method = st.selectbox(
            "Phuong thuc thanh toan",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly_charges = st.number_input("Phi hang thang", min_value=0.0, value=70.0, step=1.0)
        total_charges = st.number_input("Tong phi da tra", min_value=0.0, value=840.0, step=10.0)

    data = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }
    return pd.DataFrame([data], columns=FEATURE_COLUMNS)


def predict(model, input_df: pd.DataFrame) -> pd.DataFrame:
    data = input_df.copy()
    data["SeniorCitizen"] = data["SeniorCitizen"].astype(int)
    for column in ["tenure", "MonthlyCharges", "TotalCharges"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    if data[["tenure", "MonthlyCharges", "TotalCharges"]].isna().any().any():
        raise ValueError("Cac cot tenure, MonthlyCharges, TotalCharges phai la so.")

    probabilities = model.predict_proba(data[FEATURE_COLUMNS])[:, 1]
    labels = model.predict(data[FEATURE_COLUMNS])

    result = data.copy()
    result["churn_prediction"] = labels
    result["churn_label"] = result["churn_prediction"].map({0: "Khong churn", 1: "Co nguy co churn"})
    result["churn_probability"] = probabilities
    return result


def render_prediction_result(result: pd.DataFrame) -> None:
    probability = float(result.loc[0, "churn_probability"])
    label = result.loc[0, "churn_label"]

    metric_left, metric_right = st.columns(2)
    metric_left.metric("Ket qua", label)
    metric_right.metric("Xac suat churn", f"{probability:.1%}")

    if probability >= 0.65:
        st.error("Nguy co churn cao. Nen uu tien cham soc, uu dai hop dong hoac lien he giu chan.")
    elif probability >= 0.35:
        st.warning("Nguy co churn trung binh. Nen theo doi them va can nhac uu dai phu hop.")
    else:
        st.success("Nguy co churn thap.")


def render_single_prediction(model) -> None:
    customer_df = build_customer_input()
    with st.expander("Xem du lieu dau vao"):
        st.dataframe(customer_df, use_container_width=True)

    if st.button("Du doan churn", type="primary"):
        try:
            result = predict(model, customer_df)
            render_prediction_result(result)
        except Exception as exc:
            st.error(f"Khong the du doan: {exc}")


def render_batch_prediction(model) -> None:
    st.subheader("Du doan bang file CSV")
    st.write("Upload file CSV co du 19 cot dung schema cua model.")
    uploaded_file = st.file_uploader("Chon file CSV", type=["csv"])

    if uploaded_file is None:
        st.info("Cac cot bat buoc: " + ", ".join(FEATURE_COLUMNS))
        return

    input_df = pd.read_csv(uploaded_file)
    missing_columns = [column for column in FEATURE_COLUMNS if column not in input_df.columns]
    if missing_columns:
        st.error("File CSV thieu cot: " + ", ".join(missing_columns))
        return

    try:
        result = predict(model, input_df[FEATURE_COLUMNS])
    except Exception as exc:
        st.error(f"Khong the du doan file CSV: {exc}")
        return

    st.dataframe(result, use_container_width=True)
    csv = result.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Tai ket qua CSV",
        data=csv,
        file_name="customer_churn_predictions.csv",
        mime="text/csv",
    )


def main() -> None:
    st.set_page_config(page_title="Customer Churn Prediction", layout="wide")
    st.title("Customer Churn Prediction")
    st.caption("Du doan kha nang khach hang roi bo dich vu dua tren model da train.")

    model = load_model()

    tab_single, tab_batch = st.tabs(["Du doan 1 khach hang", "Du doan CSV"])
    with tab_single:
        render_single_prediction(model)
    with tab_batch:
        render_batch_prediction(model)


if __name__ == "__main__":
    main()
