"""Streamlit app: heart-disease risk-profile estimate from 13 clinical values."""
import streamlit as st

from heart import config
from heart.predict import load_model, model_info, predict_proba

st.set_page_config(page_title="Heart Disease Risk Profile", page_icon="🫀", layout="centered")


@st.cache_resource
def get_model():
    return load_model()


model, source = get_model()

st.markdown("<h1 style='text-align:center;'>🫀 Heart Disease Risk Profile</h1>", unsafe_allow_html=True)
st.warning("**Educational demo - not a medical device.** The estimate comes from a model trained on "
           "about 300 patients and must not be used to diagnose or rule out any condition. "
           "Talk to a doctor about your health.")

YES_NO = {"No": 0, "Yes": 1}

with st.form("inputs"):
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Age (years)", 18, 100, 55)
        trestbps = st.number_input("Resting blood pressure (mmHg)", 80, 220, 130)
        restecg = st.selectbox("Resting ECG result (code)", [0, 1, 2],
                               help="0 normal, 1 ST-T wave abnormality, 2 left ventricular "
                                    "hypertrophy (as documented for the dataset)")
        oldpeak = st.number_input("ST depression after exercise", 0.0, 7.0, 1.0, step=0.1)
        thal = st.selectbox("Thalassemia (code)", [1, 2, 3], index=1,
                            help="Code from the dataset; its meaning is documented "
                                 "inconsistently between copies of the data.")
    with c2:
        sex = st.selectbox("Sex", ["Female", "Male"], index=1)
        chol = st.number_input("Serum cholesterol (mg/dl)", 100, 600, 240)
        thalach = st.number_input("Maximum heart rate achieved", 60, 220, 150)
        slope = st.selectbox("Slope of peak exercise ST segment (code)", [0, 1, 2], index=1,
                             help="Code from the dataset (upsloping / flat / downsloping)")
    with c3:
        cp = st.selectbox("Chest pain type (code)", [0, 1, 2, 3],
                          help="Code from the dataset (typical angina, atypical angina, "
                               "non-anginal pain, asymptomatic); documented inconsistently "
                               "between copies of the data.")
        fbs = st.selectbox("Fasting blood sugar > 120 mg/dl", list(YES_NO))
        exang = st.selectbox("Exercise-induced angina", list(YES_NO))
        ca = st.selectbox("Major vessels coloured by fluoroscopy", [0, 1, 2, 3])
    submitted = st.form_submit_button("Estimate")

if submitted:
    values = {"age": age, "sex": 1 if sex == "Male" else 0, "cp": cp, "trestbps": trestbps,
              "chol": chol, "fbs": YES_NO[fbs], "restecg": restecg, "thalach": thalach,
              "exang": YES_NO[exang], "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal}
    p = predict_proba(model, values)
    st.subheader(f"Similarity to the heart-disease group: {p:.0%}")
    st.progress(min(max(p, 0.0), 1.0))
    if p >= 0.5:
        st.error("The profile looks **more like** the patients with heart disease in the training data.")
    else:
        st.success("The profile looks **more like** the patients without heart disease in the training data.")
    st.caption("This is a similarity estimate from a small dataset, not a diagnosis. Values near 50 % "
               "are uncertain.")

with st.expander("About this model"):
    info = model_info()
    if info:
        h = info["holdout"]
        st.write(f"Model: **{info['best_model']}**. Cross-validated ROC-AUC "
                 f"{info['cv'][info['best_model']]['roc_auc'][0]:.2f}; hold-out accuracy "
                 f"{h['accuracy']:.0%} on {h['n_test']} patients (95 % CI "
                 f"{h['accuracy_ci95'][0]:.0%}-{h['accuracy_ci95'][1]:.0%}).")
    if source == "retrained":
        st.info("The saved model could not be loaded here, so a quick model was trained on start-up.")
    st.write("Data: UCI Heart Disease (Cleveland), about 300 patients. See the README for the data "
             "cleaning, the label-direction check and the limitations.")
