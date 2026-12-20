import joblib
import pandas as pd
import shap
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Prédiction du churn")
st.title("Ce client va-t-il partir ?")
st.write("Renseignez le client pour voir son risque de départ et les raisons.")

model = joblib.load("model.joblib")
defaults = joblib.load("defaults.joblib")
background = joblib.load("background.joblib")

# Formulaire
contrat = st.selectbox("Contrat", ["Month-to-month", "One year", "Two year"])
tenure = st.slider("Ancienneté (mois)", 1, 72, 12)
facture = st.slider("Facture mensuelle ($)", 18, 120, 70)
internet = st.selectbox("Internet", ["Fiber optic", "DSL", "No"])
paiement = st.selectbox("Paiement", ["Electronic check", "Mailed check",
                                     "Bank transfer (automatic)", "Credit card (automatic)"])

# Client complet : réponses du formulaire + valeurs par défaut
client = dict(defaults)
client.update(Contract=contrat, tenure=tenure, MonthlyCharges=facture,
              InternetService=internet, PaymentMethod=paiement)
if internet == "No":
    for col in ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                "TechSupport", "StreamingTV", "StreamingMovies"]:
        client[col] = "No internet service"
X = pd.DataFrame([client])

# Risque
risque = model.predict_proba(X)[0, 1]
st.metric("Risque de départ", f"{risque:.0%}")

# Explication SHAP
prep, mod = model["prep"], model["model"]
explainer = shap.Explainer(mod, prep.transform(background),
                           feature_names=prep.get_feature_names_out())
sv = explainer(prep.transform(X))
st.subheader("Pourquoi ?")
shap.plots.waterfall(sv[0], max_display=8, show=False)
st.pyplot(plt.gcf())
