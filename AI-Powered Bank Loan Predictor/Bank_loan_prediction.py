"""Flask API: one endpoint per model, and one that returns all three with a decision."""
import os

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import joblib
import pandas as pd
import tensorflow as tf
from flask import Flask, jsonify, request

app = Flask(__name__)

preprocess = joblib.load("./Model/preprocess.joblib")
logistic = joblib.load("./Model/Logistic_Model.joblib")
forest = joblib.load("./Model/Random_Forest_Model.joblib")
mlp = tf.keras.models.load_model("./Model/MLP_Model.keras")

MODELS = {
    "logistic": ("Logistic Regression", lambda a: logistic.predict_proba(a)[0][1]),
    "random_forest": ("Random Forest", lambda a: forest.predict_proba(a)[0][1]),
    "mlp": ("Multilayer Perceptron", lambda a: mlp.predict(a, verbose=0)[0][0]),
}
NUMERIC = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term", "Credit_History"]
CHOICES = {
    "Dependents": ["0", "1", "2", "3+"], "Education": ["Graduate", "Not Graduate"],
    "Self_Employed": ["Yes", "No"], "Property_Area": ["Rural", "Semiurban", "Urban"],
}


def read(data):
    """Turn a request into model input. Reject bad values instead of quietly replacing them."""
    if not isinstance(data, dict):
        raise ValueError("Send the application as a JSON object.")
    row = {}
    for field in NUMERIC:
        try:
            row[field] = float(data[field])
        except (KeyError, TypeError, ValueError):
            raise ValueError(f"{field} must be a number.") from None
        if not 0 <= row[field] < float("inf"):
            raise ValueError(f"{field} must be zero or more.")
    if row["LoanAmount"] == 0 or row["Loan_Amount_Term"] == 0:
        raise ValueError("LoanAmount and Loan_Amount_Term must be more than zero.")
    if row["Credit_History"] not in (0, 1):
        raise ValueError("Credit_History must be 0 or 1.")
    for field, allowed in CHOICES.items():
        if data.get(field) not in allowed:
            raise ValueError(f"{field} must be one of: {', '.join(allowed)}.")
        row[field] = data[field]
    return preprocess.transform(pd.DataFrame([row]))


def risk(p):
    return "High Risk" if p < 0.4 else "Medium Risk" if p < 0.7 else "Low Risk"


def result(key, a):
    name, chance = MODELS[key]
    p = float(chance(a))
    return {"model": name, "loan_approved": p >= 0.5, "approval_probability": p, "risk_assessment": risk(p)}


@app.errorhandler(ValueError)
def bad_input(error):
    return jsonify({"error": str(error)}), 400


@app.post("/predict/<key>")
def predict(key):
    if key != "all" and key not in MODELS:
        return jsonify({"error": "Unknown model."}), 404
    a = read(request.get_json(silent=True))
    if key != "all":
        return jsonify(result(key, a))
    each = [result(k, a) for k in MODELS]
    # The decision is the average of the three. Taking the highest one would approve
    # an application whenever any single model is optimistic.
    p = sum(r["approval_probability"] for r in each) / len(each)
    return jsonify({
        "individual_predictions": each, "approval_probability": p,
        "overall_recommendation": "Approved" if p >= 0.5 else "Rejected", "risk_assessment": risk(p),
        "models_agree": len({r["loan_approved"] for r in each}) == 1,
    })


@app.post("/echo")
def echo():
    return jsonify(request.get_json(silent=True))


if __name__ == "__main__":
    app.run(debug=False)
