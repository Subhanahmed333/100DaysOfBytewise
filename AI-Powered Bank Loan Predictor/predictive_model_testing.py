"""Checks the running API. Start it first: python Bank_loan_prediction.py"""
import requests

API = "http://127.0.0.1:5000/predict/"
good = {"Dependents": "0", "Education": "Graduate", "Self_Employed": "No", "ApplicantIncome": 5000, "CoapplicantIncome": 1500,
        "LoanAmount": 130, "Loan_Amount_Term": 360, "Credit_History": 1, "Property_Area": "Semiurban"}
bad = {**good, "Credit_History": 0, "ApplicantIncome": 2500, "CoapplicantIncome": 0, "LoanAmount": 200, "Property_Area": "Rural"}


def ask(data, model="all"):
    r = requests.post(API + model, json=data, timeout=30)
    return r.status_code, r.json()


assert ask(good)[1]["overall_recommendation"] == "Approved"
assert ask(bad)[1]["overall_recommendation"] == "Rejected"
for model in ("logistic", "random_forest", "mlp"):
    assert ask(good, model)[1]["loan_approved"] and not ask(bad, model)[1]["loan_approved"], model
for broken in ({**good, "LoanAmount": "lots"}, {**good, "Property_Area": "Moon"}, {**good, "Credit_History": 3}, {**good, "LoanAmount": -5}, {}, None):
    assert ask(broken)[0] == 400, broken
assert ask(good, "nothing")[0] == 404
print("All checks passed")
