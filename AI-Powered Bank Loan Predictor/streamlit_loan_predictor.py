import json
from pathlib import Path

import requests
import streamlit as st

API = "http://localhost:5000/predict/all"

st.set_page_config(page_title="Loan Predictor", layout="wide")
st.markdown("""<style>
[data-testid=stHeader]{display:none} .block-container{max-width:1180px;padding:44px 48px}
h1{font-size:44px!important;letter-spacing:-.035em;padding:0 0 6px!important} .sub{color:#6b675c;font-size:18px;margin:0 0 22px}
[data-testid=stForm]{border:1px solid #dcd7ca;border-radius:22px;padding:28px;background:#fff}
[data-testid=stFormSubmitButton] button{min-height:54px;border-radius:999px!important;border:0;background:#ff6f31!important;color:#10110f!important} [data-testid=stFormSubmitButton] button p{font-weight:700;font-size:17px}
.res{border-radius:22px;padding:30px;background:#10110f;color:#f2f0e8;min-height:532px}
.res p.k{color:#a9a698;font-size:16px;margin:0} .res p.v{font-size:60px!important;font-weight:700;letter-spacing:-.04em;line-height:1.1;margin:0 0 14px}
.yes{color:#7bd88f} .no{color:#ff8a5c} .bar{height:12px;border-radius:9px;background:#33352f;overflow:hidden;margin:8px 0 20px}
.bar i{display:block;height:100%;border-radius:9px;background:#ff6f31} .big .bar{height:20px;margin-bottom:28px}
.row{display:flex;justify-content:space-between;font-size:17px} .res p.note{color:#a9a698;font-size:15px;margin:6px 0 0}
</style>""", unsafe_allow_html=True)

st.title("Loan Predictor")
st.markdown('<p class="sub">Enter a borrower’s details. Three models give their view, and the average decides.</p>', unsafe_allow_html=True)
left, right = st.columns([1.1, 1], gap="large")


def bar(p):
    return f'<div class="bar"><i style="width:{p:.0%}"></i></div>'


with left, st.form("application", border=False):
    a, b = st.columns(2)
    income = a.number_input("Applicant income", 0, value=5000, step=500)
    co_income = b.number_input("Co-applicant income", 0, value=1500, step=500)
    amount = a.number_input("Loan amount (in thousands)", 1, value=130, step=10)
    term = b.selectbox("Loan term (months)", [360, 480, 300, 240, 180, 120, 84, 60, 36, 12])
    credit = a.selectbox("Credit history", ["Good", "Bad"])
    area = b.selectbox("Property area", ["Semiurban", "Urban", "Rural"])
    education = a.selectbox("Education", ["Graduate", "Not Graduate"])
    self_employed = b.selectbox("Self-employed", ["No", "Yes"])
    dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
    sent = st.form_submit_button("Check this application", type="primary", width="stretch")

with right:
    if not sent:
        st.markdown('<div class="res"><p class="k">Result</p><p class="v">Fill in the form</p><p class="note">The decision and each model’s view appear here.</p></div>', unsafe_allow_html=True)
    else:
        try:
            r = requests.post(API, timeout=20, json={
                "ApplicantIncome": income, "CoapplicantIncome": co_income, "LoanAmount": amount,
                "Loan_Amount_Term": term, "Credit_History": int(credit == "Good"), "Property_Area": area,
                "Education": education, "Self_Employed": self_employed, "Dependents": dependents})
            d = r.json()
        except (requests.RequestException, ValueError):
            st.error("The prediction service isn’t running. Start it with: python Bank_loan_prediction.py")
            st.stop()
        if not r.ok:
            st.error(d["error"])
            st.stop()
        p, yes = d["approval_probability"], d["overall_recommendation"] == "Approved"
        rows = "".join(f'<div class="row"><span>{m["model"]}</span><b>{m["approval_probability"]:.0%}</b></div>{bar(m["approval_probability"])}' for m in d["individual_predictions"])
        report = json.loads(Path("Model/report.json").read_text())
        score = report["models"]["Average of the three"]["accuracy"]
        st.markdown(f'''<div class="res"><p class="k">Recommendation</p><p class="v {"yes" if yes else "no"}">{"Approve" if yes else "Reject"}</p>
<div class="big"><div class="row"><span>Approval chance</span><b>{p:.0%} · {d["risk_assessment"].lower()}</b></div>{bar(p)}</div>{rows}
<p class="note">{"All three models agree." if d["models_agree"] else "The models disagree, so a person should look at this one."} Tested on {report["applications"]} past applications it hadn’t seen, it was right {score:.0%} of the time.</p></div>''', unsafe_allow_html=True)
