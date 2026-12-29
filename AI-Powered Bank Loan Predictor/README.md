# Loan Predictor

![The form, with an approved application](screenshot.png)

Three models look at a loan application and the average decides. Needs Python 3.11.

    pip install -r requirements.txt
    python Bank_loan_prediction.py                  # the API, on port 5000
    streamlit run streamlit_loan_predictor.py       # the form, in a second terminal

`python Model/train.py` retrains the models and writes their scores to `Model/report.json`.
`python predictive_model_testing.py` checks the running API.
