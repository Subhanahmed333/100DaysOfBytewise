"""Train the three loan models and score them on applications they never saw.

Run from the project folder:  python Model/train.py
"""
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
NUMERIC = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term", "Credit_History"]
# Gender and marital status are left out on purpose: a lender should not score people on them,
# and in cross-validation the models were just as accurate without them.
CATEGORICAL = ["Dependents", "Education", "Self_Employed", "Property_Area"]


def make_preprocess():
    return ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("category", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                   OneHotEncoder(handle_unknown="ignore", sparse_output=False)), CATEGORICAL),
    ])


def fit(X, y):
    """Fit the preparation steps and all three models on these rows only."""
    tf.keras.utils.set_random_seed(SEED)
    preprocess = make_preprocess()
    A = preprocess.fit_transform(X)
    logistic = LogisticRegression(C=0.3, max_iter=2000).fit(A, y)
    forest = RandomForestClassifier(400, min_samples_leaf=5, random_state=SEED).fit(A, y)
    mlp = tf.keras.Sequential([
        tf.keras.layers.Input((A.shape[1],)),
        tf.keras.layers.Dense(16, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-2)),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    mlp.compile(optimizer=tf.keras.optimizers.Adam(0.005), loss="binary_crossentropy")
    A_fit, A_val, y_fit, y_val = train_test_split(A, y, test_size=0.2, stratify=y, random_state=SEED)
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
    mlp.fit(A_fit, y_fit, validation_data=(A_val, y_val), epochs=200, batch_size=32, callbacks=[stop], verbose=0)
    return preprocess, logistic, forest, mlp


def chances(models, X):
    preprocess, logistic, forest, mlp = models
    A = preprocess.transform(X)
    p = {
        "Logistic Regression": logistic.predict_proba(A)[:, 1],
        "Random Forest": forest.predict_proba(A)[:, 1],
        "Multilayer Perceptron": mlp.predict(A, verbose=0)[:, 0],
    }
    p["Average of the three"] = np.mean(list(p.values()), axis=0)
    return p


def main():
    # Only train.csv has answers. test.csv must not be mixed in: its empty Loan_Status
    # becomes the text "nan", and the models learn it as a third outcome.
    data = pd.read_csv("Loan_Data/train.csv")
    y = (data["Loan_Status"] == "Y").astype(int).to_numpy()
    X = data[NUMERIC + CATEGORICAL]

    # Five rounds, each scored on a fifth of the applications that round never saw.
    # One split of 614 rows can flatter a model by several points; all five together can't.
    unseen = {}
    for train, test in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
        for name, p in chances(fit(X.iloc[train], y[train]), X.iloc[test]).items():
            unseen.setdefault(name, np.zeros(len(y)))[test] = p

    report = {
        "applications": len(y),
        "accuracy_if_always_approved": round(float(y.mean()), 3),
        "accuracy_from_credit_history_alone": round(float(((data["Credit_History"].fillna(1) == 1) == y).mean()), 3),
        "models": {},
    }
    for name, p in unseen.items():
        tn, fp, fn, tp = confusion_matrix(y, p >= 0.5).ravel()
        report["models"][name] = {
            "accuracy": round(accuracy_score(y, p >= 0.5), 3), "roc_auc": round(roc_auc_score(y, p), 3),
            "good_loans_approved": f"{tp} of {tp + fn}", "bad_loans_rejected": f"{tn} of {tn + fp}",
        }

    preprocess, logistic, forest, mlp = fit(X, y)
    joblib.dump(preprocess, "Model/preprocess.joblib")
    joblib.dump(logistic, "Model/Logistic_Model.joblib")
    joblib.dump(forest, "Model/Random_Forest_Model.joblib", compress=3)
    mlp.save("Model/MLP_Model.keras")
    with open("Model/report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
