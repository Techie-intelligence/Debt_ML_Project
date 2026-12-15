import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


def _environment_class(value):
    if value is None:
        return 0
    try:
        return int(value)
    except ValueError:
        return value


class Config:
    MODEL_PATH = BASE_DIR / "model" / "best_model.pkl"
    CUSTOMER_DATA_PATH = Path(
        os.getenv(
            "CUSTOMER_DATA_PATH",
            str(BASE_DIR / "data" / "final.csv")
        )
    )
    CUSTOMER_ID_COLUMN = "Customer"
    MODEL_CATEGORICAL_FEATURES = (
        "CD_OCCUPATION",
        "CD_STS_RESIDENTIAL",
        "SCORECARD",
        "SCORECARD_CR21",
    )
    MODEL_FEATURES = (
        "Customer",
        "RISK_SCORE",
        "CD_OCCUPATION",
        "CD_STS_RESIDENTIAL",
        "DEFAULT_AMT",
        "ENQUIRIES_12M",
        "DEROGATORIES",
        "NO_MONTHS_VCR228",
        "NO_SUM_VCR053",
        "NO_MONTHS_VCR258",
        "SCORECARD",
        "SCORE_CR21",
        "OPEN_ACCT_CR21",
        "CLOSED_ACCT_CR21",
        "MORTGAGE_CR21",
        "ENQUIRY_CNT_CR21",
        "DEFAULT_CNT_CR21",
        "DEFAULT_OPEN_CNT_CR21",
        "DEFAULT_UNPAID_AMT_CR21",
        "SCORECARD_CR21",
        "RISK_RELATIVE_CR21",
        "RISK_RELATIVE_ODDS_CR21",
        "NO_MONTHS_OLDEST_ACCOUNT",
        "ENQUIRY_MAX_AMT_12M",
        "WORST_1M",
        "WORST_3M",
        "WORST_6M",
        "WORST_12M",
        "WORST_18M",
        "WORST_24M",
    )

    RISK_THRESHOLD = float(os.environ.get("DEBT_RISK_THRESHOLD", "0.5"))
    BAD_DEBT_CLASS = _environment_class(os.environ.get("DEBT_BAD_CLASS"))
    HOST = os.environ.get("DEBT_APP_HOST", "0.0.0.0")
    PORT = int(os.environ.get("DEBT_APP_PORT", "8000"))
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = os.environ.get("DEBT_COOKIE_SECURE", "true").lower() in {
        "1",
        "true",
        "yes",
    }

    FEATURE_LABELS = {
        "Customer": "Customer number",
        "RISK_SCORE": "Risk score",
        "BUREAU_ENQUIRIES_12_MONTHS": "Credit bureau enquiries (12 months)",
        "DEFAULT_AMT": "Default amount",
        "ENQUIRIES_6M": "Enquiries (6 months)",
        "ENQUIRIES_12M": "Enquiries (12 months)",
        "DEROGATORIES": "Derogatory events",
        "DEFAULTS_12M": "Defaults (12 months)",
        "NO_MONTHS_OLDEST_ACCOUNT": "Age of oldest account (months)",
        "BUREAU_DEFAULT": "Credit bureau default",
        "LICENCE_AVAILABLE": "Licence available",
        "RESIDENTIAL": "Residential status",
        "CD_OCCUPATION": "Occupation category",
        "CD_STS_RESIDENTIAL": "Residential status category",
        "SCORECARD": "Scorecard",
        "SCORECARD_CR21": "Scorecard (credit record 21)",
        "SCORE_INDICATOR_CR22": "Score indicator (credit record 22)",
        "SCORE_BAND_CR22": "Score band (credit record 22)",
        "SCORE_CR21": "Credit score (credit record 21)",
        "SCORE_CR22": "Credit score (credit record 22)",
        "OPEN_ACCT_CR21": "Open accounts (credit record 21)",
        "CLOSED_ACCT_CR21": "Closed accounts (credit record 21)",
        "OPEN_ACCT_CR22": "Open accounts (credit record 22)",
        "CLOSED_ACCT_CR22": "Closed accounts (credit record 22)",
        "CREDIT_CARD_AMT_CR21": "Credit card balance (credit record 21)",
        "CREDIT_CARD_AMT_CR22": "Credit card balance (credit record 22)",
        "OVERDRAFT_AMT_CR21": "Overdraft balance (credit record 21)",
        "OVERDRAFT_AMT_CR22": "Overdraft balance (credit record 22)",
        "PERSONAL_LOAN_AMT_CR21": "Personal loan balance (credit record 21)",
        "PERSONAL_LOAN_AMT_CR22": "Personal loan balance (credit record 22)",
        "AUTO_LOAN_AMT_CR21": "Auto loan balance (credit record 21)",
        "AUTO_LOAN_AMT_CR22": "Auto loan balance (credit record 22)",
        "WORST_1M": "Worst account status (1 month)",
        "WORST_3M": "Worst account status (3 months)",
        "WORST_6M": "Worst account status (6 months)",
        "WORST_12M": "Worst account status (12 months)",
        "WORST_18M": "Worst account status (18 months)",
        "WORST_24M": "Worst account status (24 months)",
    }
