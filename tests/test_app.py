import pandas as pd
import pytest
from sklearn.preprocessing import LabelEncoder

from config import Config
from app import create_app
from services.data_loader import (
    CustomerData,
    CustomerNotFoundError,
    DuplicateCustomerError,
)
from services.predictor import DebtPredictor, PredictionError


class FakeModel:
    classes_ = [1, 0]
    feature_names_in_ = ["Customer", "RISK_SCORE"]

    def predict_proba(self, frame):
        assert list(frame.columns) == self.feature_names_in_
        return pd.DataFrame([[0.15, 0.85]])


@pytest.fixture
def customer_csv(tmp_path):
    path = tmp_path / "customers.csv"
    path.write_text(
        "Customer,RISK_SCORE\n00123,742\n",
        encoding="utf-8",
    )
    return path


def test_customer_lookup_preserves_leading_zeroes(customer_csv):
    data = CustomerData(customer_csv, "Customer")

    record = data.find_customer("00123")

    assert record["Customer"] == "00123"


def test_customer_lookup_rejects_missing_and_duplicate_numbers(tmp_path):
    path = tmp_path / "customers.csv"
    path.write_text(
        "Customer,RISK_SCORE\n00123,742\n00123,600\n",
        encoding="utf-8",
    )
    data = CustomerData(path, "Customer")

    with pytest.raises(DuplicateCustomerError):
        data.find_customer("00123")
    with pytest.raises(CustomerNotFoundError):
        data.find_customer("00999")


def test_customer_data_fits_label_encoders_on_full_csv(tmp_path):
    path = tmp_path / "customers.csv"
    path.write_text(
        "Customer,CD_OCCUPATION\n00123,U\n00999,E\n",
        encoding="utf-8",
    )
    data = CustomerData(path, "Customer", ("CD_OCCUPATION",))

    assert data.label_encoders["CD_OCCUPATION"].classes_.tolist() == ["E", "U"]


def test_prediction_uses_bad_class_from_model_classes():
    predictor = DebtPredictor(
        "unused.pkl",
        bad_debt_class=0,
        model=FakeModel(),
    )
    record = pd.Series({"Customer": "00123", "RISK_SCORE": 742})

    result = predictor.predict(record, threshold=0.5)

    assert result["debt_status"] == "Bad debt"
    assert result["risk"] == pytest.approx(0.85)
    assert result["confidence"] == pytest.approx(0.85)


def test_prediction_encodes_categories_and_numeric_customer_id():
    class CapturingModel:
        classes_ = [1, 0]
        feature_names_in_ = ["Customer", "CD_OCCUPATION", "RISK_SCORE"]

        def predict_proba(self, frame):
            self.received = frame.copy()
            return pd.DataFrame([[0.15, 0.85]])

    model = CapturingModel()
    encoder = LabelEncoder().fit(["E", "U"])
    predictor = DebtPredictor(
        "unused.pkl",
        bad_debt_class=0,
        configured_features=model.feature_names_in_,
        model=model,
        categorical_encoders={"CD_OCCUPATION": encoder},
    )

    result = predictor.predict(
        pd.Series(
            {
                "Customer": "00123",
                "CD_OCCUPATION": "U",
                "RISK_SCORE": 742,
            }
        ),
        threshold=0.5,
    )

    assert model.received.iloc[0].tolist() == [123, 1, 742]
    assert dict(result["features"])["CD_OCCUPATION"] == "U"


def test_model_path_defaults_to_uploaded_pickle():
    assert Config.MODEL_PATH.name == "best_model.pkl"


def test_model_features_match_requested_feature_list():
    assert Config.MODEL_FEATURES == (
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


def test_predictor_rejects_features_that_differ_from_model_metadata():
    class ConfiguredModel:
        classes_ = [1, 0]
        feature_names_in_ = ["Customer", "RISK_SCORE"]

        def predict_proba(self, frame):
            return pd.DataFrame([[0.15, 0.85]])

    with pytest.raises(PredictionError, match="must match the model"):
        DebtPredictor(
            "unused.pkl",
            bad_debt_class=0,
            configured_features=("RISK_SCORE", "Customer"),
            model=ConfiguredModel(),
        )


def test_model_loading_uses_pickle(tmp_path, monkeypatch):
    from services import predictor as predictor_module

    model_path = tmp_path / "model.pkl"
    model_path.write_bytes(b"test artifact")
    loaded = []

    def load_pickle(file):
        loaded.append(file.name)
        return FakeModel()

    monkeypatch.setattr(predictor_module.pickle, "load", load_pickle)
    DebtPredictor(model_path, bad_debt_class=0)

    assert loaded == [str(model_path)]


def test_customer_search_works_without_sign_in(customer_csv):
    data = CustomerData(customer_csv, "Customer")
    predictor = DebtPredictor("unused.pkl", 0, model=FakeModel())
    app = create_app(
        {
            "TESTING": True,
            "SESSION_COOKIE_SECURE": False,
            "WTF_CSRF_ENABLED": False,
        },
        customer_data=data,
        predictor=predictor,
    )
    client = app.test_client()

    assert client.get("/").status_code == 200

    empty_search = client.post("/", data={"customer_number": ""})
    assert b"Enter a customer number." in empty_search.data

    response = client.post("/", data={"customer_number": "00123"})

    assert response.status_code == 200
    assert b"Bad debt" in response.data
    assert b"Customer number" in response.data
