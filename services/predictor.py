import math
import pickle
from pathlib import Path

import pandas as pd


class PredictionError(Exception):
    """Raised when the configured model cannot make a valid prediction."""


class DebtPredictor:
    def __init__(
        self,
        model_path,
        bad_debt_class,
        configured_features=(),
        model=None,
        categorical_encoders=None,
    ):
        self.model_path = Path(model_path)
        self.bad_debt_class = bad_debt_class
        self.categorical_encoders = (
            {} if categorical_encoders is None else categorical_encoders
        )
        if model is None:
            if not self.model_path.is_file():
                raise PredictionError(f"Model file not found: {self.model_path}")
            try:
                # Pickle can execute code while loading; only use a trusted artifact.
                with self.model_path.open("rb") as model_file:
                    model = pickle.load(model_file)
            except (
                OSError,
                EOFError,
                ImportError,
                AttributeError,
                ValueError,
                TypeError,
                pickle.UnpicklingError,
            ) as exc:
                raise PredictionError(
                    "The trusted pickle model artifact could not be loaded."
                ) from exc
        self.model = model
        if not callable(getattr(self.model, "predict_proba", None)):
            raise PredictionError("The model must implement predict_proba.")
        if not hasattr(self.model, "classes_"):
            raise PredictionError("The model must expose its trained classes.")

        model_features = getattr(self.model, "feature_names_in_", None)
        configured_names = tuple(str(name) for name in configured_features)
        if configured_names and model_features is not None:
            stored_names = tuple(str(name) for name in model_features)
            if stored_names != configured_names:
                raise PredictionError(
                    "MODEL_FEATURES must match the model's feature_names_in_ "
                    "in name and order."
                )
        self.feature_names = configured_names or tuple(
            str(name)
            for name in (model_features if model_features is not None else ())
        )
        if not self.feature_names:
            raise PredictionError(
                "The model must expose feature_names_in_ or MODEL_FEATURES must be set."
            )
        if len(set(self.feature_names)) != len(self.feature_names):
            raise PredictionError("The model feature list contains duplicate names.")

        self.classes = list(self.model.classes_)
        if len(self.classes) != 2:
            raise PredictionError("The model must be a binary classifier.")
        if bad_debt_class not in self.classes:
            raise PredictionError(
                "DEBT_BAD_CLASS must match one of the model's trained class labels."
            )
        self.bad_class_index = self.classes.index(bad_debt_class)

    def predict(self, customer, threshold):
        values = []
        for name in self.feature_names:
            value = customer.get(name)
            try:
                if name == "Customer":
                    value = int(value)
                elif name in self.categorical_encoders:
                    value = self.categorical_encoders[name].transform([value])[0]
            except (TypeError, ValueError) as exc:
                raise PredictionError(
                    f"Model input feature '{name}' could not be encoded."
                ) from exc
            values.append(value)

        row = pd.DataFrame(
            [values],
            columns=self.feature_names,
        )
        try:
            probabilities = self.model.predict_proba(row)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise PredictionError("Model prediction failed for this customer.") from exc

        if getattr(probabilities, "shape", None) != (1, len(self.classes)):
            raise PredictionError("The model returned an invalid probability result.")
        risk_value = (
            probabilities.iloc[0, self.bad_class_index]
            if isinstance(probabilities, pd.DataFrame)
            else probabilities[0][self.bad_class_index]
        )
        risk = float(risk_value)
        if not math.isfinite(risk) or not 0 <= risk <= 1:
            raise PredictionError("The model returned an invalid risk probability.")

        is_bad_debt = risk >= threshold
        confidence = risk if is_bad_debt else 1 - risk
        formatted_features = []
        has_missing_features = False
        for name in self.feature_names:
            value = customer.get(name)
            is_missing = pd.isna(value) or (
                isinstance(value, str) and value.strip().casefold() in {"missing", "-"}
            )
            if is_missing:
                value = "Not available"
                has_missing_features = True
            elif hasattr(value, "item"):
                value = str(value.item())
            else:
                value = str(value)
            formatted_features.append((name, value))
        return {
            "debt_status": "Bad debt" if is_bad_debt else "Good debt",
            "risk": risk,
            "confidence": confidence,
            "borderline": confidence < 0.5,
            "features": formatted_features,
            "has_missing_features": has_missing_features,
        }
