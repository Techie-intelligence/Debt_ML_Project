import re
import secrets

from flask import Flask, flash, render_template, request
from flask_wtf.csrf import CSRFProtect

from config import Config
from services.data_loader import (
    CustomerData,
    DataSourceError,
    DuplicateCustomerError,
    CustomerNotFoundError,
)
from services.predictor import DebtPredictor, PredictionError


def create_app(test_config=None, *, customer_data=None, predictor=None):
    app = Flask(__name__)
    app.config.from_object(Config)
    if test_config:
        app.config.update(test_config)

    if not app.config.get("SECRET_KEY"):
        app.config["SECRET_KEY"] = secrets.token_urlsafe(32)
    _validate_runtime_config(app.config)
    CSRFProtect().init_app(app)

    try:
        customer_data = customer_data or CustomerData(
            app.config["CUSTOMER_DATA_PATH"],
            app.config["CUSTOMER_ID_COLUMN"],
            app.config["MODEL_CATEGORICAL_FEATURES"],
        )
        predictor = predictor or DebtPredictor(
            app.config["MODEL_PATH"],
            app.config["BAD_DEBT_CLASS"],
            app.config["MODEL_FEATURES"],
            categorical_encoders=customer_data.label_encoders,
        )
        missing_columns = set(predictor.feature_names) - set(customer_data.columns)
        if missing_columns:
            raise DataSourceError(
                "Customer CSV is missing one or more features required by the model."
            )
    except (DataSourceError, PredictionError, OSError) as exc:
        app.logger.error("Application startup validation failed: %s", exc)
        raise RuntimeError(f"Debt Risk Checker could not start: {exc}") from exc

    app.extensions["customer_data"] = customer_data
    app.extensions["debt_predictor"] = predictor

    @app.after_request
    def set_security_headers(response):
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self'; form-action 'self'; "
            "base-uri 'self'; frame-ancestors 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        if app.config["SESSION_COOKIE_SECURE"]:
            response.headers["Strict-Transport-Security"] = (
                "max-age=31536000; includeSubDomains"
            )
        return response

    @app.route("/", methods=["GET", "POST"])
    def index():
        customer_number = ""
        result = None
        if request.method == "POST":
            customer_number = request.form.get("customer_number", "").strip()
            if not customer_number:
                flash("Enter a customer number.", "error")
            elif not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", customer_number
            ):
                flash("Enter a valid customer number.", "error")
            else:
                try:
                    customer = app.extensions["customer_data"].find_customer(
                        customer_number
                    )
                    result = app.extensions["debt_predictor"].predict(
                        customer, app.config["RISK_THRESHOLD"]
                    )
                    result["features"] = [
                        (feature_label(app, name), value)
                        for name, value in result["features"]
                    ]
                except CustomerNotFoundError:
                    flash(
                        "No customer found with that number. Check it and try again.",
                        "error",
                    )
                except DuplicateCustomerError:
                    flash(
                        "Multiple records were found for that customer. "
                        "No prediction was made; report this data problem.",
                        "error",
                    )
                except PredictionError:
                    app.logger.exception("Prediction failed.")
                    flash(
                        "Prediction could not be completed. Contact the administrator.",
                        "error",
                    )
        return render_template(
            "index.html", customer_number=customer_number, result=result
        )

    return app


def feature_label(app, name):
    configured = app.config["FEATURE_LABELS"].get(name)
    if configured:
        return configured
    words = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name.replace("_", " "))
    abbreviations = {
        "ACCT": "account",
        "AMT": "amount",
        "CNT": "count",
        "ENQ": "enquiry",
        "NO": "number",
        "STS": "status",
        "CR21": "credit record 21",
        "CR22": "credit record 22",
    }
    return " ".join(
        abbreviations.get(word.upper(), word.lower()) for word in words.split()
    ).capitalize()


def _validate_runtime_config(config):
    threshold = config.get("RISK_THRESHOLD")
    if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise RuntimeError("RISK_THRESHOLD must be between 0 and 1.")


if __name__ == "__main__":
    from waitress import serve

    application = create_app()
    host = application.config["HOST"]
    port = application.config["PORT"]
    print(f"Debt Risk Checker is running at http://{host}:{port}", flush=True)
    serve(
        application,
        host=host,
        port=port,
    )
