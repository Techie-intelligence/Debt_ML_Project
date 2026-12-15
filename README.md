# Debt Risk Checker

A Flask app for looking up a customer and showing the model's bad-debt
probability, confidence, and input features. Sign-in is intentionally disabled.

## Required artifacts

Keep these files in the app folder:

- `data/final.csv`: a CSV with a unique `Customer` column and the configured
  model features. Customer numbers are read as text to preserve leading zeroes.
- `model/best_model.pkl`: the trained model.

Pickle files can execute code when loaded. Only use a model file you trust.

The customer CSV must have the configured features in the same order and use
the preprocessing expected by the trained model. The app checks that required
columns exist but cannot infer or recreate preprocessing that was not saved
with the model. `Customer` is converted to a number. The four categorical
columns are label-encoded using categories found in the full `final.csv`;
keep their category values consistent with the training data.

The target class defaults to `0`, matching the project's alphabetically encoded
`Bad`/`Good` labels. You only need to set `DEBT_BAD_CLASS` if the uploaded model
uses a different class label. The risk threshold defaults to `0.50`; use a
threshold validated for the deployed model.

## Run

From PowerShell, run the app from this folder:

```powershell
python app.py
```

The terminal prints the local URL when the server starts. Open that URL in your
browser to use the app.

The app generates a temporary CSRF signing key in memory; no app secret or
staff credentials need to be configured or stored in the project. Restarting
the app rotates that key. The app uses Waitress and binds to `127.0.0.1:8000`
by default.

**There is no sign-in or authorization.** Do not expose this app directly to a
company network or the internet. Keep it on localhost, or put it behind an
access-controlled reverse proxy/VPN and TLS before allowing other users to
connect. CSRF protection and security headers do not replace access control.

Install dependencies with `pip install -r requirements.txt` using the
artifact's Python 3.12 training environment. The scikit-learn, skops,
XGBoost, NumPy, and pandas versions are pinned to the artifact's recorded
versions. Run the focused tests with `pytest -q`.
