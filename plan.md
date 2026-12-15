# Debt Risk Checker: project plan

## 1. Goal

A Flask web app where staff enter a customer number and see:

- whether the customer is **good debt** or **bad debt**
- the **raw risk** score and the **confidence level**
- the **features (columns)** the model used for that prediction, with the customer's values

## 2. Assumptions to confirm

| Topic | Assumption |
|---|---|
| Model | MLflow model `m-6b78bf93f7e24c17a60f46803e5f2f4a`, stored as `.skops` |
| Preprocessing | The selected artifact is an `XGBClassifier`; customer inputs must use the exact training-time feature encoding |
| Customer data | A CSV file at first, with the option to move to a database later |
| Lookup key | A unique `Customer` column, read as text to keep leading zeros |
| Users | Internal staff on the company network |

## 3. Screen layout

```
+------------------------------------------------------------+
|  Debt Risk Checker                                         |
+----------------------+-------------------------------------+
| Customer number      |                                     |
| [______________]     | Customer 100234                     |
| [ Check customer ]   | Features used for this prediction   |
|                      |                                     |
| +------------------+ | Feature           | Value           |
| | BAD DEBT         | | ------------------+---------------- |
| | Raw risk   0.82  | | Outstanding amount| ...             |
| | Confidence 82%   | | Days overdue      | ...             |
| +------------------+ | Missed payments   | ...             |
+----------------------+-------------------------------------+
     Left (about 1/3)            Right (about 2/3)
```

- The left side holds the input and the result.
- The right side shows the customer number, with the features listed below it.
- The values above are examples. The real feature names come from the model.
- On narrow screens, the two sides stack vertically.

## 4. Prediction rules

| Output | Definition |
|---|---|
| Raw risk | The model's probability of bad debt, from 0 to 1 |
| Prediction | Bad debt if raw risk is at or above the threshold, otherwise good debt |
| Confidence | Raw risk for bad debt, or 1 minus raw risk for good debt |

- The threshold starts at **0.50** and is set in `config.py`. Use the value chosen during model validation if there is one.
- With a threshold other than 0.50, confidence can fall below 50%. Such cases should be marked "Borderline, please review".
- Confidence is only meaningful if the model's probabilities are well calibrated, so check this before release.
- Take the bad-debt probability using `model.classes_`, not an assumed column position.

## 5. Design

- **Style:** clean and calm, with a white work area, a dark navy header (`#14304A`), grey-blue borders (`#D5DEE6`) and dark text (`#1C2630`).
- **Result colors:** green (`#1F7A4D`) for good debt and red (`#B3261E`) for bad debt, always with the words so color isn't the only signal.
- **Type:** Source Sans 3 with a system font fallback. Numbers in the table are right-aligned.
- **Ease of use:** the cursor starts in the input box, Enter submits, and labels use plain English (for example, "Days overdue" instead of `days_od`).

## 6. Project structure

```
debt_app/
├── app.py                 # Flask routes
├── config.py              # Paths, threshold, feature labels
├── services/
│   ├── data_loader.py     # Find a customer by number
│   └── predictor.py       # Load model, predict, return features
├── data/
│   └── customers.csv [I will upload the .csv file, so keep it empty data folder]
├── templates/
│   └── index.html
├── static/
│   └── style.css
├── tests/
│   └── test_app.py
├── requirements.txt
└── README.md
```

## 7. How it works

1. The staff member opens the app and enters a customer number.
2. Flask checks that the input isn't empty and has a valid format.
3. The app finds the customer's record.
4. It selects the model's features in the same order used in training.
5. The classifier calculates the raw risk from training-compatible feature values.
6. The page shows the result on the left and the features on the right.

| Route | Purpose |
|---|---|
| `GET /` | Show the empty search screen |
| `POST /` | Look up the customer and show the result |

## 8. Error handling

| Situation | Message or behaviour |
|---|---|
| Empty input | "Enter a customer number." |
| Unknown customer | "No customer found with that number. Check it and try again." |
| Duplicate records | Show no prediction and ask staff to report the data problem |
| Missing feature value | Show "Not available" and note if the model filled it in |
| Required column or model file missing | Stop at startup with a clear log message |

## 9. Security

- Run with debug mode off, behind HTTPS, using Waitress.
- Load the selected `.skops` model with an explicit allowlist of serialized types; keep the artifact trusted and its training dependency versions pinned.

## 10. Build steps

| Phase | Work | Done when |
|---|---|---|
| 1. Prepare | Confirm the model, data and feature list | The model predicts correctly from a script |
| 2. Backend | Build the data loader, predictor and routes | A customer number returns a correct result |
| 3. Interface | Build the two-side layout and styling | Matches the layout in section 3 |
| 4. Safety | Add error messages, logging and network-level access controls | All cases in section 8 are handled and access is restricted outside the app |
| 5. Test | Unit tests and a trial with a few staff | App results match the original model output |
| 6. Deploy | Install on the company server and write a short user guide | Staff can use it without help |

**Libraries:** Flask, pandas, scikit-learn, skops, XGBoost, Flask-WTF, Waitress and pytest. Use the model library versions recorded in the MLflow artifact.
