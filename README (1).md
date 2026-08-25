# Project Scripts

This folder contains two small ML scripts:

1. `churn_prediction.py` — predicts bank customer churn (stay vs leave)
2. `predict.py` — classifies SMS messages as SPAM or HAM using a pre-trained model

---

## 1. Churn Prediction (`churn_prediction.py`)

Predicts whether a bank customer will leave (`Exited = 1`) or stay (`Exited = 0`),
using Logistic Regression and Random Forest models.

### Requirements
- Python 3.12
- Packages: `pandas`, `scikit-learn`

Install with:
```powershell
pip install pandas scikit-learn
```

### Data
Needs `Churn_Modelling.csv` (the Bank Customer Churn dataset from Kaggle).
Update the `CSV_PATH` variable at the top of the script to point to your file:
```python
CSV_PATH = r"C:\Users\np151\Downloads\taxt 3\Churn_Modelling.csv"
```

### Run
```powershell
python churn_prediction.py
```

### Output
- Dataset shape, missing values, churn distribution
- Accuracy, confusion matrix, and classification report for both models
- Feature importance ranking from the Random Forest model

---

## 2. SMS Spam Classifier (`predict.py`)

Classifies new SMS messages as `SPAM` or `HAM` (not spam) using a model
already trained and saved as `best_model.joblib`.

### Requirements
- Python 3.12
- Packages: `joblib`, `scikit-learn`
- `spam_classifier.py` must be in the same folder (defines `clean_text`,
  used to unpickle the model's TF-IDF preprocessor)
- `best_model.joblib` must be in the same folder as `predict.py`

### Run

Classify a single custom message:
```powershell
python predict.py "Congratulations! You've won a free ticket, call now!"
```

Or run with no arguments to see built-in demo examples:
```powershell
python predict.py
```

### Output
A table with each message's predicted label (`SPAM`/`HAM`), a confidence
score, and the message text.

---

## Common Errors & Fixes

**`FileNotFoundError: No such file or directory: 'xyz.csv'` or `'xyz.joblib'`**
The file isn't in the folder Python is currently running from. Either:
- `cd` into the folder containing the script and data file before running, e.g.:
  ```powershell
  cd "C:\Users\np151\Downloads\taxt 4"
  python predict.py
  ```
- Or use the full absolute path in the script (already done in `predict.py`,
  which auto-resolves paths relative to its own location).

**Pasting Python code directly into PowerShell gives "not recognized" errors**
PowerShell does not understand Python syntax. Save your code in a `.py` file
and run it with `python filename.py` — don't paste Python lines directly into
the PowerShell prompt.

**Tip:** In VS Code, use `File → Open Folder...` to open the folder containing
your scripts and data files. This makes the built-in terminal start in the
correct location automatically, avoiding most path issues above.
