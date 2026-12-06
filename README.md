# Milling Tool-Wear Monitor

Predict the flank wear **VB (mm)** of a milling tool (regression) and its **wear stage** Healthy / Worn / Severe
(classification) from sensor signals, with a web dashboard and prediction page.

## Quick start
```bash
pip install -r requirements.txt
# put the NASA mill.mat in this folder, then:
python train.py            # ~5-15 min; trains, validates, writes ./artifacts
python app.py              # open http://127.0.0.1:5000
```
`python train.py --no-tune` skips hyper-parameter tuning (faster).

## What is inside
| File | Purpose |
|---|---|
| `milling_project_clean.ipynb` | Notebook for exploration and plots |
| `milling_core.py` | Signal cleaning, features, leakage-safe preprocessing, model line-ups |
| `train.py` | Script version of the notebook: validates all models, tunes the best, saves artifacts |
| `app.py` | Flask backend + JSON API |
| `static/` | Frontend (HTML/CSS/JS, no external libraries, works offline) |

## Web app
* **Dashboard** – KPIs, predicted-vs-actual, wear curve per case, confusion matrix, per-stage scores,
  wear distribution, feature importance, residuals. All numbers are leave-one-case-out (honest) scores.
* **Predict** – upload a CSV of one run (columns `smcAC, smcDC, vib_table, vib_spindle, AE_table, AE_spindle`,
  ~9000 rows) plus depth of cut / feed / material; or pick a stored run. Returns VB, both stage estimates,
  classifier confidence, and signal plots. "Download example CSV" gives a correctly formatted file.
* **Models** – sortable comparison tables and bar charts for all models.

API: `GET /api/status`, `GET /api/report`, `POST /api/predict/sample`, `POST /api/predict/upload`.

## Algorithms
Regression: mean baseline, linear regression (closed form), linear regression (gradient descent), polynomial regression (degree 2),
k-NN, decision tree, bagging, AdaBoost, Random Forest, SVR, XGBoost (if installed).
Classification: majority baseline, logistic (softmax), Naive Bayes, LDA, QDA, k-NN, decision tree, bagging, AdaBoost,
Random Forest, SVC, XGBoost (if installed).
K-means and PCA are used in the notebook only, to explore the data.
All models are scored with leave-one-case-out validation; the best one is tuned and saved.

Retrain after changing scikit-learn versions (the saved `.joblib` is tied to the version that created it).
