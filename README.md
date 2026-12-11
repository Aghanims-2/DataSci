# Predicting IT Service Desk Ticket Categories

Supervised machine learning that reads the free-text description of an IT service desk ticket and predicts which of eight support categories it belongs to. It also tests how much of ticket triage can be automated safely by sending low-confidence predictions to a person for review.

**Course:** COPE0683X Introduction to Data Science, College of Information Technology, University of Negros Occidental–Recoletos, Inc. (SY 2026–2027)
**Section / Group:** K44 / TSB
**Members:** Jalen Ruth Trujillo, Emmanuel Seballos, Daniel Berhamen**Instructor:** Mr. Maxil S. Urocay, MSCS candidate

## Overview

| | |
|---|---|
| Data | 47,837 anonymized IT support tickets, 8 categories (Kaggle) |
| Features | TF-IDF on words and two-word phrases (up to 50,000 features) |
| Models | Majority-class baseline, Multinomial Naive Bayes (baseline), Logistic Regression, Linear SVM (calibrated) |
| Validation | Stratified 80/20 split (seed 42) + 5-fold stratified cross-validation on the training set |
| Main metric | Macro-averaged F1 (the classes are imbalanced, 7.7 : 1) |
| Statistics | Kruskal-Wallis (ticket length by category), chi-square (term vs. category) |
| Prototype | Streamlit app: single and batch classification with confidence-based routing, model performance, data exploration |

### Key results (held-out test set, 9,568 tickets)

| Model | Accuracy | Macro F1 | CV macro F1 (mean ± sd) |
|---|---|---|---|
| Majority-class baseline | 28.47% | 5.54% | n/a |
| Naive Bayes (baseline) | 80.28% | 79.42% | 78.47% ± 0.89 |
| Logistic Regression | 85.46% | 85.71% | 85.17% ± 0.42 |
| **Linear SVM (best)** | **86.25%** | **86.51%** | 85.93% ± 0.55 |

Confidence-based routing with the Linear SVM: at a 0.60 threshold, 83.6% of test tickets are routed automatically with 92.6% accuracy, and the remaining 16.4% go to staff review. The weakest category is Administrative rights (F1 0.786), and the most common confusion is between HR Support and Hardware.

These figures come from one historical, anonymized dataset from a single organization. They are not a guarantee of performance on another service desk's tickets.

## Folder structure

```
.
├── README.md
├── requirements.txt
├── environment.yml
├── app.py                     # Streamlit prototype
├── notebooks/
│   └── midterm_workflow.ipynb   # full workflow: EDA, statistics, models, error analysis, routing
├── src/
│   ├── pipeline.py            # shared settings: data path, TF-IDF, model definitions, training, coverage curve
│   ├── train.py               # trains, evaluates and saves all models to models/
│   └── history.py             # SQLite classification history and staff review
├── data/
│   ├── raw/                   # put all_tickets_processed_improved_v3.csv here (see "Data")
│   └── history.db             # created by the app at runtime (do not commit)
├── models/                    # created by src/train.py: *.joblib, eval_data.joblib, metrics.json
└── figures/                   # created by the notebook: fig1 to fig5 PNGs
```

## Data

- **Dataset:** IT Service Ticket Classification Dataset, file `all_tickets_processed_improved_v3.csv`
- **Source:** Kaggle, adisongoh (n.d.), https://www.kaggle.com/datasets/adisongoh/it-service-ticket-classification-dataset
- **Origin:** a support-ticket classification proof of concept by Microsoft's Commercial Software Engineering team and Endava, released in anonymized form (Żak & Glavota, n.d.).
- **Columns:** `Document` (preprocessed ticket text) and `Topic_group` (category, the target).
- **Categories:** Hardware, HR Support, Access, Miscellaneous, Storage, Purchase, Internal Project, Administrative rights.
- **Privacy:** the text was anonymized by the publisher and contains no names or email addresses.

### How to get the data

1. Sign in to Kaggle and open the dataset page above.
2. Download `all_tickets_processed_improved_v3.csv`.
3. Save it as `data/raw/all_tickets_processed_improved_v3.csv`.

The CSV is not committed to this repository; see `data/raw/README.md`.

## Setup

Requires Python 3.11 or newer (pandas 3 needs it).

```bash
git clone https://github.com/<your-account>/ids-ticket-classifier.git
cd ids-ticket-classifier
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Or with conda: `conda env create -f environment.yml && conda activate ids-tickets`

## How to run

Run every command from the project root.

**1. Reproduce the analysis (notebook)**

```bash
jupyter notebook notebooks/midterm_workflow.ipynb
```

Run all cells in order. The notebook loads the data, validates it, runs the EDA and statistical tests, trains and compares the models, runs 5-fold cross-validation, analyses errors, and builds the automation curve. Figures are saved to `figures/`. A fixed seed (42) makes the results reproducible.

**2. Train and save the models for the app**

```bash
python src/train.py              # 5-fold cross-validation + hold-out test
python src/train.py --no-cv      # faster, hold-out test only
python src/train.py --with-reviews   # also learn from tickets confirmed or corrected in the app
```

This writes the three model pipelines, `eval_data.joblib` and `metrics.json` to `models/`.

**3. Launch the prototype**

```bash
streamlit run app.py
```

Requires the models from step 2. Predictions below the confidence threshold (set in the sidebar) are flagged "Needs review" for a staff member. `src/history.py` provides the SQLite history and staff-review store (`data/history.db`) used by `python src/train.py --with-reviews`.

## Limitations and responsible use

- The data comes from one organization and is in English only, so categories and vocabulary may not match other service desks.
- Predictions are suggestions. Low-confidence tickets go to a person, and staff can correct any prediction.
- Smaller categories, especially Administrative rights, are classified less reliably.
- The prototype is an academic demonstration without user accounts or integration with a real ticketing system.

## References

adisongoh. (n.d.). *IT service ticket classification dataset* [Data set]. Kaggle. https://www.kaggle.com/datasets/adisongoh/it-service-ticket-classification-dataset

Żak, K., & Glavota, F. (n.d.). *Support tickets classification* [Computer software]. GitHub. https://github.com/karolzak/support-tickets-classification
