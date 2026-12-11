"""
Train all models, evaluate them, and save them to models/.

Run from the project folder:
    python src/train.py                             # 5-fold cross-validation + hold-out test
    python src/train.py --no-cv                     # faster, hold-out only
    python src/train.py --with-reviews              # also learn from staff-reviewed tickets
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import DATA_FILE, MODEL_DIR, load_data, train_and_evaluate  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--data", default=DATA_FILE)
parser.add_argument("--no-cv", action="store_true")
parser.add_argument("--with-reviews", action="store_true",
                    help="add tickets confirmed or corrected in the app to the training set")
args = parser.parse_args()

start = time.time()
df = load_data(args.data)
print(f"Loaded {len(df):,} tickets, {df['Topic_group'].nunique()} categories")

extra = None
if args.with_reviews:
    from history import reviewed_examples
    extra = reviewed_examples()

best = train_and_evaluate(df, cv_folds=0 if args.no_cv else 5, extra=extra)
print(f"\nBest model: {best}")
print(f"Saved to {MODEL_DIR} in {time.time() - start:.0f}s")
