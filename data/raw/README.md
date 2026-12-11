# Raw data

The dataset is not stored in this repository. Download it from Kaggle and put it here.

1. Open the IT Service Ticket Classification Dataset by adisongoh on Kaggle:
   https://www.kaggle.com/datasets/adisongoh/it-service-ticket-classification-dataset
2. Sign in and download `all_tickets_processed_improved_v3.csv`.
3. Save it in this folder, so the path is:

```
data/raw/all_tickets_processed_improved_v3.csv
```

Expected contents: 47,837 rows, two columns, `Document` (preprocessed ticket text) and
`Topic_group` (one of 8 categories). `src/pipeline.py` reads the file from this path
(`DATA_FILE`), and both the notebook and `python src/train.py` need it.

The CSV is excluded by `.gitignore`. Check the licence on the Kaggle page before committing it.
