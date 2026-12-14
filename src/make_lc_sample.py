"""Draw the Lending Club sample used in the study from Kaggle's accepted_2007_to_2018Q4.csv."""
import sys
import pandas as pd

COLS = ["loan_amnt", "term", "int_rate", "grade", "emp_length", "home_ownership", "annual_inc", "verification_status",
        "issue_d", "loan_status", "purpose", "addr_state", "dti", "delinq_2yrs", "earliest_cr_line", "fico_range_low",
        "fico_range_high", "inq_last_6mths", "open_acc", "pub_rec", "revol_bal", "revol_util", "total_acc", "mort_acc",
        "pub_rec_bankruptcies"]
src = sys.argv[1] if len(sys.argv) > 1 else "accepted_2007_to_2018Q4.csv"
d = pd.read_csv(src, usecols=COLS, low_memory=False)
d = d[d.loan_status.isin(["Fully Paid", "Charged Off"])]
d.sample(n=200_000, random_state=42).to_csv("../data/lending_club_sample.csv", index=False)
