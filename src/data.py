"""Load both lenders, define the acquirer (A = Lending Club) schema, the acquired lender's
native (B = Prosper) schema, and the documented mapping B -> A used in the integration."""
import os
import numpy as np
import pandas as pd

DATA = os.environ.get("DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))

# acquirer schema (A): the target every migrated record must fit
A_FEATURES = ["credit_score", "dti", "annual_income", "income_verified", "inq_6m", "open_accounts",
              "total_accounts", "revol_balance", "revol_util", "delinq_2y", "public_records",
              "bankruptcies", "mortgage_accounts", "credit_history_years", "emp_length_years",
              "home_owner", "loan_amount", "term_60", "debt_consolidation"]

# how each A field is filled for the acquired book (B -> A mapping document)
MAPPING_STATUS = {
    "credit_score": "exact", "annual_income": "exact",
    "dti": "redefined",              # lenders compute DTI differently (housing payment, stated vs verified income)
    "income_verified": "redefined",  # A: lender verified income; B: borrower says income is verifiable
    "inq_6m": "exact", "open_accounts": "exact", "revol_balance": "exact",
    "public_records": "redefined",   # A: no time window; B: past 10 years
    "credit_history_years": "exact", "home_owner": "exact", "loan_amount": "exact", "term_60": "exact",
    "debt_consolidation": "exact", "emp_length_years": "exact",
    "total_accounts": "redefined",   # B counts credit lines opened in the past 7 years only
    "revol_util": "redefined",       # B reports bankcard utilisation, not all revolving credit
    "delinq_2y": "redefined",        # B reports delinquencies in the past 7 years, not 2
    "bankruptcies": "absent",        # no B source field
    "mortgage_accounts": "absent",   # no B source field
}

# acquired lender's own (native) schema, used by its pre-merger model
B_FEATURES = ["credit_score", "dti", "annual_income", "income_verified", "inq_6m", "total_inquiries",
              "current_delinquencies", "amount_delinquent", "delinq_7y", "public_records_10y",
              "public_records_12m", "open_credit_lines", "current_credit_lines", "total_lines_7y",
              "open_revolving_accounts", "revol_balance", "bankcard_util", "available_bankcard_credit",
              "trades_never_delinq_pct", "trades_opened_6m", "credit_history_years", "emp_length_months",
              "home_owner", "loan_amount", "term_60", "debt_consolidation"]

# adverse-action reason concepts (the reason a consumer would read), for both schemas
CONCEPT = {
    "credit_score": "Credit score", "dti": "Debt-to-income", "annual_income": "Income",
    "income_verified": "Income", "inq_6m": "Recent inquiries", "total_inquiries": "Recent inquiries",
    "trades_opened_6m": "Recently opened accounts",
    "delinq_2y": "Delinquency", "current_delinquencies": "Delinquency", "amount_delinquent": "Delinquency",
    "delinq_7y": "Delinquency", "trades_never_delinq_pct": "Delinquency",
    "public_records": "Public records", "public_records_10y": "Public records",
    "public_records_12m": "Public records", "bankruptcies": "Public records",
    "revol_util": "Revolving utilization", "bankcard_util": "Revolving utilization",
    "revol_balance": "Revolving balances", "available_bankcard_credit": "Revolving utilization",
    "open_accounts": "Number of accounts", "total_accounts": "Number of accounts",
    "open_credit_lines": "Number of accounts", "current_credit_lines": "Number of accounts",
    "total_lines_7y": "Number of accounts", "open_revolving_accounts": "Number of accounts",
    "mortgage_accounts": "Number of accounts",
    "credit_history_years": "Length of credit history", "emp_length_years": "Length of employment",
    "emp_length_months": "Length of employment", "home_owner": "Housing status",
    "loan_amount": "Amount requested", "term_60": "Loan term", "debt_consolidation": "Loan purpose",
}


def _emp_years_lc(s):
    s = s.fillna("")
    out = s.str.extract(r"(\d+)")[0].astype(float)
    out[s.str.startswith("<")] = 0.5
    out[s.eq("")] = np.nan
    return out


def load_lending_club():
    d = pd.read_csv(f"{DATA}/lending_club_sample.csv", low_memory=False)
    issue = pd.to_datetime(d.issue_d, format="%b-%Y")
    ecl = pd.to_datetime(d.earliest_cr_line, format="%b-%Y", errors="coerce")
    A = pd.DataFrame({
        "credit_score": (d.fico_range_low + d.fico_range_high) / 2,
        "dti": d.dti.where(d.dti >= 0),
        "annual_income": d.annual_inc,
        "income_verified": (d.verification_status != "Not Verified").astype(float),
        "inq_6m": d.inq_last_6mths,
        "open_accounts": d.open_acc,
        "total_accounts": d.total_acc,
        "revol_balance": d.revol_bal,
        "revol_util": d.revol_util,
        "delinq_2y": d.delinq_2yrs,
        "public_records": d.pub_rec,
        "bankruptcies": d.pub_rec_bankruptcies,
        "mortgage_accounts": d.mort_acc,
        "credit_history_years": (issue - ecl).dt.days / 365.25,
        "emp_length_years": _emp_years_lc(d.emp_length),
        "home_owner": d.home_ownership.isin(["MORTGAGE", "OWN"]).astype(float),
        "loan_amount": d.loan_amnt,
        "term_60": d.term.str.contains("60").astype(float),
        "debt_consolidation": (d.purpose == "debt_consolidation").astype(float),
    })
    y = (d.loan_status == "Charged Off").astype(int).to_numpy()
    meta = pd.DataFrame({"year": issue.dt.year})
    return A[A_FEATURES], y, meta


def load_prosper():
    d = pd.read_csv(f"{DATA}/prosperLoanData.csv", low_memory=False)
    d = d[d.LoanStatus.isin(["Completed", "Chargedoff", "Defaulted"])].reset_index(drop=True)
    y = d.LoanStatus.isin(["Chargedoff", "Defaulted"]).astype(int).to_numpy()
    orig = pd.to_datetime(d.LoanOriginationDate)
    frl = pd.to_datetime(d.FirstRecordedCreditLine, errors="coerce")
    hist = (orig - frl).dt.days / 365.25
    score = (d.CreditScoreRangeLower + d.CreditScoreRangeUpper) / 2
    dti = d.DebtToIncomeRatio * 100
    inc = d.StatedMonthlyIncome * 12
    B = pd.DataFrame({
        "credit_score": score, "dti": dti, "annual_income": inc,
        "income_verified": d.IncomeVerifiable.astype(float),
        "inq_6m": d.InquiriesLast6Months, "total_inquiries": d.TotalInquiries,
        "current_delinquencies": d.CurrentDelinquencies, "amount_delinquent": d.AmountDelinquent,
        "delinq_7y": d.DelinquenciesLast7Years, "public_records_10y": d.PublicRecordsLast10Years,
        "public_records_12m": d.PublicRecordsLast12Months, "open_credit_lines": d.OpenCreditLines,
        "current_credit_lines": d.CurrentCreditLines, "total_lines_7y": d.TotalCreditLinespast7years,
        "open_revolving_accounts": d.OpenRevolvingAccounts, "revol_balance": d.RevolvingCreditBalance,
        "bankcard_util": d.BankcardUtilization * 100, "available_bankcard_credit": d.AvailableBankcardCredit,
        "trades_never_delinq_pct": d["TradesNeverDelinquent (percentage)"] * 100,
        "trades_opened_6m": d.TradesOpenedLast6Months, "credit_history_years": hist,
        "emp_length_months": d.EmploymentStatusDuration, "home_owner": d.IsBorrowerHomeowner.astype(float),
        "loan_amount": d.LoanOriginalAmount, "term_60": (d.Term == 60).astype(float),
        "debt_consolidation": (d["ListingCategory (numeric)"] == 1).astype(float),
    })
    # B -> A mapping, as written in the integration's mapping document
    A = pd.DataFrame({
        "credit_score": score, "dti": dti, "annual_income": inc, "income_verified": B.income_verified,
        "inq_6m": B.inq_6m, "open_accounts": B.open_credit_lines,
        "total_accounts": B.total_lines_7y,      # redefined: 7-year window
        "revol_balance": B.revol_balance,
        "revol_util": B.bankcard_util,           # redefined: bankcard only
        "delinq_2y": B.delinq_7y,                # redefined: 7-year window
        "public_records": B.public_records_10y,
        "bankruptcies": np.nan,                  # absent
        "mortgage_accounts": np.nan,             # absent
        "credit_history_years": hist,
        "emp_length_years": (B.emp_length_months / 12).clip(upper=10),
        "home_owner": B.home_owner, "loan_amount": B.loan_amount, "term_60": B.term_60,
        "debt_consolidation": B.debt_consolidation,
    })
    meta = pd.DataFrame({"year": orig.dt.year, "post2009": (orig >= "2009-07-01").astype(int)})
    return B[B_FEATURES], A[A_FEATURES], y, meta


if __name__ == "__main__":
    XA, yA, mA = load_lending_club()
    XB, XBA, yB, mB = load_prosper()
    print("LC", XA.shape, yA.mean().round(3), mA.year.min(), mA.year.max())
    print("Prosper", XB.shape, yB.mean().round(3), mB.year.min(), mB.year.max(), "post2009", mB.post2009.mean().round(3))
    print("\nmissing share, LC (A):\n", XA.isna().mean().round(3).to_string())
    print("\nmissing share, Prosper mapped to A:\n", XBA.isna().mean().round(3).to_string())
    print("\nmissing share, Prosper native (B):\n", XB.isna().mean().round(3).to_string())
    print("\nmedians A vs mapped B:\n", pd.DataFrame({"LC": XA.median(), "ProsperA": XBA.median()}).round(2).to_string())
