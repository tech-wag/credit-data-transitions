# Credit data transitions: calibration and adverse-action reason stability

Code for the paper *"When the Data Changes Underneath: Calibration and Adverse-Action Reason Stability Across Credit Data Transitions"* (A. Guruprakash, 2026).

The study simulates a lender moving an acquired loan book onto its own data schema. Lending Club plays the acquirer and Prosper the acquired lender. It measures what happens to calibration, approve/deny decisions and the principal reasons given to denied applicants, including **phantom reasons**: reasons driven by a field the applicant's file never had.

## Data (public, not included)

| File | Source |
|---|---|
| `data/lending_club_sample.csv` | Kaggle `wordsforthewise/lending-club`, file `accepted_2007_to_2018Q4.csv`; 200,000 finished loans. `src/make_lc_sample.py` draws a sample of the same size and filters; the exact rows used in the paper were not recorded, so a fresh draw reproduces the results up to sampling variation |
| `data/prosperLoanData.csv` | Kaggle `henryokam/prosper-loan-data` |

Set `DATA_DIR` to use another folder.

## Run

```bash
pip install -r requirements.txt          # needs gcc for the TreeSHAP library (built on first use)
cd src
OMP_NUM_THREADS=2 python experiment.py 1,2,3,4,5 main      # main study, deny rate 30%
DENY_RATE=0.2 python experiment.py 1,2,3 main              # robustness
DENY_RATE=0.4 python experiment.py 1,2,3 main
python experiment.py 1,2,3,4,5 post2009                    # Prosper loans from July 2009 only
python lc_floor.py                                          # refit noise floor on the acquirer's book
python collect_numbers.py && python figures.py
python verify_treeshap.py                                   # TreeSHAP vs brute-force Shapley values
```

Each seed takes about 3 to 5 minutes on two CPU cores. Results are written to `results/` as one JSON file per seed.

## Files

- `src/data.py`: both schemas, the mapping document (`MAPPING_STATUS`: exact / redefined / absent) and the reason-concept map.
- `src/experiment.py`: scenarios S0 to S3, the refit and acquirer-schema baselines, three reason methods, all metrics.
- `src/treeshap.c`, `src/shapfast.py`: exact path-dependent TreeSHAP for scikit-learn `HistGradientBoostingClassifier`, checked against brute-force Shapley values.
- `src/collect_numbers.py`, `src/figures.py`: the numbers quoted in the paper, and the figures.
- `src/verify_treeshap.py`: checks the C TreeSHAP against brute-force Shapley values.

## License

MIT. The datasets keep their own terms.
