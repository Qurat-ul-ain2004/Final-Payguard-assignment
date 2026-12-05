[README.md](https://github.com/user-attachments/files/35918967/README.md)
# PayGuard: Fraud Detection and Complaint Triage

PayGuard is a fictional payments company. The question is not only whether these systems can be built, but whether they are worth doing and can be trusted. The full recommendation is in [PARTC_MEMO.pdf](PARTC_MEMO.pdf).

## Decisions

| Area | Decision | Main evidence |
| --- | --- | --- |
| Fraud detection | Shadow-mode test; no automatic blocking | 39 of 52 test frauds caught; estimated cost 2,622 against 6,169 doing nothing |
| Complaint triage | Not ready to decide who gets human review | 55 of 60 sent to a human, 2 needed cases still missed |

## Fraud detection

Data: Kaggle Credit Card Fraud Detection (284,807 transactions, 492 frauds). Split by time: 70% train, 15% validation, 15% test. `Time` is used for ordering only.

Validation average precision: Naive Bayes 4.96%, Logistic Regression 83.97%, Random Forest 87.37%.

Test result at threshold 0.12 (Random Forest), covering about 6 hours of transactions:

| Measure | Result |
| --- | ---: |
| Precision / recall | 78.0% / 75.0% |
| Recall, 95% range | 62.7% to 86.7% |
| Average precision | 77.36% |
| Frauds caught / missed | 39 / 13 |
| Fraud amount caught / missed | 3,796.48 / 2,372.40 |
| Alerts | 50 |
| Analyst hours (assumed 5 minutes each) | 4.2 |
| Cost doing nothing | 6,168.88 |
| Cost with model (assumed 5 per alert) | 2,622.40 |
| Estimated net benefit | 3,546.48 |

Amounts have no stated currency and are exposure, not confirmed loss. The benefit assumes flagged frauds can be stopped.

**Threshold:** chosen on validation as missed fraud amount plus review cost for every alert. 0.12 was best for review costs of 1, 5, 10 and 25, and 0.28 for 50. At a cost of 5, validation cost was 419.08 (Random Forest), 746.55 (Logistic Regression) and 8,397.70 (no alerts).

**Stability:** missed amount was 164.08 on validation and 2,372.40 on test. The three largest missed test frauds make up 88% of it, and the 95% range for missed amount is 240.91 to 5,369.53.

**Naive Bayes:** average precision of 4.96% is far above random ranking (0.13%) but far below the other models.

The test set was also seen in an earlier version of this work, so it is not a completely fresh test. Full output is in `fraud_detection/results/`.

## Complaint triage

Data: 400 sampled CFPB complaints; 100 processed with GPT-OSS-20B on Groq; 60 of them labelled by hand, all successfully processed.

| Approach | Review cases caught | Precision | Sent to a human |
| --- | ---: | ---: | ---: |
| Send everything | 44 of 44 | 73.3% | 60 of 60 |
| Keyword list only | 16 of 44 | 84.2% | 19 of 60 |
| LLM only | 42 of 44 | 76.4% | 55 of 60 |
| LLM + rules | 42 of 44 | 76.4% | 55 of 60 |

The system barely reduces human workload, and the rules added nothing to the LLM on this set. Review recall is 95.45% (95% range about 85% to 99%). Routing accuracy is 61.67% (37 of 60; range about 49% to 73%) against 43.33% for always guessing billing/refunds. Part of the error comes from categories that do not line up: 15 complaints labelled billing/refunds were classed as loans, debt collection or credit reporting, which map to general support.

**Run-to-run variation:** an earlier run with the same prompt and keywords caught 40 of 44 review cases and routed 35 of 60 correctly. This run caught 42 and routed 37.

Missed in this run: 19340276 and 18920084 (explained in the memo). No prompt or keyword was changed in response, because that would tune on the evaluation set.

Limits: small sample, labels not independently checked, and no written labelling rules recorded for these 60 (see `LABELLING_RULES_DRAFT.md` for future labelling).

**API cost:** measured average of 643 input and 392 output tokens per complaint. At $0.075 and $0.30 per million tokens this is about $8.29 per 50,000 complaints. Confirm the price before budgeting. Human review time is not included.

Privacy: complaint text goes to Groq, outside the country. Do not send real PayGuard customer data.

## Setup

Python 3.12 or newer.

```bash
pip install -r requirements.txt
```

Data files (not in the repository), placed in `data/`:

- `creditcard.csv` from the Kaggle Credit Card Fraud Detection dataset.
- `CCDB_Export_15_January_2026_through_February_2026.csv` from the CFPB Consumer Complaint Database. Needed only to rebuild the sample; `cfpb_sample_400.csv` is included.

### Fraud

```bash
python fraud_detection/train.py
python fraud_detection/predict.py
```

`predict.py` scores held-out test transactions. It is not a live integration.

### Complaint triage

Evaluate the saved results (no API key needed):

```bash
python complain_triage/evaluate_triage.py
```

To call the model again, put `GROQ_API_KEY` in a local `.env` file:

```bash
python complain_triage/batch_triage.py --fresh
python complain_triage/evaluate_triage.py
```

`--fresh` keeps a backup of earlier results. A new run can change the figures above. `prepare_data.py` rebuilds the sample. `create_labeling_sheet.py` will not overwrite existing labels.

## What was cut

Automatic blocking and complaint handling, heavy tuning, ensembles beyond Random Forest, LLM fine-tuning, a user interface, and processing all 400 complaints.

## AI usage

See [AI_USAGE.md](AI_USAGE.md).
