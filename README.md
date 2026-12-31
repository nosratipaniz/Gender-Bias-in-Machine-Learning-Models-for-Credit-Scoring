# Gender Bias in Machine Learning Models for Bank Loan Approval

B.Sc. project, University of Tabriz
Author: Paniz Nosrati · Supervisor: Dr. Dariush Najarzadeh

This project asks whether credit-scoring models treat two applicant groups differently, and how much common bias-mitigation methods change that.

> **Important limitation: the "sex" variable is not reliable.**
> The notebook uses the original UCI *Statlog German Credit* documentation and labels `personal_status_sex == A92` as female and all other codes as male.
> [Grömping (2019)](https://www1.beuth-hochschule.de/FB_II/reports/Report-2019-004.pdf) showed that this code table is wrong: the A92 group mixes **non-single women with single men**, and the group documented as "male" includes **single women** (A94). Sex cannot be recovered from this dataset.
> Read "female" and "male" below as the **A92 group** and the **non-A92 group**. The results illustrate a fairness-evaluation workflow. They are **not** evidence of gender discrimination.

## Data

[Statlog (German Credit Data)](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data), UCI Machine Learning Repository, donated by Hans Hofmann, licensed under CC BY 4.0.

- 1,000 applications, 20 features, target: good / bad credit risk
- Group sizes: 310 (A92, labelled "female") and 690 (others, labelled "male")
- Share of good credit: 64.8% vs. 72.3%

## Method

1. **Models:** Logistic Regression, Random Forest, Histogram Gradient Boosting, Neural Network (MLP)
2. **Performance:** Accuracy, F1, ROC AUC
3. **Fairness** (with [Fairlearn](https://fairlearn.org)): demographic parity difference and ratio, equal opportunity difference, equalized odds difference, FPR difference
4. **Removing the sensitive column:** models with and without `personal_status_sex`
5. **Mitigation** (on Logistic Regression): Reweighing (pre-processing), Exponentiated Gradient (in-processing), Threshold Optimizer (post-processing)
6. **Proxy analysis:** can the group be predicted from the remaining features?

Data is split 70/30, stratified on the target. Comparisons in steps 4 and 5 are repeated over 30 random splits.

## Results

### Model performance and fairness (single split, seed 42)

| Model | Accuracy | F1 | AUC | DP diff | Equal opp. diff |
|---|---|---|---|---|---|
| Logistic Regression | 0.737 | 0.818 | 0.778 | 0.113 | 0.093 |
| Random Forest | 0.720 | 0.818 | 0.765 | 0.010 | 0.007 |
| Gradient Boosting | 0.730 | 0.817 | 0.740 | 0.024 | 0.007 |
| Neural Network | 0.667 | 0.795 | 0.588 | 0.047 | 0.063 |

The Neural Network approves over 90% of both groups, so its small gaps do not mean it is a good or fair model.

### With vs. without the sensitive column (mean over 30 splits)

| Model | Accuracy (with / without) | DP diff (with / without) |
|---|---|---|
| Logistic Regression | 0.748 / 0.748 | 0.108 / 0.056 |
| Random Forest | 0.745 / 0.748 | 0.091 / 0.057 |
| Gradient Boosting | 0.744 / 0.746 | 0.082 / 0.056 |
| Neural Network | 0.703 / 0.695 | 0.042 / 0.036 |

### Mitigation methods (mean ± std over 30 splits)

| Method | Accuracy | DP diff | Equal opp. diff | FPR diff |
|---|---|---|---|---|
| Baseline | 0.748 ± 0.017 | 0.108 ± 0.055 | 0.062 ± 0.043 | 0.138 ± 0.096 |
| Reweighing | 0.747 ± 0.018 | 0.068 ± 0.036 | 0.042 ± 0.029 | 0.102 ± 0.077 |
| Exponentiated Gradient | 0.744 ± 0.019 | 0.064 ± 0.036 | 0.041 ± 0.031 | 0.103 ± 0.063 |
| Threshold Optimizer | 0.747 ± 0.018 | 0.057 ± 0.040 | 0.038 ± 0.025 | 0.110 ± 0.086 |

![Accuracy vs. demographic parity difference](figures/fig0_tradeoff.png)

### Main observations

- Mitigation lowered the average gaps with almost no loss of accuracy.
- Variation between splits is large compared with the differences between methods, so no method is clearly best.
- Removing the sensitive column reduced the average gaps, but the group can still be partly predicted from other features (cross-validated AUC 0.68 ± 0.04).

![Proxy features](figures/fig7_proxies.png)

## How to run

```bash
pip install -r requirements.txt
```

Download `german.data` from the [UCI page](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data), place it next to the notebook, then run:

```bash
jupyter notebook projectnahai.ipynb
```

## Repository structure

```
├── projectnahai.ipynb   # analysis (code comments in Persian)
├── figures/             # plots from the notebook
├── requirements.txt
└── README.md
```

## References

- Hofmann, H. (1994). *Statlog (German Credit Data)*. UCI Machine Learning Repository. https://doi.org/10.24432/C5NC77
- Grömping, U. (2019). *South German Credit Data: Correcting a Widely Used Data Set*. Report 4/2019, Beuth University of Applied Sciences Berlin.
