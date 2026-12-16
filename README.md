# COE305 – Machine Learning: Cross-Validation, Feature Selection, PCA, K-Means and Ensembles

Practical Project I for COE305 (Machine Learning), İstinye University, Fall 2026–2027.
Five tasks on two UCI datasets, with a leakage-free experimental setup throughout.

**Author:** Mert Can Yıldırım · Practical Project II: [coe305-ml-project](https://github.com/canyy06/coe305-ml-project)

| Task | Dataset | Topic |
|---|---|---|
| 1 | Spambase | Cross-validation: K-fold vs. stratified K-fold, K = 3/5/10, repeated CV, effect of data order |
| 2 | Spambase | Feature selection: χ² and ANOVA F filters, embedded L1 logistic regression |
| 3 | Spambase | Feature extraction with PCA, scaling, feature selection → PCA |
| 4 | Wholesale Customers | K-Means: scaling, choosing K, PCA visualisation, cluster profiles |
| 5 | Spambase | Decision tree, Random Forest, AdaBoost, XGBoost; pruning, tuning, feature selection and PCA with ensembles |

## Main findings

- Stratified, shuffled 5-fold cross-validation was about twice as stable as a single train/test split; without shuffling, the class-sorted file dropped the K = 3 estimate to 0.747, with one fold at 0.606.
- An embedded L1 selector kept the tree's accuracy with 10 of 57 features; the filter methods needed about 30.
- High variance is not the same as class information: PCA results depended as much on preprocessing (log transform) as on the number of components.
- After log1p + min-max scaling, K-Means found two stable customer groups that match the real Horeca/Retail distinction.
- Ensembles reached about 0.95–0.96 test accuracy against about 0.92 for a single decision tree; cost-complexity pruning gave a smaller tree that also generalised slightly better.

## Repository contents

| File | Content |
|---|---|
| `COE305_Project1.ipynb` | Complete code with executed outputs, figures and observations |
| `COE305_Project1_Report.pdf` | 14-page report: setup, results, discussion and conclusion |
| `requirements.txt` | Python packages |

## Method

- One stratified 75 % / 25 % train/test split (seed 2026) shared by all classification experiments.
- All model and parameter choices made by cross-validation on the training set; the test set used once, for the final numbers.
- Scaling, feature selection and PCA always inside a scikit-learn `Pipeline`, so they are re-fitted in every training fold.
- Fixed seeds everywhere; the notebook reproduces every number in the report.

## Running the notebook

The datasets are not included. Download them from the UCI Machine Learning Repository and put these files next to the notebook:

- `spambase.data` and `spambase.names` – [Spambase](https://archive.ics.uci.edu/dataset/94/spambase) (Hopkins et al., 1999, doi:10.24432/C53G6X)
- `Wholesale customers data.csv` – [Wholesale Customers](https://archive.ics.uci.edu/dataset/292/wholesale+customers) (Cardoso, 2013, doi:10.24432/C5030X)

```bash
pip install -r requirements.txt
jupyter notebook COE305_Project1.ipynb
```

Tested with Python 3, scikit-learn 1.9 and XGBoost 3.4.
