# Banking Data Mining in R

Can a decision tree or a random forest do better than always predicting the most common loan decision? This project compares both models on a small banking dataset, then uses the same records to explore customer segments, numeric scores and review sentiment.

[Dataset](Project_datasets/banking_realistic.csv) · [Full R analysis](analysis/banking_project_full.R) · [Exploratory notebook](analysis/banking_analysis.Rmd)

## What the data shows

The CSV contains **100 customers and 9 columns**. Each row includes a customer ID, date, age, income, expenditure, score, loan status, spending category and review.

| Check | Observed in the CSV | Why it matters |
| --- | --- | --- |
| Loan decisions | 62 rejected, 38 approved | Predicting rejection every time gets 62% accuracy on the full dataset and misses every approval. |
| Missing values | 5 in `Income` and 5 in `Expenditure` | The script fills each gap with the median of its column. |
| Customer IDs | 100 distinct IDs | Each customer contributes one record. |
| Reviews | 27 Average, 27 Bad, 23 Excellent, 23 Good | Sentiment analysis here counts short labels, so it offers little evidence about longer reviews. |

To check the class counts before fitting a model, run this in R from the repository root. It uses only base R.

```r
bank <- read.csv("Project_datasets/banking_realistic.csv")
table(bank$LoanStatus)
colSums(is.na(bank))
```

## Run the analysis

You need R, internet access for the initial package installation and a writable R library. Download the repository or clone it from a terminal.

```bash
git clone https://github.com/khalil-al-khawlani/banking-data-mining.git
cd banking-data-mining
Rscript --vanilla analysis/banking_project_full.R
```

In **RStudio or Posit Cloud**, open a fresh R session in the repository root and run the following instead. The script clears the current R workspace and installs missing packages from CRAN.

```r
stopifnot(file.exists("Project_datasets/banking_realistic.csv"))
source("analysis/banking_project_full.R")
```

> **Run the main script directly.** The `run_all.R` wrapper loads `packages.R`, which contains a Pandoc shell command that R cannot parse. The main script handles its own dependencies.

## Where to find the results

The script creates `analysis/outputs/` for tables and model summaries, and `analysis/plots/` for figures. Start with the two confusion matrices and compare how many approved applications each model classifies as rejected.

| Question | Method | Files to inspect |
| --- | --- | --- |
| How do income and spending vary? | Distributions, correlations and monthly totals | `income_vs_expenditure.png`, `correlation_matrix.csv`, `monthly_summary.csv` |
| Which model predicts loan status better? | Decision tree and a 200-tree random forest using age, income, expenditure, score and category | `tree_confusion.txt`, `rf_confusion.txt`, `decision_tree.png` |
| How does the forest perform across folds? | Five-fold cross-validation and ROC analysis | `rf_cv_results.csv`, `rf_cv_auc.csv`, `rf_cv_roc.png` |
| How well do age, income and expenditure explain `Score`? | Linear regression with test RMSE printed in the console | `linear_model_summary.txt` |
| Which customers have similar profiles? | K-means on standardized age, income, expenditure and score | `kmeans_clusters.png`, `cluster_loanstatus_table.csv` |
| Which reviews contain positive or negative words? | Word matching with the Bing sentiment lexicon | `reviews_sentiment.csv`, `review_wordcloud.png` |

## How to interpret the results

- **Compare like with like.** The 62% figure describes the whole CSV. For a fair comparison, calculate the majority-class baseline on the same test records used by the models.
- **Treat performance estimates as exploratory.** The sample is small, and the script fills missing values before splitting the data. For a stricter evaluation, estimate the medians on each training split and apply them to its held-out records.
- **Check the cluster count.** The script tries two through six clusters and picks the lowest within-cluster sum of squares. This tends to favor larger values of *k*. Inspect the groups before assigning them business meaning.

This is an educational analysis of recorded loan outcomes. It has not been validated for real lending decisions.
