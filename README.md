# shopper-intent

**Will this visitor buy?** A beginner machine learning project that predicts whether an online store
visit ends in a purchase, using only browsing behaviour: pages viewed, time spent, bounce and exit rates.

Built with pandas and scikit-learn. Main walkthrough: [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb).

## Results

Test set: 2,466 sessions (20%, stratified), never seen during training.

| Model | Accuracy | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|---|
| Baseline (always "no") | 0.845 | 0.000 | 0.000 | 0.000 | 0.155 |
| Logistic regression | 0.861 | 0.535 | 0.788 | 0.637 | 0.644 |
| Decision tree (depth 5) | 0.835 | 0.482 | 0.853 | 0.616 | 0.638 |
| **Random forest** | **0.865** | **0.543** | **0.801** | **0.647** | **0.715** |

The random forest finds **80% of buyers**, and 54% of the visitors it flags really buy.

<img src="figures/pr_curves.png" width="480"> <img src="figures/confusion_matrix.png" width="360">

## What I learned

**1. Accuracy lies on imbalanced data.**
Only 15.5% of sessions end in a purchase. A "model" that always says *no* is 84.5% accurate
and finds zero buyers. That's why I report precision, recall and PR-AUC.

**2. One feature does most of the work.**
`PageValues` (a Google Analytics metric: the average value of pages seen before a purchase)
accounts for almost half of the random forest's feature importance.

<img src="figures/feature_importance.png" width="480">

Without it, performance halves:

| Model | PR-AUC with PageValues | PR-AUC without |
|---|---|---|
| Logistic regression | 0.644 | 0.317 |
| Random forest | 0.715 | 0.358 |

PageValues only grows once a visitor reaches pages that usually lead to sales, so the model
predicts *late* in a visit. Predicting early, to help a hesitant visitor, is much harder.

**3. UX signals.**
- High **exit rates** and little time on **product pages** are the clearest signs that a visit won't convert.
- **November** has the highest buyer rate (25%), **February** the lowest (2%).
- **New visitors** convert more often than returning ones in this store (25% vs 14%).

## Approach

1. **Explore** the class balance and how behaviour differs between buyers and non-buyers.
2. **Preprocess**:
   - log-transform skewed counts and durations, then scale them
   - one-hot encode categories (month, browser, region, and so on); they are IDs, not quantities
3. **Split** 80/20, stratified, so both sets keep the 15.5% buyer rate.
4. **Train** a baseline, logistic regression, decision tree and random forest. `class_weight="balanced"`
   makes missing a buyer cost as much as a false alarm.
5. **Evaluate** with precision, recall, F1 and PR-AUC on the held-out test set.
6. **Interpret** with feature importance, then retrain without the top feature.

## Run it

```bash
git clone https://github.com/gabilov/shopper-intent.git
cd shopper-intent
pip install -r requirements.txt
python src/train.py              # prints the results table, saves figures/ and results.json
jupyter notebook notebooks/analysis.ipynb
```

## Files

```
data/online_shoppers_intention.csv   12,330 sessions, 18 columns
src/shopper.py                       loading, preprocessing, models, metrics
src/train.py                         trains everything, saves figures
notebooks/analysis.ipynb             step-by-step walkthrough with charts
figures/                             saved plots
```

## Data

Sakar, C. & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset*. UCI Machine Learning Repository.
[doi:10.24432/C5F88Q](https://doi.org/10.24432/C5F88Q). License: CC BY 4.0.

Paper: Sakar, Polat, Katircioglu & Kastro, *Real-time prediction of online shoppers' purchasing intention
using multilayer perceptron and LSTM recurrent neural networks*, Neural Computing and Applications (2019).

Code: MIT © Kanan Gabilov
