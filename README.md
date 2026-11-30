# shopper-intent

Predicting whether an online store visit ends in a purchase, from browsing behaviour only
(pages viewed, time spent, bounce/exit rates, month, visitor type).

Most of the work is in [notebooks/analysis.ipynb](notebooks/analysis.ipynb). `src/train.py` reruns everything
and saves the figures.

## Results

20% held-out test set (2,466 sessions, stratified):

| model | accuracy | precision | recall | F1 | PR-AUC |
|---|---|---|---|---|---|
| always "no" | 0.845 | 0 | 0 | 0 | 0.155 |
| logistic regression | 0.861 | 0.535 | 0.788 | 0.637 | 0.644 |
| decision tree (depth 5) | 0.835 | 0.482 | 0.853 | 0.616 | 0.638 |
| random forest | 0.865 | 0.543 | 0.801 | 0.647 | 0.715 |

The random forest catches about 80% of buyers, and a bit more than half of the people it flags actually buy.

<img src="figures/pr_curves.png" width="460"> <img src="figures/confusion_matrix.png" width="340">

## Notes

**Accuracy is useless here.** Only 15.5% of visits end in a purchase, so predicting "no" every time
gives 84.5% accuracy and zero buyers found. That's why the table focuses on precision/recall and PR-AUC.

**PageValues carries the model.** It's a Google Analytics metric (average value of the pages a visitor saw
before buying) and it gets almost half of the random forest's importance.

<img src="figures/feature_importance.png" width="460">

When I dropped it, PR-AUC roughly halved (0.715 → 0.358 for the forest, 0.644 → 0.317 for logistic regression).
PageValues only goes up once someone has reached pages that usually lead to sales, so the model is good
at predicting late in a visit and much weaker early on.

**Other things from the data:**
- High exit rates and little time on product pages are the strongest "won't buy" signals after PageValues.
- November has the highest buyer rate (25%), February the lowest (2%).
- New visitors buy more often than returning ones (25% vs 14%), which surprised me.

## Setup

- Counts and durations are skewed, so I log-transform and scale them.
- Month, browser, region, OS and traffic type are one-hot encoded. They're stored as numbers but they're
  really IDs.
- 80/20 stratified split, `random_state=42`.
- `class_weight="balanced"` on all models because of the imbalance.

## Run

```bash
git clone https://github.com/gabilov/shopper-intent.git
cd shopper-intent
pip install -r requirements.txt
python src/train.py
jupyter notebook notebooks/analysis.ipynb
```

## Data

Sakar, C. & Kastro, Y. (2018). Online Shoppers Purchasing Intention Dataset. UCI Machine Learning Repository.
https://doi.org/10.24432/C5F88Q (CC BY 4.0). 12,330 sessions, one year, one store.

Original paper: Sakar et al., Neural Computing and Applications (2019).
