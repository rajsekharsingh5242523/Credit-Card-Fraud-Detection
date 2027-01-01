# Credit Card Fraud Detection

An exploratory notebook comparing classification approaches for detecting fraudulent transactions in the Kaggle credit-card fraud dataset. This repository contains a notebook and an empty `index.html` placeholder; it is not a web application.

## At a glance

| Item | Current implementation |
|---|---|
| Format | Colab/Jupyter notebook stored as JSON without an `.ipynb` extension |
| Dataset | Kaggle `mlg-ulb/creditcardfraud`; downloaded at notebook runtime |
| Models | Logistic Regression, depth-limited Random Forest, and small Keras neural networks |
| Evaluation | Classification reports, with fraud-class precision, recall, and F1 |

## Notebook and dataset

Open the [Colab notebook](https://colab.research.google.com/drive/1Hef0-h3V7Rcgp7zrzbOdnCxb-9wUm76K?usp=sharing). The repository stores it as `fraud detection model` in notebook JSON format, without an `.ipynb` extension.

The notebook downloads the `mlg-ulb/creditcardfraud` dataset using the Kaggle CLI and reads `creditcardfraud.zip` with Pandas. The dataset is not included in this repository. Kaggle credentials are required for a fresh environment; provide your own `kaggle.json` securely and never commit it. The captured run showed the copy/chmod commands could not find `kaggle.json`, although the Kaggle CLI download subsequently succeeded in that environment.

The notebook output reports 284,315 non-fraud and 492 fraud transactions. It creates histograms and applies `MinMaxScaler` to `Time`. Although notebook prose discusses `RobustScaler` for `Amount`, the executed code does not scale `Amount`.

## Workflow

```mermaid
flowchart LR
    K["Kaggle credit-card dataset"] --> P["Pandas exploration"]
    P --> S["Scale Time and shuffle rows"]
    S --> I["Imbalanced train / test / validation slices"]
    I --> LR["Logistic Regression"]
    I --> RF["Random Forest"]
    S --> B["Undersampled balanced subset"]
    B --> BLR["Balanced Logistic Regression"]
    B --> BRF["Balanced Random Forest code (reported with wrong estimator)"]
    I --> NN["Neural-network prototype (training/evaluation issues)"]
    B --> BNN["Balanced neural-network prototype (split/helper issues)"]
```

1. Shuffle all rows with `random_state=1`.
2. Slice the shuffled original dataset into 240,000 training rows, 20,000 test rows, and 24,807 validation rows.
3. Fit Logistic Regression and a Random Forest with `max_depth=2` on the imbalanced training split.
4. Build a balanced subset by retaining the 492 fraud cases and sampling 492 non-fraud cases, then split it into 700 training, 142 test, and 142 validation rows.
5. Fit another Logistic Regression on the balanced subset. The notebook also defines and evaluates Keras neural networks, but their results are affected by implementation errors described under [Limitations](#limitations).

## Recorded notebook results

The table reports fraud-class precision, recall, and F1 from the captured classification reports. These are notebook outputs, not results from an independently reproduced evaluation.

| Notebook report | Validation fraud support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Logistic Regression, original imbalanced split | 39 | 0.81 | 0.56 | 0.67 |
| Random Forest (`max_depth=2`), original imbalanced split | 39 | 0.78 | 0.46 | 0.58 |
| Untrained baseline neural network, original validation split | 39 | 0.00 | 0.05 | 0.00 |
| Logistic Regression, balanced subset | 70 (142 rows total) | 0.93 | 0.96 | 0.94 |
| “Balanced” Random Forest report | 70 (142 rows total) | 1.00 | 0.54 | 0.70 |

The “Balanced” Random Forest row is the output printed by the notebook, but it is **not** an evaluation of the balanced Random Forest: the report uses the earlier `rf` estimator, not the fitted `rf_b` estimator. It is included to distinguish the recorded output from a valid balanced-model result.

The balanced Logistic Regression result is from a small balanced validation sample, not the original class distribution. It should not be compared directly with results on the imbalanced validation split.

## Limitations

- The notebook's `Amount` scaling description does not match the executed code; only `Time` is min-max scaled.
- The original split is produced by shuffling and fixed row slices, not by a stratified split. The notebook does not establish a final independent holdout evaluation.
- The balanced subset is sampled from the full shuffled dataset, so its rows can overlap the original training split. Balanced-subset metrics therefore are not independent of the original-model training data.
- The balanced Random Forest is fitted as `rf_b`, but the report calls `rf.predict(...)`; the printed metrics are not for `rf_b`.
- The neural-network helper accepts a `model` argument but calls `shallow_nn.predict(...)` regardless. The baseline `shallow_nn` is compiled but never fitted; reports that call the helper do not measure the passed model. The balanced neural network is also trained on `x_test_b` rather than `x_train_b`.
- No class weights, SMOTE, probability-threshold tuning, or deployed prediction service are implemented.
- `index.html` is empty and is not a working interface. There is no automated test suite.
- No dependency manifest is provided. A fresh run requires the notebook's Python libraries and Kaggle CLI; versions and a reproducible environment are not specified.
- The Colab URL is retained from the notebook, but its availability was not verified from this environment.
