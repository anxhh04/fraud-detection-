\# Credit Card Fraud Detection



Machine learning models to detect fraudulent credit card transactions on the ULB/Kaggle Credit Card Fraud dataset (284,807 transactions, 0.173% fraud).



\## Approach

\- Stratified 80/20 train/test split, Time and Amount scaled

\- Class imbalance handled with class weights

\- Metrics: precision, recall, F1, PR-AUC (accuracy is misleading: always predicting "not fraud" gives 99.83%)



\## Results

| Model | PR-AUC |

|---|---|

| Random Forest | 0.856 |

| Gradient Boosting | 0.745 |

| Logistic Regression | 0.716 |



Random Forest at threshold 0.4: precision 0.929, recall 0.806, F1 0.863 (79 of 98 frauds caught, 6 false alarms).



\## Run it

pip install pandas numpy scikit-learn matplotlib jupyter gradio

Download creditcard.csv from Kaggle (mlg-ulb/creditcardfraud) into a `data` folder, then run fraud.ipynb.



\## Limitations

Features V1-V28 are anonymised (PCA), so predictions are hard to explain. Only two days of transactions; results may not generalise.

