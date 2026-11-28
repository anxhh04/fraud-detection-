# Movie Recommender System

Hybrid movie recommender (content-based + collaborative filtering) built on MovieLens ml-latest-small.

## Methods
- Content-based: TF-IDF on genres and user tags, cosine similarity
- Collaborative: SVD matrix factorization (best k = 10)
- Hybrid: 0.7 x collaborative + 0.3 x content score

## Results
| Model | RMSE |
|---|---|
| Movie-average baseline | 0.9827 |
| SVD k=10 | 0.9207 |

## Run it
pip install pandas numpy scipy scikit-learn matplotlib jupyter gradio

Download ml-latest-small from grouplens.org and place the CSVs in a `data` folder, then open recommender.ipynb.

## Limitations
Only movies in MovieLens (up to about 2018). Cold-start for brand-new users is handled only by content-based scores.
