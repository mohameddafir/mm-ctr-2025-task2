# MM-CTR 2025, Task 2: Multimodal CTR Prediction on MicroLens

A single-network CTR model for the [WWW 2025 MM-CTR Challenge](https://www.codabench.org/competitions/5372/), Task 2. It combines a Transformer history encoder with DIN-style attention over frozen multimodal item embeddings, in PyTorch.

## Presentation video

**[Watch the presentation]()**

Built in a Kaggle notebook (Tesla T4 GPU).

## Task

- **Data:** MicroLens_1M_x2. Each row is a user request with a candidate video, the user's last 50 watched videos (`hist_seq`, with timestamps), engagement levels, and a click label. Train = 6,155,540 rows, valid = 340,220, test = 343,025. `item_info` has 91,718 items with 5 tags and a frozen 128-d multimodal embedding.
- **Goal:** predict the click probability for each test row, using one neural network (no ensembles, no tree models) and only 4 files: `train`, `valid`, `test_unlabeled`, `item_info`.
- **Metric:** AUC.
- **Submission:** `prediction.zip` containing `prediction.csv` with header `ID,Task1&2`.

## Results

| Version | What changed | Valid AUC | Leaderboard |
|---|---|---|---|
| Baseline | DIN with user-ID embedding | 0.7301 | 0.7306 |
| A | Remove the user-ID embedding | 0.7339 | |
| B | + time-gap buckets in attention | 0.7372 | |
| F | + mean-pooled history and history length | 0.7394 | |
| G | + hour and weekday of the request | 0.7860 | 0.787 |
| H | + 1-layer Transformer history encoder | 0.8073 | |
| L | Larger item representation (ID 64, tag 32, multimodal 96) | 0.8301 | |
| **N (final)** | **+ item popularity counts and repeat flag** | **0.8813** | **0.8819** |

Experiments that did not help (dropped): cosine similarity of frozen embeddings (C), MLP dropout 0.3 (D), learning rate 5e-4 (E), 10-minute time of day (G2), hour of each history item (I), a deeper Transformer with cross layers (J), item-ID dropout with lr decay (K), an even larger item representation (M), and dropout 0.25 on a later variant (Q).

Gains came mostly from better inputs: removing the user table, recency, time of day, history order, a larger item representation and popularity counts. Regularization tricks lost whenever the model was not clearly overfitting. Run-to-run noise is about ±0.0005 AUC, and all numbers use a single seed (42).

## Architecture

```mermaid
flowchart TD
    A[Request: candidate item + 50 history items + timestamps] --> B[Item representation]
    B --> C[Transformer layer over history + time-gap embedding]
    C --> D[DIN attention against the candidate]
    B --> E[Candidate representation]
    D --> F[Concat with context features]
    E --> F
    F --> G[MLP 256-128-1]
    G --> H[Click probability]
```

| Component | Details |
|---|---|
| Item representation | ID embedding (64) + mean of tag embeddings (32) + projection of the frozen 128-d embedding to 96 + popularity features projected to 16. No user-ID embedding. |
| History encoder | 1 Transformer layer (2 heads, feed-forward 256, pre-norm) over the 50 history items. Input = item representation + time-gap embedding (8-d, 33 quantile buckets fitted on train). Residual connection. |
| DIN attention | MLP 80-40-1 on `[q, hist, q-hist, q*hist, gap]`, with the candidate as the query. Output = interest vector. |
| Prediction MLP | Input = candidate, interest, likes and views level embeddings, repeat-flag embedding, mean-pooled history, history-length embedding, hour and weekday embeddings. Layers 256, 128, 1 with dropout 0.1. |
| Training | Adam lr 1e-3, batch 4096, fp16 autocast, BCE loss, early stopping (patience 3), best epoch kept. About 315 s per epoch. |

**Extra features** (built only from the 4 allowed files):
- **Time gaps:** time between each history item and the request, bucketed into quantiles.
- **Hour and weekday** of the request timestamp.
- **Item popularity:** log count of the item as a candidate (train + valid + test, no labels) and log count inside train histories, standardized.
- **Repeat flag:** how many times the candidate already appears in the user's history (capped at 3).

## Notebook

All the code is in [`mm_ctr_task2.ipynb`](mm_ctr_task2.ipynb):

| Step | Description |
|---|---|
| 1. Load and prepare the data | Download the files, check shapes and ID ranges, convert to arrays and item lookup tables |
| 2. Build the model | Move data to the GPU, build the extra features, define the model (`DIN_N`), train with validation AUC |
| 3. Submission | Predict on the test set and build `prediction.zip` |

## How to run

1. Open `mm_ctr_task2.ipynb` in a Kaggle notebook with a GPU (Tesla T4).
2. Run the cells in order. Step 1 downloads the data into `/kaggle/working/data` with `gdown`.
3. The full run takes about 1.5 to 2 hours. Training prints the valid AUC at each epoch.
4. The file `/kaggle/working/prediction.zip` is created at the end. Submit it on Codabench.

Requirements: `torch`, `numpy`, `pandas`, `pyarrow`, `scikit-learn`, `gdown`.

## Notes and limitations

- **Count features use test rows.** The popularity counts include the candidates of the test set, but only counts, never labels. This stays within the 4-file rule, but it is specific to this dataset and would need to be recomputed or replaced in a real system.
- **Group structure of the data.** Each request is a group of exactly 5 rows (same user and timestamp, identical history, different candidates) with exactly 1 positive. A post-hoc softmax inside each group raised valid AUC from 0.8862 to 0.9260 without retraining. This exploits how the dataset was built (1 positive + 4 sampled negatives) and would not exist in a real system. It was **not** used in the final model, which scores each row independently.
- **Single seed.** Results come from one seed (42), and differences below about 0.001 AUC are within noise.

## Possible improvements

- More time-aware count features (item hour counts, item age).
- Listwise training over the 5-row groups, if allowed by the competition rules.
- Larger or deeper history encoders, tested one change at a time.
