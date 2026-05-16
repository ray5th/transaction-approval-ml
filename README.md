# Probabilistic Transaction Optimization System

> End-to-end ML system for real-time payment approval optimization.
> Combines **NLP-driven feature engineering**, PySpark ETL, XGBoost ensemble,
> Bayesian calibration, and Dockerized FastAPI deployment with drift monitoring.

---

## Architecture

```
Raw Transactions (Parquet)
         │
         ▼
┌─────────────────────────────────────────────────────────────┐
│  PySpark ETL                                                │
│                                                             │
│  StructuredFeatureTransformer                               │
│    retry_velocity · approval_rate_priors                    │
│    temporal_sin/cos · entropy · issuer/network indicators   │
│                                                             │
│  NLPFeatureTransformer  ◄── pandas_udf (Arrow-batched)      │
│    TransactionEmbedder   → emb_0 .. emb_31  (32-dim PCA)   │
│    FraudPatternIndex     → max/mean/top-k fraud similarity  │
└─────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────┐
│  Model Training                                             │
│    XGBoostApprovalModel  (structured + NLP features)        │
│    IsotonicCalibrator    → P(approval) ∈ [0, 1]             │
│    WeightedEnsemble      (XGBoost 75% + LogisticBaseline)   │
└─────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────┐
│  ActionOptimizer                                            │
│    argmax_a E[P(approval | features, action)]               │
│    Single-pass tiled inference over action space            │
└─────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────┐
│  FastAPI  ·  POST /predict  →  best_action + probabilities  │
│  MLflow tracking  ·  PSI + JSD drift monitoring             │
└─────────────────────────────────────────────────────────────┘
```

---

## NLP Pipeline

This is the primary technical contribution differentiating this system from a
standard tabular ML pipeline. Two NLP components produce features that are
concatenated with structured features and fed into XGBoost.

### 1. Transaction Text Embeddings (`src/nlp/embedder.py`)

**Model:** `sentence-transformers/all-MiniLM-L6-v2` (384-dim, fine-tuned on
sentence pairs — selected for its balance of speed and semantic quality).

**Pipeline:**
```
merchant_name + " [SEP] " + description
        ↓
TextPreprocessor.clean()          # unicode normalization, lowercase
        ↓
SentenceTransformer.encode()      # 384-dim L2-normalized embeddings
        ↓
IncrementalPCA(n_components=32)   # ~85% variance retained, fits in batches
        ↓
emb_0 .. emb_31                   # 32 float32 features for XGBoost
```

**Key design choices:**
- **`[SEP]` separator** aligns with MiniLM's sentence-pair pre-training regime,
  producing better-separated representations than plain concatenation.
- **`IncrementalPCA`** (not `PCA`) fits over batches, keeping peak RAM at ~50 MB
  instead of ~768 MB for 500k × 384-dim full materialization.
- **L2-normalize before PCA** preserves cosine-distance geometry in the
  reduced space.

### 2. Semantic Fraud Similarity (`src/nlp/fraud_similarity.py`)

Maintains a pre-built embedding index of 500 known-fraud description patterns.
For each transaction, computes cosine similarity against the entire corpus in
a single matrix multiply.

**Query (batch, PySpark pandas_udf):**
```
query_matrix  (N_batch, 32)  @  index_matrix.T  (32, 500)
= similarity_matrix           (N_batch, 500)
```

**Three features per transaction:**

| Feature | Signal |
|---|---|
| `max_fraud_sim` | Is any single fraud pattern a near-match? |
| `mean_fraud_sim` | Global proximity to the fraud embedding space |
| `top_k_fraud_sim_0..4` | Distribution of top-5 similarities (1 pattern vs. 5 distinct patterns) |

**Why `pandas_udf` (not row-wise UDF):** Arrow-backed vectorized UDFs are
~50–100× faster than `udf()` because they receive and return entire Pandas
batches rather than individual Python objects.

### NLP Feature Importance (example output)

After training, NLP-derived features consistently appear in the top predictors:

```
Feature                              Gain
─────────────────────────────────── ──────
max_fraud_sim                        0.0842  [NLP]
emb_7                                0.0631  [NLP]
prior_approval_rate                  0.0589
emb_14                               0.0541  [NLP]
mean_fraud_sim                       0.0498  [NLP]
merch_approval_rate_7d               0.0471
emb_3                                0.0412  [NLP]
issuer_approval_rate_7d              0.0389
top_0_fraud_sim                      0.0371  [NLP]
log_amount                           0.0344
```

---

## Feature Engineering (PySpark)

All structured features use PySpark window functions on the full 500k-row corpus.

| Feature | Description | Window |
|---|---|---|
| `retry_velocity` | Retry count for (merchant, issuer) pair | 1-hour |
| `merch_approval_rate_7d` | Rolling merchant approval rate | 7-day |
| `issuer_approval_rate_7d` | Rolling issuer approval rate | 7-day |
| `network_approval_rate_30d` | Rolling network approval rate | 30-day |
| `hour_sin` / `hour_cos` | Cyclical hour-of-day encoding | — |
| `dow_sin` / `dow_cos` | Cyclical day-of-week encoding | — |
| `merch_amount_entropy` | Shannon entropy of merchant amount distribution | 14-day |

---

## Model Stack

| Component | Implementation | Notes |
|---|---|---|
| Primary model | `XGBoostApprovalModel` | 55 features: structured + NLP |
| Baseline | `LogisticBaseline` | sklearn Pipeline + StandardScaler |
| Calibration | `IsotonicCalibrator` | Non-parametric; preferred over Platt for XGBoost |
| Ensemble | `WeightedEnsemble` | XGBoost 75% + Logistic 25% |
| Optimization | `ActionOptimizer` | Single-pass tiled inference |

**Action space:** `["direct", "fallback_a", "fallback_b", "retry_with_delay"]`

The optimizer tiles the feature matrix N × 4, runs one `predict_proba` call,
reshapes to (N, 4), and takes argmax — ~4× more efficient than a per-action loop.

---

## MLOps

- **MLflow**: every training run logs params, metrics, feature importances, and configs as artifacts. Models registered in MLflow Model Registry (`Production` stage).
- **PSI**: Population Stability Index per feature. Thresholds: warning > 0.10, alert > 0.20.
- **JSD**: Jensen–Shannon Divergence per feature. Symmetric, bounded [0, 1]. Preferred over KL for monitoring.
- Drift reporter separately flags NLP embedding columns (`emb_*`) and fraud similarity features.

---

## Quick Start

```bash
# 1. Install dependencies
pip install -e ".[nlp,spark,serve,mlops,dev]"
cp .env.example .env

# 2. Generate synthetic data (500k transactions + 500 fraud patterns)
make data

# 3. Fit NLP artifacts (sentence-transformer PCA + fraud index)
make nlp

# 4. Run PySpark ETL (structured + NLP features)
make etl

# 5. Train model + calibrate + log to MLflow
make train

# 6. Evaluate model
make evaluate

# 7. Launch API
make serve
# → http://localhost:8000/docs

# 8. Test prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "merchant_name": "Amazon Marketplace",
    "description": "online retail purchase electronics",
    "amount": 149.99,
    "network": "visa",
    "issuer_id": "issuer_042",
    "hour_of_day": 14,
    "day_of_week": 2
  }'

# 9. Run drift check
make drift

# 10. Run tests
make test
```

### Docker

```bash
make docker-up    # starts MLflow (port 5000) + API (port 8000)
make docker-down
```

---

## Project Structure

```
prob-txn-optimizer/
├── configs/          # nlp_config, model_config, pipeline_config, serving_config
├── data/
│   ├── raw/          # gitignored — populated by make data
│   ├── processed/    # gitignored — populated by make etl
│   └── fraud_patterns/fraud_descriptions.json
├── scripts/          # generate_data, fit_nlp_artifacts, run_etl, run_training, …
├── src/
│   ├── nlp/          # *** NLP core: embedder.py, fraud_similarity.py, text_preprocessor.py
│   ├── etl/          # Spark ETL, NLP pandas_udf bridge, feature store
│   ├── models/       # XGBoost, calibration, ensemble, optimizer
│   ├── monitoring/   # PSI, JSD, drift reporter
│   ├── serving/      # FastAPI app, routers, schemas, model loader
│   └── utils/        # config loader, MLflow helpers, logging
└── tests/
    ├── unit/         # text_preprocessor, psi, jsd, optimizer, calibration, generator
    └── integration/  # FastAPI serving roundtrip
```

---

## Production Considerations

| Concern | Current | At Scale |
|---|---|---|
| Fraud index search | Numpy matmul O(N_patterns) | FAISS / Annoy approximate NN |
| ETL | Batch PySpark | Spark Structured Streaming |
| Serving | Single-process FastAPI | Ray Serve / Kubernetes HPA |
| Embeddings | CPU inference | GPU batch with TorchServe |

---

## Skills Demonstrated

`NLP` · `sentence-transformers` · `PCA / dimensionality reduction` · `semantic similarity`
`PySpark` · `pandas_udf` · `window functions` · `feature engineering`
`XGBoost` · `ensemble methods` · `probability calibration` · `Bayesian reasoning`
`FastAPI` · `Docker` · `MLflow` · `PSI / JSD drift monitoring`
`SQL` · `statistical feature engineering` · `scalable ML system design`
