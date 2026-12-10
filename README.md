# Context-Aware Adaptive Tourism Recommendation System for Ethiopia

End-to-end data collection, spatial alignment, persona segmentation, collaborative/content recommendation, and illustrative contextual re-ranking pipeline for Ethiopian tourism built on verifiable public datasets.

## Overview

This repository implements an offline experimental recommender pipeline grounded in public Ethiopian geographic, hospitality, and wildlife/photography contributor datasets:

1. **Multi-Source POI Catalog (`1,773` GPS-verified sites):** Unifies Wikidata SPARQL, filtered Humanitarian OpenStreetMap (HDX), Wikivoyage, and Atlas Obscura entries across seven domain categories.
2. **Hospitality Sentiment Audit (`840` reviews):** Evaluates traveler feedback from SafariBookings Ethiopia and local operators via VADER sentiment (`4.91` mean star rating; `801/840` at 5 stars, demonstrating severe positivity skew).
3. **Spatial Proxy Interaction Matrix (`2,284` core pairs):** Maps `25,271` geo-tagged contributor observations (iNaturalist Ethiopia API and Wikimedia Commons) onto nearby POIs within `15 km` (`mean = 3.596 km`; `42.0%` within `1.0 km`, `69.4%` within `5.0 km`) to construct an implicit-and-intensity benchmark across `169` repeat contributors and `421` POIs (`96.79%` sparsity). Because wildlife and photography logs serve as spatial visit proxies rather than direct ticketed check-ins, evaluation explicitly controls for proximity clustering using nearest-neighbor geographic baselines, chronological holdouts, and stricter matching radii (`<=3 km` and `<=1 km`).
4. **Illustrative Contextual Simulation:** Demonstrates post-filtering rule adjustments for *Kiremt* heavy rain (`x0.40` outdoor, `x1.35` sheltered) and *Yetsom* fasting constraints (`x0.50` nightlife/meat flags, `x1.25` dining/spiritual) applied on aggregate trained Hybrid Ranker scores for Addis Ababa.

## Pipeline Architecture

| Script | Responsibility |
| :--- | :--- |
| `scripts/01_scrape_pois_multisource.py` | Collects and deduplicates 1,773 GPS-verified Ethiopian POIs across Wikidata SPARQL, HDX OpenStreetMap, Wikivoyage, and Atlas Obscura. |
| `scripts/02_scrape_safaribookings_reviews.py` | Scrapes 840 traveler reviews across Ethiopian feeds and 80 tour operators. |
| `scripts/03_scrape_visitor_checkins.py` | Harvests 25,271 geo-tagged observations from the iNaturalist Ethiopia API and Wikimedia Commons GeoSearch across 26 hubs. |
| `scripts/04_preprocess_and_align.py` | Categorizes POIs deterministically, scores VADER sentiment, shuffles anonymized IDs (`U_XXXX`), preserves relative `visit_sequence` (dropping calendar dates), and snaps coordinates via Haversine distance (`<= 15 km`). |
| `scripts/05_recommender_models.py` | Runs Pure-NumPy TF-IDF, Biased SVD (`k=16`), Item-KNN, Implicit WRMF (`k=16`), Hybrid Ranker (`0.50 WRMF + 0.30 CBF + 0.20 SVD`), `Nearest-POI (Geo)` and `Near + Pop` baselines, 10-seed stability, chronological holdouts, `1 km`/`3 km` radius sensitivity, K-Means++ clustering, and the rule-based context demo. |
| `scripts/06_evaluate_and_visualize.py` | Generates 300-DPI figures (`visualizations/fig1_*.png` to `fig5_*.png`) directly from processed CSV and JSON outputs. |

## Experimental Results

### 10-Seed Random Split Mean +- SD (`<= 15 km` Core: `169` Users x `421` POIs, `2,284` Pairs)

| Model | Explicit RMSE | Explicit MAE | Top-10 HR@10 | NDCG@10 | MRR | Coverage@10 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Global Mean Baseline | 1.1076 +- 0.0368 | 0.8942 +- 0.0230 | - | - | - | - |
| Item Mean Baseline | 1.1603 +- 0.0391 | 0.8989 +- 0.0299 | - | - | - | - |
| User Mean / Random | 1.0214 +- 0.0293 | 0.7911 +- 0.0215 | 6.9% +- 2.4% | 0.0148 | 0.0187 | 3.11% |
| Item-KNN (Cosine) | 1.0899 +- 0.0306 | 0.8210 +- 0.0249 | - | - | - | - |
| Popularity Baseline | - | - | 28.8% +- 1.8% | 0.1157 | 0.1461 | 6.58% |
| Content-Based (TF-IDF) | - | - | 35.6% +- 2.7% | 0.1100 | 0.1218 | 61.57% |
| Nearest-POI (Geo) | - | - | 44.7% +- 1.4% | 0.1686 | 0.1811 | **71.47%** |
| Near + Pop (Geo) | - | - | 45.0% +- 2.6% | 0.1857 | 0.2132 | 51.40% |
| Biased SVD (`k=16`, SGD) | 0.9885 +- 0.0308 | 0.7533 +- 0.0178 | 9.6% +- 2.3% | 0.0222 | 0.0337 | 10.09% |
| Hybrid (SVD + CBF) | **0.9707 +- 0.0279** | **0.7531 +- 0.0179** | - | - | - | - |
| WRMF (`k=16`, Implicit ALS) | - | - | 49.5% +- 3.1% | 0.2201 | 0.2726 | 54.49% |
| Hybrid Ranker (WRMF+CBF+SVD) | - | - | **50.4% +- 2.7%** | **0.2256** | **0.2820** | 58.83% |

- **Collaborative vs. Geographic Proximity:** Across 10 random splits, `WRMF` outperforms `Popularity` (`49.5%` vs `28.8%` HR@10) and modestly outperforms pure `Nearest-POI (Geo)` (`49.5%` vs `44.7%`; 9 wins, 1 loss) with substantially stronger top-rank ordering (`NDCG@10 = 0.2201` vs `0.1686`). `Hybrid Ranker` performs comparably to `WRMF` alone (`50.4%` vs `49.5%`; 6 wins, 3 losses, 1 tie).

### Chronological Holdout & Spatial Radius Sensitivity (HR@10)

| Evaluation Regime | Sample Size | Popularity | Nearest-POI (Geo) | WRMF (ALS) | Hybrid Ranker |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Chronological (`visit_sequence`) | 169 users x 421 POIs | 21.9% | 30.8% | 36.7% | **37.9%** |
| 10-Seed Core (`<= 15 km`) | 169 users x 421 POIs | 28.8% | 44.7% | 49.5% | **50.4%** |
| 10-Seed Tight (`<= 3 km`) | 112 users x 255 POIs | 21.6% | **43.7%** | 40.8% | 40.1% |
| 10-Seed Strict (`<= 1 km`) | 79 users x 196 POIs | 18.1% | **52.0%** | 38.0% | 39.7% |

On the smaller `<= 1 km` spatial subset (`79` users, `741` pairs), local spatial clustering enables `Nearest-POI (Geo)` (`52.0%`) to beat matrix factorization (`38.0%`), underscoring the importance of reporting distance sensitivity alongside macro multi-hub performance.

### Unsupervised Personas (`N = 226`, K-Means++, `k = 4`)

- **Lodge & Retreat Leisure Visitor:** `67` users (`29.6%`)
- **Dedicated Ecotourism Naturalist:** `58` users (`25.7%`)
- **Culinary & City Culture Traveler:** `53` users (`23.5%`)
- **Cultural Heritage & History Seeker:** `48` users (`21.2%`)
- Silhouette Score = `0.2151` (reflecting overlapping multi-interest itineraries across segments).

## Running Locally

Install dependencies and reproduce all modeling benchmarks, robustness checks, and figures against the included anonymized datasets:

```bash
pip install -r requirements.txt
python scripts/05_recommender_models.py
python scripts/06_evaluate_and_visualize.py
```

To re-run data collection from public APIs (`03` paginates ~25k observations and takes several minutes):

```bash
python scripts/01_scrape_pois_multisource.py
python scripts/02_scrape_safaribookings_reviews.py
python scripts/03_scrape_visitor_checkins.py
python scripts/04_preprocess_and_align.py
python scripts/05_recommender_models.py
python scripts/06_evaluate_and_visualize.py
```

## Privacy & Anonymization

Raw contributor handles, review author names, exact observation dates, and un-aligned user GPS logs are stripped during preprocessing and excluded from version control via `.gitignore`. Tracked interaction tables retain only randomly shuffled anonymous user IDs (`U_0001..U_XXXX`), relative per-user `visit_sequence` ordering, coarse seasonal labels, and matched POI identifiers.
