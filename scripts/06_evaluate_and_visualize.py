#!/usr/bin/env python3
"""Generate publication figures from processed CSV and JSON outputs."""

import csv
import json
import os
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
VIZ_DIR = os.path.join(BASE_DIR, "visualizations")
os.makedirs(VIZ_DIR, exist_ok=True)

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 9.5
plt.rcParams['axes.titlesize'] = 11
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False


def plot_poi_catalog():
    csv_file = os.path.join(PROC_DIR, "attractions_enriched.csv")
    dest_source = {}
    cat_counts = {}
    total_n = 0

    with open(csv_file, 'r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            total_n += 1
            dest = row['destination']
            src = row['source']
            cat = row['category']
            dest_source.setdefault(dest, {})
            dest_source[dest][src] = dest_source[dest].get(src, 0) + 1
            cat_counts[cat] = cat_counts.get(cat, 0) + 1

    named_hubs = [(d, sum(s.values())) for d, s in dest_source.items() if d != 'Regional Ethiopia']
    named_hubs.sort(key=lambda x: x[1], reverse=True)
    top_hubs = [d for d, _ in named_hubs[:10]][::-1]

    sources = ['Wikidata', 'OpenStreetMap_HDX', 'Wikivoyage', 'AtlasObscura']
    src_colors = {'Wikidata': '#1E3A8A', 'OpenStreetMap_HDX': '#0D9488', 'Wikivoyage': '#F59E0B', 'AtlasObscura': '#E11D48'}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)

    y = np.arange(len(top_hubs))
    left = np.zeros(len(top_hubs))
    for src in sources:
        vals = np.array([dest_source[h].get(src, 0) for h in top_hubs], dtype=float)
        ax1.barh(y, vals, left=left, height=0.62, label=src.replace('_', ' '), color=src_colors[src], edgecolor='white', linewidth=0.4)
        left += vals

    for idx, total_h in enumerate(left):
        ax1.text(total_h + 3, idx, f"{int(total_h)}", va='center', fontsize=8.5, fontweight='bold', color='#1E293B')

    ax1.set_yticks(y)
    ax1.set_yticklabels(top_hubs, fontweight='bold')
    ax1.set_xlim(0, max(left) * 1.15)
    ax1.set_xlabel('Verified POIs with GPS Coordinates')
    ax1.set_title('(A) Top 10 Ethiopian Hubs by Source', fontweight='bold')
    ax1.legend(loc='lower right', fontsize=8, framealpha=0.95)
    ax1.grid(axis='x', linestyle='--', alpha=0.4)

    sorted_cats = sorted(cat_counts.items(), key=lambda x: x[1])
    c_labels = [k for k, _ in sorted_cats]
    c_vals = [v for _, v in sorted_cats]
    c_colors = ['#64748B', '#EC4899', '#8B5CF6', '#F59E0B', '#0D9488', '#1E3A8A'][-len(c_labels):]
    yc = np.arange(len(c_labels))
    bars = ax2.barh(yc, c_vals, height=0.6, color=c_colors, edgecolor='black', linewidth=0.4)
    for bar, val in zip(bars, c_vals):
        pct = 100.0 * val / total_n
        ax2.text(val + max(c_vals) * 0.02, bar.get_y() + bar.get_height() / 2,
                 f"{val} ({pct:.1f}%)", va='center', fontsize=8.5, fontweight='bold')
    ax2.set_yticks(yc)
    ax2.set_yticklabels(c_labels, fontweight='bold')
    ax2.set_xlim(0, max(c_vals) * 1.25)
    ax2.set_xlabel('Number of Attractions')
    ax2.set_title(f'(B) Category Taxonomy (Total N = {total_n})', fontweight='bold')
    ax2.grid(axis='x', linestyle='--', alpha=0.4)

    plt.suptitle('Multi-Source Ethiopian Tourism POI Catalog (Wikidata, OSM HDX, Wikivoyage, Atlas Obscura)',
                 fontsize=11.5, fontweight='bold', y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(VIZ_DIR, "fig1_poi_catalog_geography.png")
    plt.savefig(out)
    plt.close()
    print(f"Saved: {out}")


def plot_regional_seasonal_sentiment():
    reg_csv = os.path.join(PROC_DIR, "regional_sentiment_summary.csv")
    sent_json = os.path.join(PROC_DIR, "sentiment_summary.json")

    rows = []
    with open(reg_csv, 'r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            rows.append({
                'dest': row['destination'],
                'mentions': int(row['review_mentions']),
                'rating': float(row['mean_rating']),
                'compound': float(row['mean_vader_compound']),
                'neg_pct': float(row['negative_pct']),
            })

    with open(sent_json, 'r', encoding='utf-8') as f:
        sent_summary = json.load(f)

    filt = [r for r in rows if r['mentions'] >= 4][:10]
    filt.sort(key=lambda r: r['compound'])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=300)

    y = np.arange(len(filt))
    comps = [r['compound'] for r in filt]
    labels_a = [f"{r['dest']} (n={r['mentions']})" for r in filt]
    colors_a = ['#10B981' if c >= 0.80 else ('#0EA5E9' if c >= 0.70 else '#F59E0B') for c in comps]

    bars = ax1.barh(y, comps, height=0.58, color=colors_a, edgecolor='black', linewidth=0.4)
    for bar, r in zip(bars, filt):
        ax1.text(r['compound'] + 0.012, bar.get_y() + bar.get_height() / 2,
                 f"{r['compound']:.3f} ({r['rating']:.2f}★)", va='center', fontsize=8.2, fontweight='bold')
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels_a, fontweight='bold', fontsize=8.5)
    ax1.set_xlim(0, 1.15)
    ax1.set_xlabel('Mean VADER Compound Polarity (-1 to +1)')
    ax1.set_title('(A) Regional Sentiment & Star Rating', fontweight='bold')
    ax1.grid(axis='x', linestyle='--', alpha=0.4)

    seas_order = ['Dry Peak (Bega)', 'Small Rains (Belg)', 'Rainy (Kiremt)']
    seas_map = {s['visit_season']: s for s in sent_summary['seasonal_breakdown']}
    s_labels = [s for s in seas_order if s in seas_map]
    s_comps = [seas_map[s]['mean_vader_compound'] for s in s_labels]
    s_cnts = [seas_map[s]['review_count'] for s in s_labels]
    s_negs = [seas_map[s]['negative_pct'] for s in s_labels]

    xs = np.arange(len(s_labels))
    w = 0.48
    bars2 = ax2.bar(xs, s_comps, width=w, color=['#F59E0B', '#0D9488', '#3B82F6'][:len(s_labels)],
                    edgecolor='black', linewidth=0.5)
    for bar, cnt, comp, negp in zip(bars2, s_cnts, s_comps, s_negs):
        ax2.text(bar.get_x() + bar.get_width() / 2, comp + 0.02,
                 f"{comp:.3f}\n(n={cnt}, neg={negp:.1f}%)", ha='center', va='bottom', fontsize=8.5, fontweight='bold')
    ax2.set_xticks(xs)
    ax2.set_xticklabels(['Dry Peak\n(Bega: Oct-Jan)', 'Small Rains\n(Belg: Feb-May)', 'Rainy Season\n(Kiremt: Jun-Sep)'], fontweight='bold')
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel('Mean VADER Compound Score')
    ax2.set_title(f"(B) Seasonal Sentiment (N = {sent_summary['total_reviews']} Reviews)", fontweight='bold')
    ax2.grid(axis='y', linestyle='--', alpha=0.4)

    plt.suptitle('Empirical SafariBookings Review Sentiment across Ethiopian Destinations & Seasons',
                 fontsize=11.5, fontweight='bold', y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(VIZ_DIR, "fig2_regional_seasonal_sentiment.png")
    plt.savefig(out)
    plt.close()
    print(f"Saved: {out}")


def plot_tourist_personas():
    with open(os.path.join(PROC_DIR, "persona_summary.json"), 'r', encoding='utf-8') as f:
        ps = json.load(f)

    clusters = ps['clusters']
    cats = ps['categories']
    labels = [c['persona_label'] for c in clusters]
    cnts = [c['visitor_count'] for c in clusters]
    pcts = [c['visitor_share_pct'] for c in clusters]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=300, gridspec_kw={'width_ratios': [1.0, 1.25]})

    colors = ['#1E3A8A', '#0D9488', '#F59E0B', '#8B5CF6'][:len(clusters)]
    yc = np.arange(len(clusters))[::-1]
    bars = ax1.barh(yc, cnts, height=0.55, color=colors, edgecolor='black', linewidth=0.5)
    for bar, cnt, pct in zip(bars, cnts, pcts):
        ax1.text(cnt + max(cnts) * 0.02, bar.get_y() + bar.get_height() / 2,
                 f"{cnt} ({pct:.1f}%)", va='center', fontsize=9, fontweight='bold')
    ax1.set_yticks(yc)
    ax1.set_yticklabels(labels, fontweight='bold', fontsize=8.8)
    ax1.set_xlim(0, max(cnts) * 1.28)
    ax1.set_xlabel(f"Clustered Repeat Visitors (N = {ps['n_visitors_clustered']})")
    ax1.set_title(f"(A) Cluster Distribution (Silhouette = {ps['silhouette_score']:.3f})", fontweight='bold')
    ax1.grid(axis='x', linestyle='--', alpha=0.4)

    mat = np.array([[c['centroid'][cat] for cat in cats] for c in clusters])
    im = ax2.imshow(mat, cmap='YlGnBu', aspect='auto', vmin=0.0, vmax=max(0.85, float(mat.max())))
    short_cat_map = {
        'Culinary & Dining': 'Culinary',
        'Cultural & Scenic': 'Cultural',
        'Historical & Heritage': 'Historical',
        'Hospitality & Lodges': 'Hospitality',
        'Markets & Handicrafts': 'Markets',
        'Nature & Adventure': 'Nature',
        'Religious & Spiritual': 'Religious',
    }
    short_cats = [short_cat_map.get(c, c.split()[0]) for c in cats]
    ax2.set_xticks(np.arange(len(cats)))
    ax2.set_xticklabels(short_cats, fontsize=8.5, fontweight='bold', rotation=22, ha='right')
    ax2.set_yticks(np.arange(len(clusters)))
    ax2.set_yticklabels([f"C{c['cluster_id']}: {c['persona_label'].split()[0]}" for c in clusters], fontsize=8.5, fontweight='bold')
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_col = 'white' if val > 0.48 else '#0F172A'
            ax2.text(j, i, f"{val:.2f}", ha='center', va='center', fontsize=8.5, fontweight='bold', color=txt_col)
    ax2.set_title('(B) K-Means++ Centroid Category Weights (L2-Normalized)', fontweight='bold')
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    plt.suptitle('Unsupervised K-Means++ Tourist Persona Discovery on Spatial Proxy Profiles',
                 fontsize=11.5, fontweight='bold', y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(VIZ_DIR, "fig3_tourist_personas.png")
    plt.savefig(out)
    plt.close()
    print(f"Saved: {out}")


def plot_evaluation_metrics():
    with open(os.path.join(PROC_DIR, "model_evaluation_metrics.json"), 'r', encoding='utf-8') as f:
        ev = json.load(f)

    rp = ev.get('rating_multiseed_10_splits') or ev['rating_prediction']
    ms = ev['multiseed_10_splits']['summary']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), dpi=300)

    models_r = ['Global Mean', 'Item Mean', 'User Mean', 'Item-KNN (Cosine)', 'Biased SVD (SGD)', 'Hybrid (SVD + CBF)']
    models_r = [m for m in models_r if m in rp]
    if 'RMSE_mean' in rp[models_r[0]]:
        rmses = [rp[m]['RMSE_mean'] for m in models_r]
        rmse_sds = [rp[m]['RMSE_sd'] for m in models_r]
        maes = [rp[m]['MAE_mean'] for m in models_r]
        mae_sds = [rp[m]['MAE_sd'] for m in models_r]
    else:
        rmses = [rp[m]['RMSE'] for m in models_r]
        rmse_sds = [0.0 for _ in models_r]
        maes = [rp[m]['MAE'] for m in models_r]
        mae_sds = [0.0 for _ in models_r]

    x = np.arange(len(models_r))
    w = 0.36
    b1 = ax1.bar(x - w / 2, rmses, yerr=rmse_sds, capsize=2.5, width=w,
                 label='RMSE (10-seed mean +- SD)', color='#1E3A8A', edgecolor='black', linewidth=0.4)
    b2 = ax1.bar(x + w / 2, maes, yerr=mae_sds, capsize=2.5, width=w,
                 label='MAE (10-seed mean +- SD)', color='#0D9488', edgecolor='black', linewidth=0.4)

    if 'User Mean' in rp:
        um_rmse = rp['User Mean'].get('RMSE_mean', rp['User Mean'].get('RMSE'))
        ax1.axhline(um_rmse, color='#EF4444', linestyle='--', linewidth=1.2,
                    label=f"User Mean RMSE ({um_rmse:.4f})")

    for bar, sd in zip(b1, rmse_sds):
        v = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, v + sd + 0.015, f"{v:.3f}",
                 ha='center', fontsize=7.3, fontweight='bold', color='#1E3A8A')
    for bar, sd in zip(b2, mae_sds):
        v = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, v + sd + 0.015, f"{v:.3f}",
                 ha='center', fontsize=7.3, fontweight='bold', color='#0F766E')

    short_r = ['Global\nMean', 'Item\nMean', 'User\nMean', 'Item-\nKNN', 'Biased\nSVD', 'Hybrid\nSVD+CBF']
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_r[:len(models_r)], fontsize=8.2, fontweight='bold')
    ax1.set_ylim(0, max(rmses) * 1.28)
    ax1.set_ylabel('Prediction Error (1-5 Scale)')
    ax1.set_title('(A) Explicit Intensity Error (10-Seed 80/20 Mean)', fontweight='bold')
    ax1.legend(loc='upper right', fontsize=7.6, framealpha=0.95)
    ax1.grid(axis='y', linestyle='--', alpha=0.4)

    models_k = [
        'User Mean / Random',
        'Popularity Baseline',
        'Content-Based (TF-IDF)',
        'Nearest-POI (Geo)',
        'Biased SVD (SGD)',
        'WRMF (Implicit ALS)',
        'Hybrid (WRMF + CBF + SVD)',
    ]
    models_k = [m for m in models_k if m in ms]
    hr10 = [ms[m]['HR@10_mean'] * 100.0 for m in models_k]
    hr10_sd = [ms[m]['HR@10_sd'] * 100.0 for m in models_k]
    ndcg10 = [ms[m]['NDCG@10_mean'] * 100.0 for m in models_k]

    x2 = np.arange(len(models_k))
    b3 = ax2.bar(x2 - w / 2, hr10, yerr=hr10_sd, capsize=2.5, width=w,
                 label='Hit Rate@10 (% +- SD)', color='#2563EB', edgecolor='black', linewidth=0.4)
    b4 = ax2.bar(x2 + w / 2, ndcg10, width=w,
                 label='NDCG@10 (%)', color='#F59E0B', edgecolor='black', linewidth=0.4)

    for bar, sd in zip(b3, hr10_sd):
        v = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, v + sd + 0.9, f"{v:.1f}%",
                 ha='center', fontsize=7.2, fontweight='bold', color='#1E40AF')
    for bar in b4:
        v = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.9, f"{v:.1f}%",
                 ha='center', fontsize=7.2, fontweight='bold', color='#B45309')

    short_k = ['User\nRand', 'Pop.\nBase', 'Content\nTF-IDF', 'Nearest\nPOI (Geo)', 'Biased\nSVD', 'WRMF\n(ALS)', 'Hybrid\nRanker']
    ax2.set_xticks(x2)
    ax2.set_xticklabels(short_k[:len(models_k)], fontsize=7.9, fontweight='bold')
    ax2.set_ylim(0, max(h + s for h, s in zip(hr10, hr10_sd)) * 1.24)
    ax2.set_ylabel('Ranking Metric (%)')
    ax2.set_title('(B) Unseen Held-Out Top-10 Ranking (10-Seed Mean)', fontweight='bold')
    ax2.legend(loc='upper left', fontsize=7.8, framealpha=0.95)
    ax2.grid(axis='y', linestyle='--', alpha=0.4)

    ds = ev['dataset_summary']
    plt.suptitle(
        f"Recommender Benchmark on Spatial Proxy Traces ({ds['core_users']} Visitors x {ds['core_pois']} POIs, 10 Random Splits)",
        fontsize=11.0, fontweight='bold', y=0.99
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(VIZ_DIR, "fig4_recommender_evaluation.png")
    plt.savefig(out)
    plt.close()
    print(f"Saved: {out}")


def plot_context_reranking():
    with open(os.path.join(PROC_DIR, "context_reranking_results.json"), 'r', encoding='utf-8') as f:
        cr = json.load(f)
    with open(os.path.join(PROC_DIR, "model_evaluation_metrics.json"), 'r', encoding='utf-8') as f:
        ev = json.load(f)

    clear_map = {r['attraction_id']: r for r in cr['addis_clear_top25']}
    rain_map = {r['attraction_id']: r for r in cr['addis_kiremt_rain_yetsom_top25']}

    selected = []
    seen_ids = set()
    outdoor_picks = [r for r in cr['addis_clear_top25'] if r['is_outdoor'] and r['attraction_id'] in rain_map][:3]
    indoor_picks = [r for r in cr['addis_kiremt_rain_yetsom_top25'] if not r['is_outdoor'] and r['attraction_id'] in clear_map][:3]

    for r in indoor_picks + outdoor_picks:
        pid = r['attraction_id']
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        short_nm = r['name'][:22] + ('..' if len(r['name']) > 22 else '')
        tag = 'Outdoor' if r['is_outdoor'] else 'Indoor'
        selected.append((
            f"{short_nm}\n({tag})",
            clear_map[pid]['final_score'],
            rain_map[pid]['final_score'],
        ))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), dpi=300)

    names_a = [s[0] for s in selected]
    scores_c = [s[1] for s in selected]
    scores_r = [s[2] for s in selected]
    xa = np.arange(len(selected))
    w = 0.36
    b_c = ax1.bar(xa - w / 2, scores_c, width=w, label='Dry Season (Bega) Baseline', color='#94A3B8', edgecolor='black', linewidth=0.4)
    b_r = ax1.bar(xa + w / 2, scores_r, width=w, label='Kiremt Rain + Yetsom (Simulated)', color='#2563EB', edgecolor='black', linewidth=0.4)
    for bar in b_c:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015, f"{bar.get_height():.2f}", ha='center', fontsize=7.4)
    for bar in b_r:
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015, f"{bar.get_height():.2f}", ha='center', fontsize=7.4, fontweight='bold', color='#1E3A8A')
    ax1.set_xticks(xa)
    ax1.set_xticklabels(names_a, fontsize=7.8, fontweight='bold', rotation=20, ha='right')
    ax1.set_ylim(0, max(scores_c + scores_r) * 1.25)
    ax1.set_ylabel('Context-Adjusted Score (Simulation)')
    ax1.set_title('(A) Illustrative Rule-Based Context Shift (Addis Ababa)', fontweight='bold')
    ax1.legend(loc='upper right', fontsize=7.8)
    ax1.grid(axis='y', linestyle='--', alpha=0.4)

    rs = ev['radius_sensitivity']
    ts = ev['temporal_split']['topk_ranking']
    regimes = [
        f"Random <=15km\n(n={rs['<=15km']['users']})",
        f"Time-Ordered\n(n={rs['<=15km']['users']})",
        f"Radius <=3km\n(n={rs['<=3km']['users']})",
        f"Radius <=1km\n(n={rs['<=1km']['users']})",
    ]
    pop_vals = [
        rs['<=15km']['HR@10_mean_pct']['Popularity Baseline'],
        round(100.0 * ts['Popularity Baseline']['HR@10'], 1),
        rs['<=3km']['HR@10_mean_pct']['Popularity Baseline'],
        rs['<=1km']['HR@10_mean_pct']['Popularity Baseline'],
    ]
    geo_vals = [
        rs['<=15km']['HR@10_mean_pct']['Nearest-POI (Geo)'],
        round(100.0 * ts['Nearest-POI (Geo)']['HR@10'], 1),
        rs['<=3km']['HR@10_mean_pct']['Nearest-POI (Geo)'],
        rs['<=1km']['HR@10_mean_pct']['Nearest-POI (Geo)'],
    ]
    wrmf_vals = [
        rs['<=15km']['HR@10_mean_pct']['WRMF (Implicit ALS)'],
        round(100.0 * ts['WRMF (Implicit ALS)']['HR@10'], 1),
        rs['<=3km']['HR@10_mean_pct']['WRMF (Implicit ALS)'],
        rs['<=1km']['HR@10_mean_pct']['WRMF (Implicit ALS)'],
    ]
    hyb_vals = [
        rs['<=15km']['HR@10_mean_pct']['Hybrid (WRMF + CBF + SVD)'],
        round(100.0 * ts['Hybrid (WRMF + CBF + SVD)']['HR@10'], 1),
        rs['<=3km']['HR@10_mean_pct']['Hybrid (WRMF + CBF + SVD)'],
        rs['<=1km']['HR@10_mean_pct']['Hybrid (WRMF + CBF + SVD)'],
    ]

    xb = np.arange(len(regimes))
    wb = 0.19
    b_pop = ax2.bar(xb - 1.5 * wb, pop_vals, width=wb, label='Popularity', color='#94A3B8', edgecolor='black', linewidth=0.4)
    b_geo = ax2.bar(xb - 0.5 * wb, geo_vals, width=wb, label='Nearest-POI (Geo)', color='#F59E0B', edgecolor='black', linewidth=0.4)
    b_wrmf = ax2.bar(xb + 0.5 * wb, wrmf_vals, width=wb, label='WRMF (ALS)', color='#0D9488', edgecolor='black', linewidth=0.4)
    b_hyb = ax2.bar(xb + 1.5 * wb, hyb_vals, width=wb, label='Hybrid Ranker', color='#1E3A8A', edgecolor='black', linewidth=0.4)

    for grp in (b_pop, b_geo, b_wrmf, b_hyb):
        for bar in grp:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.7, f"{v:.1f}", ha='center', fontsize=6.6, fontweight='bold')

    ax2.set_xticks(xb)
    ax2.set_xticklabels(regimes, fontsize=8.1, fontweight='bold')
    ax2.set_ylim(0, max(pop_vals + geo_vals + wrmf_vals + hyb_vals) * 1.24)
    ax2.set_ylabel('Hit Rate@10 (%)')
    ax2.set_title('(B) Temporal & Spatial Radius Robustness (HR@10)', fontweight='bold')
    ax2.legend(loc='upper right', fontsize=7.6, ncol=2, framealpha=0.95)
    ax2.grid(axis='y', linestyle='--', alpha=0.4)

    plt.suptitle('Illustrative Rule-Based Context Adaptation & Evaluation Robustness Across Regimes',
                 fontsize=11.2, fontweight='bold', y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(VIZ_DIR, "fig5_context_reranking.png")
    plt.savefig(out)
    plt.close()
    print(f"Saved: {out}")


def main():
    print("=== Generating Authentic Data-Driven Visualizations (Step 06) ===")
    plot_poi_catalog()
    plot_regional_seasonal_sentiment()
    plot_tourist_personas()
    plot_evaluation_metrics()
    plot_context_reranking()
    print("All 5 high-resolution figures generated in:", VIZ_DIR)


if __name__ == '__main__':
    main()
