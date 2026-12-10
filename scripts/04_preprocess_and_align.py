#!/usr/bin/env python3
"""Preprocess POI catalogs, compute VADER review sentiment, and spatially match check-ins."""

import json
import math
import os
import re
import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(PROC_DIR, exist_ok=True)


SECTION_EXACT_MAP = {
    'eat': 'Culinary & Dining',
    'drink': 'Culinary & Dining',
    'restaurant': 'Culinary & Dining',
    'cafe': 'Culinary & Dining',
    'sleep': 'Hospitality & Lodges',
    'hotel': 'Hospitality & Lodges',
    'alpine_hut': 'Hospitality & Lodges',
    'wilderness_hut': 'Hospitality & Lodges',
    'buy': 'Markets & Handicrafts',
    'market': 'Markets & Handicrafts',
    'church building': 'Religious & Spiritual',
    'monastery': 'Religious & Spiritual',
    'mosque': 'Religious & Spiritual',
    'national park': 'Nature & Adventure',
    'lake': 'Nature & Adventure',
    'waterfall': 'Nature & Adventure',
    'mountain': 'Nature & Adventure',
    'volcano': 'Nature & Adventure',
    'hot spring': 'Nature & Adventure',
    'viewpoint': 'Nature & Adventure',
    'camp_site': 'Nature & Adventure',
    'picnic_site': 'Nature & Adventure',
    'zoo': 'Nature & Adventure',
    'museum': 'Historical & Heritage',
    'gallery': 'Historical & Heritage',
    'archaeological site': 'Historical & Heritage',
    'heritage site': 'Historical & Heritage',
    'unesco world heritage site': 'Historical & Heritage',
    'castle': 'Historical & Heritage',
    'palace': 'Historical & Heritage',
    'monument': 'Historical & Heritage',
}

NAME_RULES = [
    ('Hospitality & Lodges', re.compile(
        r'\b(hotel|lodge|resort|inn|hostel|guesthouse|guest house|motel|pension|suites|residence)\b', re.I)),
    ('Culinary & Dining', re.compile(
        r'\b(cafe|café|coffee|restaurant|bistro|eatery|bar|brewery|tej|bakery|kitchen|pastry|roastery|pizzeria|steak)\b', re.I)),
    ('Markets & Handicrafts', re.compile(
        r'\b(market|mercato|merkato|bazaar|shola|souvenir|artisan|handicraft|weaving|craft\s*shop|mall)\b', re.I)),
    ('Religious & Spiritual', re.compile(
        r'\b(church|bete\s|bet\s|cathedral|monastery|mosque|shrine|debre\s|debri\s|mariam|maryam|'
        r'giorgis|medhane|zion|tsion|selassie|gabriel|mikael|tekla|aw\s|sheikh|imam|synagogue|abuna)\b', re.I)),
    ('Nature & Adventure', re.compile(
        r'\b(national\s*park|park|lake|tana|langano|ziway|awasa|hawassa|chamo|abaya|karum|assal|afrera|'
        r'waterfall|falls|tissisat|mountain|mount|mt\.|terara|ras\s*dashen|entoto|volcano|erta\s*ale|'
        r'dallol|crater|caldera|hot\s*spring|filwoha|canyon|gorge|valley|cave|sof\s*omar|forest|reserve|'
        r'sanctuary|wildlife|hippo|crocodile|botanic|simien|bale|awash|nechisar|gambela|mag[oi]|chebera|'
        r'viewpoint|view\s*point|pass|plateau|island|peninsula|wetland|swamp)\b', re.I)),
    ('Historical & Heritage', re.compile(
        r'\b(museum|palace|castle|fasil|ghebbi|obelisk|stele|stela|stelae|tiya|monolith|archaeolog|'
        r'ruin|tomb|statue|monument|memorial|square|meskel|gate|jugol|rimbaud|menelik|haile|taitu|'
        r'yeha|dungur|melka\s*kunture|aksum|axum|adwa|theatre|archive|library|cultural\s*center|'
        r'historical|heritage|ancient|fortress|bridge|bath|fountain)\b', re.I)),
]


def classify_poi(row: pd.Series) -> str:
    sec = str(row.get('raw_section', '')).strip().lower()
    if sec in SECTION_EXACT_MAP:
        # Guard against rare OSM/Wikivoyage tag mismatches using POI name when sec == 'museum' for a Hotel
        name = str(row.get('name', ''))
        if sec in ('museum', 'viewpoint', 'camp_site') and NAME_RULES[0][1].search(name):
            return 'Hospitality & Lodges'
        return SECTION_EXACT_MAP[sec]

    name = str(row.get('name', ''))
    for cat, pat in NAME_RULES:
        if pat.search(name):
            return cat

    desc = str(row.get('description', ''))
    for cat, pat in NAME_RULES:
        if pat.search(desc):
            return cat

    if sec in ('do', 'cultural heritage', 'tourist attraction'):
        return 'Cultural & Scenic' if 'do' in sec else 'Historical & Heritage'
    return 'Historical & Heritage'


def enrich_poi_context(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['category'] = df.apply(classify_poi, axis=1)

    text_combo = (df['name'].fillna('') + ' ' + df['raw_section'].fillna('') + ' ' + df['description'].fillna('')).str.lower()

    indoor_override = (
        df['category'].isin(['Hospitality & Lodges', 'Culinary & Dining']) |
        df['raw_section'].str.lower().isin(['museum', 'gallery', 'sleep', 'eat', 'drink', 'hotel']) |
        text_combo.str.contains(r'\bmuseum\b|\bgallery\b|\blibrary\b|\barchive\b|\bcathedral\b|\bpalace\b', regex=True)
    )
    outdoor_signal = (
        df['category'].eq('Nature & Adventure') |
        df['raw_section'].str.lower().isin(['viewpoint', 'camp_site', 'national park', 'lake', 'waterfall', 'mountain', 'volcano', 'hot spring', 'market', 'buy']) |
        text_combo.str.contains(r'\bviewpoint\b|\bhike\b|\btrek\b|\bopen-air\b|\bcrater\b|\bwaterfall\b|\bpark\b|\blake\b|\brocks?\b|\bstele\b|\bobelisk\b|\bmarket\b|\bdesert\b|\bbotanic(?:al)?\b|\bgarden\b|\bbridge\b', regex=True)
    )
    df['is_outdoor'] = (~indoor_override & outdoor_signal) | (df['category'] == 'Nature & Adventure')

    meat_nightlife_re = re.compile(
        r'\b(steak|kitfo|tibs|kurt|butcher|bar\b|pub\b|brewery|nightclub|night\s*club|lounge|wine|liquor|grill|bbq)\b',
        re.I,
    )
    df['fasting_conflict'] = (
        df['category'].isin(['Culinary & Dining']) &
        text_combo.apply(lambda s: bool(meat_nightlife_re.search(s)))
    )

    df['is_lalibela_heritage'] = (
        (df['destination'] == 'Lalibela') &
        df['category'].isin(['Religious & Spiritual', 'Historical & Heritage'])
    )

    df['rich_text'] = (
        df['name'].fillna('') + ' ' +
        df['destination'].fillna('') + ' ' +
        df['category'].fillna('') + ' ' +
        df['raw_section'].fillna('') + ' ' +
        df['description'].fillna('')
    ).str.strip()

    df.insert(0, 'attraction_id', [f"POI_{i+1:04d}" for i in range(len(df))])
    return df


def analyze_review_sentiment(reviews_csv: str) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    df = pd.read_csv(reviews_csv)
    analyzer = SentimentIntensityAnalyzer()
    analyzer.lexicon.update({
        'unforgettable': 3.2,
        'breathtaking': 3.2,
        'seamless': 2.2,
        'hospitable': 2.4,
        'knowledgeable': 2.0,
        'attentive': 2.0,
        'authentic': 1.8,
        'spectacular': 3.0,
        'disrespectful': -3.0,
        'mismanaged': -2.6,
        'overcharged': -2.6,
        'scam': -3.2,
        'delayed': -1.4,
        'muddy': -1.3,
        'cancelled': -1.8,
        'unresponsive': -2.4,
        'chaotic': -2.0,
    })

    scores = []
    for _, row in df.iterrows():
        txt = f"{row.get('review_title', '')}. {row.get('review_text', '')}".strip()
        vs = analyzer.polarity_scores(txt)
        scores.append(vs)

    score_df = pd.DataFrame(scores)
    df['vader_pos'] = score_df['pos'].round(4)
    df['vader_neu'] = score_df['neu'].round(4)
    df['vader_neg'] = score_df['neg'].round(4)
    df['vader_compound'] = score_df['compound'].round(4)
    df['sentiment_label'] = df['vader_compound'].apply(
        lambda c: 'Positive' if c >= 0.05 else ('Negative' if c <= -0.05 else 'Neutral')
    )

    exp_rows = []
    for _, row in df.iterrows():
        dests = [d.strip() for d in str(row['mentioned_destinations']).split(';') if d.strip()]
        if not dests:
            dests = [str(row['primary_destination'])]
        for d in dests:
            exp_rows.append({
                'destination': d,
                'visit_season': row['visit_season'],
                'rating': float(row['rating']),
                'vader_compound': float(row['vader_compound']),
                'is_positive': 1 if row['sentiment_label'] == 'Positive' else 0,
                'is_negative': 1 if row['sentiment_label'] == 'Negative' else 0,
            })

    exp_df = pd.DataFrame(exp_rows)
    regional = (
        exp_df.groupby('destination', as_index=False)
        .agg(
            review_mentions=('vader_compound', 'count'),
            mean_rating=('rating', 'mean'),
            mean_vader_compound=('vader_compound', 'mean'),
            positive_pct=('is_positive', lambda s: 100.0 * s.mean()),
            negative_pct=('is_negative', lambda s: 100.0 * s.mean()),
        )
        .sort_values('review_mentions', ascending=False)
    )
    regional['mean_rating'] = regional['mean_rating'].round(3)
    regional['mean_vader_compound'] = regional['mean_vader_compound'].round(4)
    regional['positive_pct'] = regional['positive_pct'].round(1)
    regional['negative_pct'] = regional['negative_pct'].round(1)

    seasonal = (
        df.groupby('visit_season', as_index=False)
        .agg(
            review_count=('vader_compound', 'count'),
            mean_rating=('rating', 'mean'),
            mean_vader_compound=('vader_compound', 'mean'),
            negative_pct=('sentiment_label', lambda s: 100.0 * (s == 'Negative').mean()),
        )
    )

    top_countries = df['country'].value_counts().head(12).to_dict()
    demographics = df['demographic'].value_counts().to_dict()

    summary = {
        'total_reviews': int(len(df)),
        'mean_rating': round(float(df['rating'].mean()), 4),
        'mean_vader_compound': round(float(df['vader_compound'].mean()), 4),
        'sentiment_distribution': df['sentiment_label'].value_counts().to_dict(),
        'seasonal_breakdown': seasonal.round(4).to_dict(orient='records'),
        'top_countries': top_countries,
        'demographics': demographics,
    }
    return df, regional, summary


def vectorized_nearest_poi(
    checkins: pd.DataFrame,
    pois: pd.DataFrame,
    max_dist_km: float = 15.0,
) -> pd.DataFrame:
    """Maps every real visitor GPS coordinate to the nearest verified Ethiopian POI."""
    c_lat = np.radians(checkins['latitude'].to_numpy(dtype=np.float64))[:, None]
    c_lon = np.radians(checkins['longitude'].to_numpy(dtype=np.float64))[:, None]
    p_lat = np.radians(pois['latitude'].to_numpy(dtype=np.float64))[None, :]
    p_lon = np.radians(pois['longitude'].to_numpy(dtype=np.float64))[None, :]

    n_check = len(checkins)
    batch_size = 2000
    best_idx = np.empty(n_check, dtype=np.int32)
    best_dist = np.empty(n_check, dtype=np.float64)

    for start in range(0, n_check, batch_size):
        end = min(n_check, start + batch_size)
        dlat = p_lat - c_lat[start:end]
        dlon = p_lon - c_lon[start:end]
        a = (
            np.sin(dlat / 2.0) ** 2 +
            np.cos(c_lat[start:end]) * np.cos(p_lat) * (np.sin(dlon / 2.0) ** 2)
        )
        dist = 6371.0 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
        idx_chunk = np.argmin(dist, axis=1)
        best_idx[start:end] = idx_chunk
        best_dist[start:end] = dist[np.arange(end - start), idx_chunk]

    matched = checkins.copy()
    matched['attraction_id'] = pois['attraction_id'].iloc[best_idx].values
    matched['attraction_name'] = pois['name'].iloc[best_idx].values
    matched['destination'] = pois['destination'].iloc[best_idx].values
    matched['category'] = pois['category'].iloc[best_idx].values
    matched['dist_km'] = np.round(best_dist, 3)

    matched = matched[matched['dist_km'] <= max_dist_km].copy().reset_index(drop=True)
    return matched


def build_visitor_interaction_matrix(
    matched_checkins: pd.DataFrame,
    regional_df: pd.DataFrame,
    pois: pd.DataFrame,
    min_user_pois: int = 4,
    min_poi_users: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Aggregates verified repeat-visitor check-ins into a clean user-POI interaction matrix.
    Affinity intensity [1.0, 5.0] is derived deterministically from real observed engagement:
    raw_eng = checkin_count + 0.5 * (distinct_visit_days - 1) + 0.25 * total_faves
    mapped via bounded log scaling so rating intensity reflects authentic visit depth
    without synthetic noise.
    """
    agg = (
        matched_checkins.groupby(['user_id', 'attraction_id'], as_index=False)
        .agg(
            source=('source', lambda s: '+'.join(sorted(set(s)))),
            attraction_name=('attraction_name', 'first'),
            destination=('destination', 'first'),
            category=('category', 'first'),
            checkin_count=('checkin_id', 'count'),
            distinct_visit_days=('observed_date', 'nunique'),
            total_faves=('engagement_faves', 'sum'),
            mean_dist_km=('dist_km', 'mean'),
            visit_season=('visit_season', lambda s: s.mode().iloc[0] if len(s.mode()) else 'Unknown'),
            first_visit=('observed_date', 'min'),
            last_visit=('observed_date', 'max'),
        )
    )
    agg['mean_dist_km'] = agg['mean_dist_km'].round(3)

    # Record per-user chronological visit order before stripping exact calendar dates
    agg = agg.sort_values(['user_id', 'first_visit', 'last_visit', 'attraction_id']).reset_index(drop=True)
    agg['visit_sequence'] = agg.groupby('user_id').cumcount() + 1
    agg = agg.drop(columns=['first_visit', 'last_visit'])

    # Shuffle raw usernames before assigning sequential anonymous IDs so IDs cannot leak handle order
    rng_anon = np.random.default_rng(2026)
    shuffled_uids = rng_anon.permutation(sorted(agg['user_id'].unique()))
    anon_map = {uid: f"U_{i+1:04d}" for i, uid in enumerate(shuffled_uids)}
    agg['user_id'] = agg['user_id'].map(anon_map)
    agg = agg.sort_values(['user_id', 'attraction_id']).reset_index(drop=True)

    reg_map = regional_df.set_index('destination')['mean_vader_compound'].to_dict()
    global_sent = round(float(regional_df['mean_vader_compound'].mean()), 4) if len(regional_df) else 0.75
    agg['destination_sentiment'] = agg['destination'].map(lambda d: reg_map.get(d, global_sent))

    raw_eng = (
        agg['checkin_count'].astype(float) +
        0.5 * np.maximum(0.0, agg['distinct_visit_days'].astype(float) - 1.0) +
        0.25 * agg['total_faves'].astype(float)
    )
    # Cap at 98th percentile so extreme-volume observers do not compress normal visitor scale
    cap_val = max(float(np.percentile(raw_eng, 98)), 10.0)
    log_num = np.log1p(raw_eng)
    log_den = math.log1p(cap_val)
    base_min = math.log1p(1.0)
    scaled = np.clip((log_num - base_min) / max(1e-9, (log_den - base_min)), 0.0, 1.0)
    agg['rating'] = np.round(1.0 + 4.0 * scaled, 3)

    core = agg.copy()
    for _ in range(5):
        u_counts = core['user_id'].value_counts()
        i_counts = core['attraction_id'].value_counts()
        next_core = core[
            core['user_id'].isin(u_counts[u_counts >= min_user_pois].index) &
            core['attraction_id'].isin(i_counts[i_counts >= min_poi_users].index)
        ].copy()
        if len(next_core) == len(core):
            break
        core = next_core

    core = core.sort_values(['user_id', 'attraction_id']).reset_index(drop=True)

    stats = {
        'total_raw_checkins': int(len(matched_checkins)),
        'all_unique_pairs': int(len(agg)),
        'all_unique_visitors': int(agg['user_id'].nunique()),
        'all_visited_pois': int(agg['attraction_id'].nunique()),
        'core_min_user_pois': min_user_pois,
        'core_min_poi_users': min_poi_users,
        'core_interactions': int(len(core)),
        'core_users': int(core['user_id'].nunique()),
        'core_pois': int(core['attraction_id'].nunique()),
        'core_sparsity': round(1.0 - len(core) / max(1, core['user_id'].nunique() * core['attraction_id'].nunique()), 4),
        'core_rating_mean': round(float(core['rating'].mean()), 4) if len(core) else 0.0,
        'core_rating_std': round(float(core['rating'].std()), 4) if len(core) else 0.0,
        'engagement_cap_98pct': round(cap_val, 3),
        'mean_match_dist_km': round(float(core['mean_dist_km'].mean()), 3) if len(core) else 0.0,
        'dist_within_0_5km_pct': round(100.0 * float((core['mean_dist_km'] <= 0.5).mean()), 1) if len(core) else 0.0,
        'dist_within_1km_pct': round(100.0 * float((core['mean_dist_km'] <= 1.0).mean()), 1) if len(core) else 0.0,
        'dist_within_5km_pct': round(100.0 * float((core['mean_dist_km'] <= 5.0).mean()), 1) if len(core) else 0.0,
        'source_pair_counts': core['source'].value_counts().to_dict() if len(core) else {},
    }
    return agg, core, stats


def main():
    print("=== Step 04: Preprocessing, VADER Sentiment & Spatial Visitor Alignment ===")
    pois_raw = pd.read_csv(os.path.join(RAW_DIR, "ethiopia_pois_multisource.csv"))
    pois_enriched = enrich_poi_context(pois_raw)
    pois_out = os.path.join(PROC_DIR, "attractions_enriched.csv")
    pois_enriched.to_csv(pois_out, index=False)
    print(f"1. Enriched POI Catalog saved: {len(pois_enriched)} POIs")
    print("   Categories:", pois_enriched['category'].value_counts().to_dict())

    reviews_df, regional_df, sent_summary = analyze_review_sentiment(
        os.path.join(RAW_DIR, "ethiopia_safaribookings_reviews.csv")
    )
    reviews_df.to_csv(os.path.join(PROC_DIR, "reviews_sentiment_analyzed.csv"), index=False)
    regional_df.to_csv(os.path.join(PROC_DIR, "regional_sentiment_summary.csv"), index=False)
    with open(os.path.join(PROC_DIR, "sentiment_summary.json"), 'w') as f:
        json.dump(sent_summary, f, indent=2)
    print(f"2. VADER Sentiment complete over {len(reviews_df)} SafariBookings reviews")
    print(f"   Mean Rating: {sent_summary['mean_rating']} | Mean VADER: {sent_summary['mean_vader_compound']}")
    print("   Distribution:", sent_summary['sentiment_distribution'])

    checkins_df = pd.read_csv(os.path.join(RAW_DIR, "ethiopia_visitor_checkins.csv"))
    matched = vectorized_nearest_poi(checkins_df, pois_enriched, max_dist_km=15.0)
    matched.to_csv(os.path.join(PROC_DIR, "visitor_checkins_matched.csv"), index=False)

    all_pairs, core_pairs, matrix_stats = build_visitor_interaction_matrix(
        matched, regional_df, pois_enriched, min_user_pois=4, min_poi_users=2
    )
    all_pairs.to_csv(os.path.join(PROC_DIR, "user_item_interactions_all.csv"), index=False)
    core_pairs.to_csv(os.path.join(PROC_DIR, "user_item_interactions.csv"), index=False)

    with open(os.path.join(PROC_DIR, "interaction_stats.json"), 'w') as f:
        json.dump(matrix_stats, f, indent=2)

    print(f"3. Spatial Telemetry Alignment (<=15 km to verified Ethiopian POIs):")
    print(f"   Matched check-ins: {len(matched)} / {len(checkins_df)}")
    print(f"   All unique (user, POI) pairs: {matrix_stats['all_unique_pairs']} across {matrix_stats['all_unique_visitors']} visitors & {matrix_stats['all_visited_pois']} POIs")
    print(f"   Collaborative Core (>=4 POIs/user, >=2 users/POI): {matrix_stats['core_interactions']} interactions | {matrix_stats['core_users']} users x {matrix_stats['core_pois']} POIs | Sparsity={matrix_stats['core_sparsity']}")
    print(f"   Affinity Rating Mean={matrix_stats['core_rating_mean']}, Std={matrix_stats['core_rating_std']}, Mean Distance={matrix_stats['mean_match_dist_km']} km")


if __name__ == '__main__':
    main()
