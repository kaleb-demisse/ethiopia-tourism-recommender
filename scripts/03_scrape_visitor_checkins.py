#!/usr/bin/env python3
"""Harvest geo-tagged Ethiopian visitor check-ins from iNaturalist and Wikimedia Commons."""

import os
import re
import sys
import time
import pandas as pd
import requests

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
os.makedirs(RAW_DIR, exist_ok=True)

HEADERS_API = {
    'User-Agent': 'EthiopiaTourismRecommender/1.0 (https://github.com/kaleb-demisse/ethiopia-tourism-recommender)'
}

ETHIOPIA_GEO_HUBS = [
    ('Addis Ababa Center', 9.0300, 38.7500),
    ('Addis Entoto', 9.0800, 38.7600),
    ('Addis Bole', 8.9900, 38.7900),
    ('Lalibela', 12.0319, 39.0411),
    ('Gondar', 12.6080, 37.4690),
    ('Axum', 14.1310, 38.7200),
    ('Yeha & Adwa', 14.2870, 39.0170),
    ('Wukro Tigray', 13.7900, 39.6000),
    ('Harar Jugol', 9.3100, 42.1300),
    ('Dire Dawa', 9.5930, 41.8660),
    ('Bahir Dar', 11.5900, 37.3900),
    ('Blue Nile Falls', 11.4900, 37.5880),
    ('Hawassa', 7.0600, 38.4700),
    ('Bishoftu Lakes', 8.7500, 38.9800),
    ('Lake Ziway & Langano', 7.9200, 38.7300),
    ('Arba Minch', 6.0200, 37.5500),
    ('Konso Cultural Landscape', 5.3300, 37.4300),
    ('Tiya & Melka Kunture', 8.4330, 38.6170),
    ('Simien Mountains', 13.2500, 38.0600),
    ('Simien Ras Dashen', 13.2370, 38.3720),
    ('Bale Mountains Dinsho', 7.1000, 39.7800),
    ('Bale Sanetti Plateau', 6.8300, 39.8700),
    ('Omo Valley Jinka', 5.7800, 36.5600),
    ('Danakil Dallol', 14.2420, 40.3000),
    ('Erta Ale', 13.6000, 40.6600),
    ('Awash National Park', 8.9200, 40.0200),
]

BOT_PATTERNS = re.compile(
    r'(?:bot\b|^bot_|flickreviewr|schlurcher|panoramio|uploadbot|commons\s*sibi|cropbot|rotatebot)',
    re.IGNORECASE
)


def month_to_season(month: int | None) -> str:
    if not month or month < 1 or month > 12:
        return "Unknown"
    if month in (10, 11, 12, 1):
        return "Dry Peak (Bega)"
    if month in (2, 3, 4, 5):
        return "Small Rains (Belg)"
    return "Rainy (Kiremt)"


def parse_date_and_month(date_str: str) -> tuple[str, int | None]:
    if not date_str:
        return "", None
    s = str(date_str).strip()
    m = re.search(r'(\d{4})[-:](\d{2})[-:](\d{2})', s)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1990 <= y <= 2030 and 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}", mo
    return "", None


def scrape_inaturalist(max_pages: int = 120) -> list[dict]:
    print("\n=== 1. Harvesting Geo-Tagged Visitor Observations from iNaturalist (Ethiopia, place_id=6846) ===")
    session = requests.Session()
    session.headers.update(HEADERS_API)

    records = []
    id_below = None
    for page in range(1, max_pages + 1):
        params = {
            'place_id': 6846,
            'per_page': 200,
            'order_by': 'id',
            'order': 'desc',
        }
        if id_below is not None:
            params['id_below'] = id_below

        resp_json = None
        for attempt in range(3):
            try:
                r = session.get('https://api.inaturalist.org/v1/observations', params=params, timeout=25)
                if r.status_code == 429:
                    time.sleep(2.5 * (attempt + 1))
                    continue
                if r.status_code == 200:
                    resp_json = r.json()
                    break
            except Exception as e:
                time.sleep(1.5)
        if not resp_json:
            print(f"  Stopping at page {page} (empty response)")
            break

        results = resp_json.get('results', [])
        if not results:
            break

        id_below = results[-1]['id']
        for ob in results:
            geo = (ob.get('geojson') or {}).get('coordinates')
            user_obj = ob.get('user') or {}
            login = str(user_obj.get('login') or '').strip()
            if not geo or len(geo) < 2 or not login:
                continue
            lon, lat = float(geo[0]), float(geo[1])
            if not (3.0 <= lat <= 15.5 and 32.5 <= lon <= 48.5):
                continue

            # Exclude obscured/coarse coordinate records > 15km inaccuracy if positional_accuracy is very large
            pos_acc = ob.get('positional_accuracy')
            if pos_acc and float(pos_acc) > 15000:
                continue

            date_iso, mo = parse_date_and_month(ob.get('observed_on') or ob.get('time_observed_at') or '')
            if not date_iso:
                continue

            taxon = ob.get('taxon') or {}
            taxon_group = str(taxon.get('iconic_taxon_name') or 'Wildlife')
            species = str(taxon.get('preferred_common_name') or taxon.get('name') or taxon_group)

            records.append({
                'checkin_id': f"inat_{ob['id']}",
                'source': 'iNaturalist',
                'user_id': f"inat:{login}",
                'user_handle': login,
                'latitude': round(lat, 6),
                'longitude': round(lon, 6),
                'observed_date': date_iso,
                'visit_month': mo,
                'visit_season': month_to_season(mo),
                'activity_context': f"{taxon_group}: {species}"[:80],
                'place_guess': str(ob.get('place_guess') or '').strip()[:120],
                'engagement_faves': int(ob.get('faves_count') or 0),
                'quality_grade': str(ob.get('quality_grade') or 'casual'),
            })

        if page % 15 == 0:
            uniq_u = len(set(r['user_id'] for r in records))
            print(f"  Page {page}/{max_pages}: {len(records)} geo check-ins ({uniq_u} unique observers)")
        time.sleep(0.15)

    print(f"Total iNaturalist geo check-ins: {len(records)}")
    return records


def scrape_wikimedia_commons() -> list[dict]:
    print("\n=== 2. Harvesting Geo-Tagged Travel Photography from Wikimedia Commons ===")
    session = requests.Session()
    session.headers.update(HEADERS_API)

    def get_json_with_retry(params: dict) -> dict | None:
        for attempt in range(5):
            try:
                r = session.get('https://commons.wikimedia.org/w/api.php', params=params, timeout=30)
                if r.status_code == 200:
                    j = r.json()
                    if 'error' in j:
                        time.sleep(2.5 * (attempt + 1))
                        continue
                    return j
                if r.status_code in (429, 500, 502, 503, 504):
                    wait_s = float(r.headers.get('Retry-After', 2.5 * (attempt + 1)))
                    time.sleep(min(wait_s, 12.0))
                    continue
                print(f"  Wikimedia HTTP {r.status_code}", file=sys.stderr)
                return None
            except Exception as e:
                time.sleep(2.0 * (attempt + 1))
        return None

    geo_by_pid = {}
    for hub_name, hlat, hlon in ETHIOPIA_GEO_HUBS:
        data = get_json_with_retry({
            'action': 'query',
            'list': 'geosearch',
            'gscoord': f'{hlat}|{hlon}',
            'gsradius': 10000,  # MediaWiki geosearch API max
            'gsnamespace': 6,
            'gslimit': 500,
            'format': 'json',
        })
        gs = (data or {}).get('query', {}).get('geosearch', [])
        hub_new = 0
        for item in gs:
            pid = str(item['pageid'])
            if pid not in geo_by_pid:
                geo_by_pid[pid] = {
                    'title': item.get('title', ''),
                    'lat': float(item['lat']),
                    'lon': float(item['lon']),
                    'hub': hub_name,
                }
                hub_new += 1
        print(f"  {hub_name}: +{hub_new} new geo-tagged files (cumulative={len(geo_by_pid)})", flush=True)
        time.sleep(0.9)

    records = []
    all_pids = list(geo_by_pid.keys())
    for start in range(0, len(all_pids), 50):
        batch = all_pids[start:start + 50]
        # Fetch in 50-id batches so uploader history isn't truncated at 10 results
        data = get_json_with_retry({
            'action': 'query',
            'pageids': '|'.join(batch),
            'prop': 'imageinfo',
            'iiprop': 'user|timestamp|extmetadata',
            'iilimit': 20,
            'format': 'json',
        })
        pages = (data or {}).get('query', {}).get('pages', {})

        for pid, p in pages.items():
            meta = geo_by_pid.get(str(pid))
            ii_list = p.get('imageinfo') or []
            if not meta or not ii_list:
                continue

            uploader = ''
            upload_ts = ''
            ext_date = ''
            for rev in reversed(ii_list):
                cand_u = str(rev.get('user') or '').strip()
                if cand_u and not BOT_PATTERNS.search(cand_u):
                    uploader = cand_u
                    upload_ts = str(rev.get('timestamp') or '')
                    break
            if not uploader:
                continue

            extmeta = (ii_list[0].get('extmetadata') or {})
            if 'DateTimeOriginal' in extmeta and extmeta['DateTimeOriginal'].get('value'):
                ext_date = str(extmeta['DateTimeOriginal']['value'])

            date_iso, mo = parse_date_and_month(ext_date)
            if not date_iso:
                date_iso, mo = parse_date_and_month(upload_ts)
            if not date_iso:
                continue

            title_clean = str(meta['title']).replace('File:', '').rsplit('.', 1)[0]
            records.append({
                'checkin_id': f"wm_{pid}",
                'source': 'WikimediaCommons',
                'user_id': f"wm:{uploader}",
                'user_handle': uploader,
                'latitude': round(meta['lat'], 6),
                'longitude': round(meta['lon'], 6),
                'observed_date': date_iso,
                'visit_month': mo,
                'visit_season': month_to_season(mo),
                'activity_context': f"Heritage/Travel Photo: {title_clean}"[:80],
                'place_guess': meta['hub'],
                'engagement_faves': 0,
                'quality_grade': 'commons_geotagged',
            })
        time.sleep(0.35)

    print(f"Total Wikimedia Commons geo check-ins: {len(records)}")
    return records


def main():
    csv_path = os.path.join(RAW_DIR, "ethiopia_visitor_checkins.csv")
    json_path = os.path.join(RAW_DIR, "ethiopia_visitor_checkins.json")

    if '--refresh-wm-only' in sys.argv and os.path.exists(csv_path):
        old_df = pd.read_csv(csv_path)
        inat = old_df[old_df['source'] == 'iNaturalist'].to_dict(orient='records')
        print(f"Loaded {len(inat)} cached iNaturalist records from disk; refreshing Wikimedia Commons...")
    else:
        inat = scrape_inaturalist(max_pages=120)

    wm = scrape_wikimedia_commons()

    combined = inat + wm
    df = pd.DataFrame(combined).drop_duplicates(subset=['checkin_id']).reset_index(drop=True)

    df.to_csv(csv_path, index=False)
    df.to_json(json_path, orient='records', indent=2, force_ascii=False)

    print(f"\n=== Visitor Check-In Telemetry Harvest Complete ===")
    print(f"Total Verified Geo Check-ins: {len(df)}")
    print("Source breakdown:", df['source'].value_counts().to_dict())
    print("Unique Visitor Accounts:", df['user_id'].nunique())
    user_days = df.groupby('user_id')['observed_date'].nunique()
    print("Visitors with >=2 distinct observation days:", int((user_days >= 2).sum()))
    print("Seasonal distribution:", df['visit_season'].value_counts().to_dict())


if __name__ == '__main__':
    main()
