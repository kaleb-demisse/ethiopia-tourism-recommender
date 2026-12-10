#!/usr/bin/env python3
"""Collect and deduplicate Ethiopian tourism POIs from Wikivoyage, Atlas Obscura, Wikidata, and HDX OSM."""

import io
import os
import re
import sqlite3
import sys
import time
import math
import zipfile
import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
os.makedirs(RAW_DIR, exist_ok=True)

HEADERS_API = {
    'User-Agent': 'EthiopiaTourismRecommender/1.0 (https://github.com/kaleb-demisse/ethiopia-tourism-recommender)'
}
HEADERS_WEB = {
    'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36'
}

WIKIVOYAGE_DESTINATIONS = [
    ('Addis_Ababa', 'Addis Ababa'),
    ('Lalibela', 'Lalibela'),
    ('Gondar', 'Gondar'),
    ('Axum', 'Axum'),
    ('Harar', 'Harar'),
    ('Bahir_Dar', 'Bahir Dar'),
    ('Hawassa', 'Hawassa'),
    ('Arba_Minch', 'Arba Minch'),
    ('Dire_Dawa', 'Dire Dawa'),
    ('Tiya', 'Tiya'),
    ('Simien_Mountains_National_Park', 'Simien Mountains'),
    ('Bale_Mountains_National_Park', 'Bale Mountains'),
    ('Omo_Valley', 'Omo Valley'),
    ('Danakil_Depression', 'Danakil Depression'),
    ('Awash_National_Park', 'Awash National Park'),
]

HUB_CENTERS = [
    ('Addis Ababa', 9.03, 38.74),
    ('Lalibela', 12.032, 39.041),
    ('Gondar', 12.608, 37.469),
    ('Axum', 14.131, 38.72),
    ('Harar', 9.31, 42.13),
    ('Bahir Dar', 11.59, 37.39),
    ('Hawassa', 7.06, 38.47),
    ('Arba Minch', 6.02, 37.55),
    ('Dire Dawa', 9.59, 41.86),
    ('Tiya', 8.43, 38.61),
    ('Simien Mountains', 13.25, 38.06),
    ('Bale Mountains', 6.95, 39.82),
    ('Omo Valley', 5.45, 36.45),
    ('Danakil Depression', 14.10, 40.38),
    ('Awash National Park', 8.92, 40.02),
]


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371.0 * 2.0 * math.asin(math.sqrt(min(1.0, a)))


def nearest_destination_hub(lat: float, lon: float, fallback: str = "Regional Ethiopia") -> str:
    best_name, best_d = fallback, 9999.0
    for name, hlat, hlon in HUB_CENTERS:
        d = haversine_km(lat, lon, hlat, hlon)
        if d < best_d:
            best_d = d
            best_name = name
    return best_name if best_d <= 120.0 else fallback


def dms_or_float_to_deg(val: str) -> float | None:
    if not val:
        return None
    try:
        return float(val)
    except ValueError:
        pass
    m = re.match(r'(\d+)°\s*(\d+)?′?\s*(\d+(?:\.\d+)?)?″?\s*([NSEW])', val.strip())
    if m:
        deg = float(m.group(1))
        mins = float(m.group(2) or 0)
        secs = float(m.group(3) or 0)
        hemi = m.group(4)
        res = deg + mins / 60.0 + secs / 3600.0
        return -res if hemi in ('S', 'W') else res
    return None


def scrape_wikivoyage() -> list[dict]:
    print("=== 1. Scraping Wikivoyage (with redirects=1 & Geo Parsing) ===")
    all_pois = []

    for page_slug, dest_label in WIKIVOYAGE_DESTINATIONS:
        url = f"https://en.wikivoyage.org/w/api.php?action=parse&page={page_slug}&redirects=1&prop=text&format=json"
        try:
            resp = requests.get(url, headers=HEADERS_API, timeout=15)
            if resp.status_code != 200:
                continue
            data = resp.json()
            html = data.get('parse', {}).get('text', {}).get('*', '')
            if not html:
                continue
        except Exception as e:
            print(f"  Error fetching {page_slug}: {e}", file=sys.stderr)
            continue

        soup = BeautifulSoup(html, 'html.parser')
        current_section = "General"
        page_count = 0

        for elem in soup.find_all(['h2', 'h3', 'bdi', 'li', 'div']):
            if elem.name in ['h2', 'h3']:
                sec_clean = re.sub(r'\[edit.*?\]', '', elem.get_text()).strip()
                if any(k in sec_clean.lower() for k in ['see', 'do', 'eat', 'drink', 'sleep', 'buy']):
                    current_section = sec_clean
                elif any(k in sec_clean.lower() for k in ['get in', 'get around', 'understand', 'go next', 'stay safe', 'cope']):
                    current_section = "Skip"
                continue

            if current_section == "Skip":
                continue

            is_vcard = 'vcard' in elem.get('class', [])
            if not is_vcard:
                continue
            if elem.name not in ['bdi', 'li', 'div'] or elem.find(class_='vcard'):
                continue

            name_elem = elem.find('span', class_='listing-name') or elem.find('b')
            if not name_elem:
                continue
            name = name_elem.get_text().strip()
            if not name or len(name) < 3 or name.lower() in ['edit', 'see', 'do', 'eat', 'sleep']:
                continue
            if re.search(r'\b(airport|bus station|autobus|railway station|ticket office|avenue|terminal|esco|asco)\b', name, re.I):
                continue

            lat, lon = None, None
            lat_el = elem.find(class_='latitude')
            lon_el = elem.find(class_='longitude')
            if lat_el and lon_el:
                lat = dms_or_float_to_deg(lat_el.get_text(strip=True))
                lon = dms_or_float_to_deg(lon_el.get_text(strip=True))
            if lat is None:
                geo_span = elem.find('span', class_='listing-coordinates')
                if geo_span and geo_span.get('data-lat') and geo_span.get('data-lon'):
                    lat = dms_or_float_to_deg(geo_span.get('data-lat'))
                    lon = dms_or_float_to_deg(geo_span.get('data-lon'))
            if lat is None and elem.get('data-lat') and elem.get('data-lon'):
                lat = dms_or_float_to_deg(elem.get('data-lat'))
                lon = dms_or_float_to_deg(elem.get('data-lon'))

            if lat is not None and lon is not None:
                if not (3.0 <= lat <= 15.5 and 32.5 <= lon <= 48.5):
                    lat, lon = None, None

            desc_elem = elem.find('span', class_='listing-content')
            if desc_elem:
                desc = desc_elem.get_text(' ', strip=True)
            else:
                desc = elem.get_text(' ', strip=True).replace(name, '').strip()
            desc = re.sub(r'\[edit.*?\]', '', desc)
            desc = re.sub(r'\[[0-9]+\]', '', desc)
            desc = re.sub(r'\s+', ' ', desc).strip()
            if len(desc) > 1200:
                desc = desc[:1200].rsplit('.', 1)[0] + '.'
            if len(desc) < 15:
                continue

            if lat is None or lon is None:
                for hname, hlat, hlon in HUB_CENTERS:
                    if hname.lower() == dest_label.lower():
                        lat, lon = hlat, hlon
                        break

            if any(p['name'].lower() == name.lower() and p['destination'] == dest_label for p in all_pois):
                continue

            hours_el = elem.find('span', class_='listing-hours')
            price_el = elem.find('span', class_='listing-price')
            all_pois.append({
                'source': 'Wikivoyage',
                'name': name,
                'name_am': '',
                'destination': dest_label,
                'raw_section': current_section,
                'latitude': round(float(lat), 6) if lat is not None else None,
                'longitude': round(float(lon), 6) if lon is not None else None,
                'hours': hours_el.get_text(strip=True) if hours_el else '',
                'price': price_el.get_text(strip=True) if price_el else '',
                'description': desc
            })
            page_count += 1

        print(f"  {dest_label}: {page_count} clean listings")
        time.sleep(0.1)

    print(f"Total Wikivoyage POIs: {len(all_pois)}")
    return all_pois


def scrape_atlas_obscura() -> list[dict]:
    print("\n=== 2. Scraping Atlas Obscura Ethiopia Attractions ===")
    place_urls = []
    for pg in range(1, 5):
        url = f"https://www.atlasobscura.com/things-to-do/ethiopia/places?page={pg}"
        r = requests.get(url, headers=HEADERS_WEB, timeout=15)
        if r.status_code != 200:
            break
        s = BeautifulSoup(r.text, 'html.parser')
        links = [a['href'] for a in s.find_all('a', href=True) if a['href'].startswith('/places/')]
        new_count = 0
        for href in links:
            full = "https://www.atlasobscura.com" + href.split('?')[0]
            if full not in place_urls:
                place_urls.append(full)
                new_count += 1
        if new_count == 0:
            break
        time.sleep(0.2)

    print(f"  Discovered {len(place_urls)} unique Atlas Obscura place URLs")
    ao_pois = []
    for u in place_urls:
        try:
            r = requests.get(u, headers=HEADERS_WEB, timeout=12)
            if r.status_code != 200:
                continue
            s = BeautifulSoup(r.text, 'html.parser')
            title_meta = s.find('meta', property='og:title')
            desc_meta = s.find('meta', property='og:description')
            lat_meta = s.find('meta', property='og:latitude')
            lon_meta = s.find('meta', property='og:longitude')

            name = title_meta['content'].strip() if title_meta and title_meta.get('content') else ''
            desc = desc_meta['content'].strip() if desc_meta and desc_meta.get('content') else ''
            lat = float(lat_meta['content']) if lat_meta and lat_meta.get('content') else None
            lon = float(lon_meta['content']) if lon_meta and lon_meta.get('content') else None

            body_ps = s.select('.place-body p, .DDP__body-copy p')
            if body_ps:
                full_p = ' '.join(p.get_text(' ', strip=True) for p in body_ps[:2])
                if len(full_p) > len(desc):
                    desc = f"{desc} {full_p}".strip()
            if len(desc) > 1000:
                desc = desc[:1000].rsplit('.', 1)[0] + '.'

            if name and lat and lon and (3.0 <= lat <= 15.5 and 32.5 <= lon <= 48.5):
                clean_name = re.sub(r'\s+-\s+Atlas Obscura$', '', name).strip()
                dest = nearest_destination_hub(lat, lon)
                ao_pois.append({
                    'source': 'AtlasObscura',
                    'name': clean_name,
                    'name_am': '',
                    'destination': dest,
                    'raw_section': 'See',
                    'latitude': round(lat, 6),
                    'longitude': round(lon, 6),
                    'hours': '',
                    'price': '',
                    'description': desc
                })
        except Exception as e:
            print(f"  AO error on {u}: {e}", file=sys.stderr)
        time.sleep(0.15)

    print(f"Total Atlas Obscura POIs: {len(ao_pois)}")
    return ao_pois


def scrape_wikidata() -> list[dict]:
    print("\n=== 3. Extracting Verified Ethiopian Landmarks from Wikidata SPARQL ===")
    query = '''
SELECT DISTINCT ?item ?itemLabel ?amLabel ?itemDescription ?coord ?typeLabel WHERE {
  ?item wdt:P17 wd:Q115 ; wdt:P625 ?coord ; wdt:P31 ?type .
  VALUES ?type {
    wd:Q46169 wd:Q33506 wd:Q16970 wd:Q32815 wd:Q44613 wd:Q839954 wd:Q23413
    wd:Q16560 wd:Q34038 wd:Q23397 wd:Q8502 wd:Q8072 wd:Q570116 wd:Q4989906
    wd:Q9259 wd:Q12323 wd:Q13226383 wd:Q27686 wd:Q2065736 wd:Q177380
  }
  OPTIONAL { ?item rdfs:label ?amLabel FILTER(LANG(?amLabel) = "am") }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}
'''
    try:
        r = requests.get(
            'https://query.wikidata.org/sparql',
            params={'query': query, 'format': 'json'},
            headers=HEADERS_API,
            timeout=35
        )
        r.raise_for_status()
        bindings = r.json().get('results', {}).get('bindings', [])
    except Exception as e:
        print(f"  Wikidata error: {e}", file=sys.stderr)
        return []

    seen = {}
    for b in bindings:
        qid = b['item']['value'].rsplit('/', 1)[-1]
        lbl = b['itemLabel']['value'].strip()
        if not lbl or re.match(r'^Q\d+$', lbl):
            continue
        if any(bad in lbl.lower() for bad in ['woreda', 'kebele', 'zone', 'region', 'district']):
            continue
        m = re.match(r'Point\(([-\d.]+)\s+([-\d.]+)\)', b['coord']['value'])
        if not m:
            continue
        lon, lat = float(m.group(1)), float(m.group(2))
        if not (3.0 <= lat <= 15.5 and 32.5 <= lon <= 48.5):
            continue

        wd_type = b.get('typeLabel', {}).get('value', 'landmark').strip()
        am_lbl = b.get('amLabel', {}).get('value', '').strip()
        wd_desc = b.get('itemDescription', {}).get('value', '').strip()

        if qid not in seen:
            dest = nearest_destination_hub(lat, lon)
            full_desc = f"{lbl} is a {wd_type} in Ethiopia ({dest} region)."
            if wd_desc and wd_desc.lower() not in full_desc.lower():
                full_desc = f"{full_desc} {wd_desc}."
            seen[qid] = {
                'source': 'Wikidata',
                'name': lbl,
                'name_am': am_lbl,
                'destination': dest,
                'raw_section': wd_type,
                'latitude': round(lat, 6),
                'longitude': round(lon, 6),
                'hours': '',
                'price': '',
                'description': full_desc.strip()
            }

    wd_pois = list(seen.values())
    print(f"Total clean Wikidata POIs: {len(wd_pois)}")
    return wd_pois


def extract_hdx_osm() -> list[dict]:
    print("\n=== 4. Extracting Clean-Filtered HDX OpenStreetMap Ethiopia POIs ===")
    gpkg_path = "/tmp/points_of_interest.gpkg"
    if not os.path.exists(gpkg_path):
        url_hdx = "https://production-raw-data-api.s3.amazonaws.com/ISO3/ETH/points_of_interest/hotosm_eth_points_of_interest_osm_gpkg.zip"
        r = requests.get(url_hdx, timeout=30)
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            gpkg_name = [n for n in zf.namelist() if n.endswith('.gpkg')][0]
            zf.extract(gpkg_name, '/tmp')

    conn = sqlite3.connect(gpkg_path)
    df = pd.read_sql('''
        SELECT p.fid,
               COALESCE(NULLIF(trim(p.name_en), ''), trim(p.name)) as name,
               COALESCE(NULLIF(trim(p.name_am), ''), '') as name_am,
               p.tourism, p.adm1_name, p.adm2_name, p.addr_city, p.opening_hours,
               r.minx as lon, r.miny as lat
        FROM points_of_interest p
        JOIN rtree_points_of_interest_geom r ON p.fid = r.id
        WHERE p.tourism IN ('attraction', 'museum', 'viewpoint', 'camp_site', 'alpine_hut', 'gallery', 'zoo', 'wilderness_hut', 'picnic_site')
          AND COALESCE(NULLIF(trim(p.name_en), ''), trim(p.name)) IS NOT NULL
    ''', conn)
    conn.close()

    # Filter humanitarian warehouses, refugee sites, and non-tourism pins
    df = df[df['name'].str.contains(r'[A-Za-z\u1200-\u137F]{3,}', regex=True)].copy()
    junk_re = (
        r'closed|unofficial|^camp$|^viewpoint$|^hot spring$|^hotel$|^parking$|^toilet|'
        r'\bwfp\b|warehouse|unhcr|\bidp\b|refugee|\bfdp\b|affected|flood|damage|'
        r'construction|project\b|\broad\s|\broad$|\bstreet\b|clinic|hospital|health\s*center|'
        r'\bschool\b|college|university|\bbank\b|\batm\b|pharmacy|garage|fuel\b|police|'
        r'\boffice\b|bureau|ministry|factory|mill\b|store\b|\bshop\b|supermarket|telecom|'
        r'substation|windmill|pump\b|borehole|latrine|water point|distribution|shelter|'
        r'checkpoint|military|kebele|woreda|resident|prison|\bmsu\b|internet cafe|mam\'s home|\bfarm\b|junction'
    )
    df = df[~df['name'].str.contains(junk_re, case=False, na=False, regex=True)].copy()

    unambiguous_tags = {'museum', 'gallery', 'zoo', 'alpine_hut', 'wilderness_hut', 'picnic_site'}
    tourism_signal_re = (
        r'park|palace|church|monastery|mosque|cathedral|museum|gallery|waterfall|falls|'
        r'lake|river|spring|mountain|peak|crater|volcano|canyon|gorge|valley|cave|forest|'
        r'stela|stele|obelisk|monument|castle|ruin|temple|shrine|memorial|square|market|'
        r'mercato|lodge|resort|camp|lookout|view|pass|bridge|gate|tower|statue|heritage|'
        r'cultural|historic|rock|tomb|island|crocodile|hippo|wildlife|sanctuary|reserve|'
        r'botanic|zoo|garden|village|geyser|hill|cliff|geysers|monolith|entoto|Simien|Bale|'
        r'Abay|Tana|Awash|Lalibela|Fasil|Tiya|Axum|Aksum|Harar|Jugol|Danakil|Erta|Dallol'
    )
    is_valid_tourism = df['tourism'].isin(unambiguous_tags) | df['name'].str.contains(tourism_signal_re, case=False, na=False, regex=True)
    df = df[is_valid_tourism].copy()

    df['dedup_key'] = df['name'].str.lower().str.strip() + '_' + df['lat'].round(1).astype(str) + '_' + df['lon'].round(1).astype(str)
    df = df.drop_duplicates('dedup_key').reset_index(drop=True)

    osm_pois = []
    for _, row in df.iterrows():
        lat, lon = float(row['lat']), float(row['lon'])
        if not (3.0 <= lat <= 15.5 and 32.5 <= lon <= 48.5):
            continue
        dest = nearest_destination_hub(lat, lon, fallback=str(row['adm1_name'] or 'Regional Ethiopia'))
        ttype = str(row['tourism']).replace('_', ' ')
        region_str = str(row['adm1_name'] or dest)
        am_part = f" (Amharic: {row['name_am']})" if row['name_am'] else ""
        desc = f"{row['name']}{am_part} is an Ethiopian {ttype} located in the {region_str} region ({dest} tourism zone)."
        osm_pois.append({
            'source': 'OpenStreetMap_HDX',
            'name': str(row['name']).strip(),
            'name_am': str(row['name_am']).strip(),
            'destination': dest,
            'raw_section': str(row['tourism']),
            'latitude': round(lat, 6),
            'longitude': round(lon, 6),
            'hours': str(row['opening_hours'] or ''),
            'price': '',
            'description': desc
        })

    print(f"Total clean strictly filtered OSM Tourism POIs: {len(osm_pois)}")
    return osm_pois


def main():
    wv = scrape_wikivoyage()
    ao = scrape_atlas_obscura()
    wd = scrape_wikidata()
    osm = extract_hdx_osm()

    combined = wv + ao + wd + osm
    df = pd.DataFrame(combined)

    prio = {'AtlasObscura': 1, 'Wikivoyage': 2, 'Wikidata': 3, 'OpenStreetMap_HDX': 4}
    df['prio'] = df['source'].map(prio)
    df['norm_name'] = df['name'].str.lower().str.replace(r'[^a-z0-9\u1200-\u137f]+', '', regex=True)
    df = df.sort_values(['prio', 'description'], ascending=[True, False])
    am_lookup = df[df['name_am'] != ''].set_index('norm_name')['name_am'].to_dict()
    df = df.drop_duplicates(subset=['norm_name', 'destination'], keep='first').copy()
    df['name_am'] = df.apply(lambda r: r['name_am'] if r['name_am'] else am_lookup.get(r['norm_name'], ''), axis=1)
    df = df.drop(columns=['prio', 'norm_name']).reset_index(drop=True)

    csv_path = os.path.join(RAW_DIR, "ethiopia_pois_multisource.csv")
    json_path = os.path.join(RAW_DIR, "ethiopia_pois_multisource.json")
    df.to_csv(csv_path, index=False)
    df.to_json(json_path, orient='records', indent=2, force_ascii=False)

    print(f"\n=== Multi-Source Ethiopian POI Harvest Complete ===")
    print(f"Total Unique Clean POIs: {len(df)}")
    print(f"With GPS coordinates: {df['latitude'].notna().sum()} / {len(df)}")
    print(f"With Amharic Ge'ez labels: {(df['name_am'].astype(str).str.len() > 0).sum()}")
    print("Source breakdown:", df['source'].value_counts().to_dict())
    print("Top regions:", df['destination'].value_counts().head(12).to_dict())


if __name__ == '__main__':
    main()
