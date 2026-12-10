#!/usr/bin/env python3
"""Scrape verified Ethiopian traveler reviews, star ratings, and seasonal metadata from SafariBookings."""

import os
import re
import sys
import time
import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
os.makedirs(RAW_DIR, exist_ok=True)

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36'
}

DEST_PATTERNS = {
    'Lalibela': r'\blalibela\b',
    'Simien Mountains': r'\bsimien\b',
    'Gondar': r'\bgondar\b',
    'Axum': r'\baxum\b|\baksum\b',
    'Danakil Depression': r'\bdanakil\b|\berta ale\b|\bdallol\b|\bafar\b',
    'Bale Mountains': r'\bbale\b|\bsanetti\b',
    'Omo Valley': r'\bomo\b|\bmursi\b|\bhamer\b|\bjinka\b',
    'Harar': r'\bharar\b|\bjugol\b',
    'Bahir Dar': r'\bbahir dar\b|\blake tana\b|\bblue nile falls\b',
    'Awash National Park': r'\bawash\b',
    'Arba Minch': r'\barba minch\b|\bnechisar\b|\bchamo\b',
    'Hawassa': r'\bhawassa\b|\bawassa\b',
    'Addis Ababa': r'\baddis\b|\baddis ababa\b|\bentoto\b',
    'Tiya': r'\btiya\b',
}


def extract_visit_season(visited_str: str) -> tuple[str, str]:
    months = ['January', 'February', 'March', 'April', 'May', 'June',
              'July', 'August', 'September', 'October', 'November', 'December']
    m_found = 'Unknown'
    for m in months:
        if m.lower() in visited_str.lower():
            m_found = m
            break
    if m_found in ['June', 'July', 'August', 'September']:
        return m_found, 'Rainy (Kiremt)'
    elif m_found in ['October', 'November', 'December', 'January', 'February']:
        return m_found, 'Dry Peak (Bega)'
    elif m_found in ['March', 'April', 'May']:
        return m_found, 'Small Rains (Belg)'
    return m_found, 'Unknown'


def extract_mentioned_destinations(text: str) -> list[str]:
    low = text.lower()
    return [dest for dest, pat in DEST_PATTERNS.items() if re.search(pat, low)]


def parse_review_cards(html: str, source_tag: str) -> list[dict]:
    soup = BeautifulSoup(html, 'html.parser')
    cards = [c for c in soup.select('div.review[id]') if not c.find_parent(class_='review')]
    parsed = []

    for card in cards:
        rev_id = str(card.get('id', '')).strip()
        person = card.select_one('.review__person')
        body = card.select_one('.review__body')
        if not body:
            continue

        author_el = person.select_one('.review__person__name') if person else None
        author = author_el.get_text(strip=True) if author_el else 'Anonymous Traveler'

        country = 'Unknown'
        if person:
            flag_div = person.select_one('.country-with-flag[title]')
            flag_img = person.select_one('img[alt*="flag" i], img[title]')
            c_span = person.select_one('.review__person__country')
            if flag_div and flag_div.get('title'):
                country = flag_div['title'].strip()
            elif flag_img and flag_img.get('alt'):
                country = flag_img['alt'].replace('flag', '').strip()
            elif c_span:
                country = re.sub(r'[–\-|]+', '', c_span.get_text(' ', strip=True)).strip()

        when_el = person.select_one('.review__person__when') if person else None
        visited_raw = re.sub(r'^Visited:\s*', '', when_el.get_text(' ', strip=True), flags=re.I).strip() if when_el else ''
        rev_el = person.select_one('.review__person__reviewed') if person else None
        reviewed_raw = re.sub(r'^Reviewed:\s*', '', rev_el.get_text(' ', strip=True), flags=re.I).strip() if rev_el else ''

        visit_month, season = extract_visit_season(visited_raw)

        age_bracket = 'Unspecified'
        exp_level = 'Unspecified'
        if person:
            for sp in person.select('p span'):
                txt = sp.get_text(' ', strip=True)
                if 'years' in txt.lower():
                    age_bracket = txt
                elif 'experience level' in txt.lower():
                    exp_level = re.sub(r'^Experience level:\s*', '', txt, flags=re.I).strip()

        rating = None
        score_el = body.select_one('.review-score em, .reviewsummary__score')
        meter_el = body.select_one('meter.rating[value]')
        if score_el:
            try:
                rating = float(score_el.get_text(strip=True))
            except ValueError:
                rating = None
        if rating is None and meter_el and meter_el.get('value'):
            try:
                rating = float(meter_el['value'])
            except ValueError:
                rating = None
        if rating is None or not (1.0 <= rating <= 5.0):
            continue

        title_el = body.select_one('h5, h2.review__heading')
        rev_title = title_el.get_text(' ', strip=True) if title_el else ''

        para_texts = []
        for p in body.find_all('p', recursive=False):
            p_txt = p.get_text(' ', strip=True)
            if p_txt and 'Was this review helpful' not in p_txt:
                para_texts.append(p_txt)
        if not para_texts:
            for p in body.select('p'):
                if p.find_parent(class_='review__body__footer'):
                    continue
                t = p.get_text(' ', strip=True)
                if t and 'Was this review helpful' not in t and 'found this review helpful' not in t:
                    para_texts.append(t)

        review_text = re.sub(r'\s+', ' ', ' '.join(para_texts)).strip()
        if len(review_text) < 25:
            continue

        full_for_dest = f"{rev_title} {review_text}"
        dests = extract_mentioned_destinations(full_for_dest)
        primary_dest = dests[0] if dests else ('Simien Mountains' if 'simien' in source_tag.lower() else 'General Ethiopia')

        parsed.append({
            'review_id': rev_id,
            'source': f"SafariBookings ({source_tag})",
            'author': author,
            'country': country,
            'visited_date': visited_raw,
            'visit_month': visit_month,
            'visit_season': season,
            'reviewed_date': reviewed_raw,
            'demographic': age_bracket,
            'experience_level': exp_level,
            'rating': rating,
            'review_title': rev_title,
            'review_text': review_text,
            'primary_destination': primary_dest,
            'mentioned_destinations': '; '.join(dests) if dests else 'General Ethiopia'
        })

    return parsed


def discover_ethiopia_operators(max_pages: int = 8) -> list[str]:
    ops = []
    for pg in range(1, max_pages + 1):
        u = 'https://www.safaribookings.com/operators/ethiopia' if pg == 1 else f'https://www.safaribookings.com/operators/ethiopia/page/{pg}'
        try:
            r = requests.get(u, headers=HEADERS, timeout=12)
            if r.status_code != 200:
                break
            s = BeautifulSoup(r.text, 'html.parser')
            found_new = False
            for a in s.find_all('a', href=True):
                m = re.search(r'/(p\d+)$', a['href'])
                if m and m.group(1) not in ops:
                    ops.append(m.group(1))
                    found_new = True
            if not found_new:
                break
            time.sleep(0.15)
        except Exception:
            break
    return ops


def main():
    print("=== Step 02: Clean Scraping of SafariBookings Ethiopian Tourism Reviews ===")
    all_reviews = []
    seen_ids = set()

    def add_unique(revs):
        added = 0
        for r in revs:
            key = (r['review_id'], r['author'], r['review_text'][:50])
            if key not in seen_ids:
                seen_ids.add(key)
                all_reviews.append(r)
                added += 1
        return added

    static_feeds = [
        ('Ethiopia Country Reviews p1', 'https://www.safaribookings.com/ethiopia/user-reviews'),
        ('Ethiopia Country Reviews p2', 'https://www.safaribookings.com/ethiopia/user-reviews/page/2'),
        ('Ethiopia Expert Reviews', 'https://www.safaribookings.com/ethiopia/expert-reviews'),
        ('Simien Mountains Reviews', 'https://www.safaribookings.com/simien-mountains/user-reviews'),
    ]
    for tag, url in static_feeds:
        try:
            r = requests.get(url, headers=HEADERS, timeout=15)
            if r.status_code == 200:
                n = add_unique(parse_review_cards(r.text, tag))
                print(f"  {tag}: +{n} clean reviews")
        except Exception as e:
            print(f"  Error {url}: {e}", file=sys.stderr)
        time.sleep(0.15)

    ops = discover_ethiopia_operators(max_pages=8)
    print(f"\nDiscovered {len(ops)} Ethiopian tour operators; crawling review pages...")
    for idx, op_id in enumerate(ops, 1):
        for pg in range(1, 4):
            u = f"https://www.safaribookings.com/reviews/{op_id}" if pg == 1 else f"https://www.safaribookings.com/reviews/{op_id}/page/{pg}"
            try:
                r = requests.get(u, headers=HEADERS, timeout=12)
                if r.status_code != 200:
                    break
                parsed = parse_review_cards(r.text, f"Operator {op_id}")
                if not parsed:
                    break
                added = add_unique(parsed)
                if len(parsed) < 10:
                    break
                time.sleep(0.1)
            except Exception:
                break
        if idx % 15 == 0:
            print(f"  Processed {idx}/{len(ops)} operators -> total clean reviews: {len(all_reviews)}")
        time.sleep(0.08)

    df = pd.DataFrame(all_reviews)
    if not df.empty:
        df = df.drop_duplicates(subset=['author', 'review_text']).reset_index(drop=True)

    csv_path = os.path.join(RAW_DIR, "ethiopia_safaribookings_reviews.csv")
    json_path = os.path.join(RAW_DIR, "ethiopia_safaribookings_reviews.json")
    df.to_csv(csv_path, index=False)
    df.to_json(json_path, orient='records', indent=2, force_ascii=False)

    print(f"\n=== SafariBookings Harvest Complete ===")
    print(f"Total Verified Clean Reviews: {len(df)}")
    if not df.empty:
        print(f"Mean Rating: {df['rating'].mean():.2f} / 5.0 | Rating range: {df['rating'].min()} - {df['rating'].max()}")
        print("Top Destinations Mentioned:")
        print(df['primary_destination'].value_counts().head(10).to_dict())
        print("Seasonal Visit Breakdown:")
        print(df['visit_season'].value_counts().to_dict())


if __name__ == '__main__':
    main()
