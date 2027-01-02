"""
places.py — Google Places API integration (stops) + Unsplash (destination photos).

Places API (New) is used for specific named stops (hotels, restaurants,
landmarks) where it returns accurate, place-specific photos.

Unsplash is used for the destination hero/gallery, because Places API
photos for a bare city/region query are often low-quality or blurry
(user-submitted snapshots), whereas Unsplash returns curated, high-res
travel photography — exactly what a hero banner needs.

Dec 30 2026 fix (Gerry, live: "ама не е hd" on a route's hero photo):
every Unsplash call site below was actually requesting `urls.regular`,
Unsplash's 1080px-wide tier — visibly soft on a full-width hero banner on
a large/retina screen despite the "high-res" intent stated above.
Switched to `urls.full` (Unsplash's ~2048px tier) everywhere a photo URL
is read from a candidate. Not `urls.raw` on purpose — that's the
uncropped original at whatever resolution the photographer uploaded
(sometimes 6000px+), unnecessarily heavy for a web hero image with no
real visual gain over `full`.

Free tier (confirmed on Google's own pricing page, Oct 2026 — the old
$200/month credit this comment used to cite expired Feb 2025 and no
longer applies): Text Search Pro gets 5,000 free calls/month, Text Search
Enterprise only 1,000/month — see _FACT_FIELDS_MASK_SUFFIX_PRO/_ENTERPRISE
below for which call sites use which tier and why. Unsplash: 50 req/hour
on the free Demo tier — plenty for this use case.
"""

import math
import os
import re
import time
import uuid
import requests

import database
from models import UnsplashAttribution
from ai_analyzer import _booking_affiliate_url, _expedia_affiliate_url, _hotel_checkin_checkout, _GYG_PARTNER_ID

PLACES_API_KEY = os.getenv("GOOGLE_PLACES_API_KEY", "")
UNSPLASH_ACCESS_KEY = os.getenv("UNSPLASH_ACCESS_KEY", "")

SEARCH_URL = "https://places.googleapis.com/v1/places:searchText"
UNSPLASH_SEARCH_URL = "https://api.unsplash.com/search/photos"

# Oct 2026 task 8 (revised after Gerry's cost review): the real-Google-facts
# fields that get appended to a call's own base field mask, split into two
# tiers because each one has a DIFFERENT free monthly quota, confirmed on
# Google's own pricing page (developers.google.com/maps/billing-and-pricing/
# pricing) — this was missed in the first pass, which lumped everything
# into one shared suffix and silently moved every video-route stop lookup
# onto the pricier tier:
#   Text Search Pro:        5,000 free calls/month, then $32/1000
#   Text Search Enterprise: 1,000 free calls/month, then $35/1000
#   (Enterprise+Atmosphere: 1,000 free/month, $40/1000 — still never used
#   here; neither suffix below requests editorialSummary)
# primaryTypeDisplayName/addressComponents/formattedAddress are Text Search
# PRO fields (confirmed against Google's Place Data Fields (New) docs,
# Text Search column) — adding them to a call that's already Pro-tier
# (photos/displayName/location/types) costs no SKU upgrade.
# rating/userRatingCount/priceLevel/regularOpeningHours are Text Search
# ENTERPRISE fields — requesting ANY one of them moves the WHOLE call to
# the Enterprise SKU (and its 5x-smaller free quota).
_FACT_FIELDS_MASK_SUFFIX_PRO = (
    ",places.primaryTypeDisplayName,places.addressComponents,places.formattedAddress"
)
# Adds the Enterprise-tier fields on top of the Pro ones above — Build Your
# Own Trip's attraction/hotel search (_ATTRACTION_SEARCH_FIELD_MASK,
# _HOTEL_SEARCH_FIELD_MASK below) already needed priceLevel/rating/
# userRatingCount for budget classification and curation BEFORE task 8
# existed, so those two calls were already on the Enterprise SKU — this
# suffix just keeps that unchanged while adding addressComponents/
# regularOpeningHours/formattedAddress to the same already-Enterprise call
# for free (no further SKU to move up to). Video-route stop lookups
# (_search_places, used by enrich_itinerary_with_photos) must NOT use this
# one — see _FACT_FIELDS_MASK_SUFFIX_PRO above for those.
_FACT_FIELDS_MASK_SUFFIX_ENTERPRISE = (
    _FACT_FIELDS_MASK_SUFFIX_PRO
    + ",places.rating,places.userRatingCount,places.priceLevel,places.regularOpeningHours"
)

# Same persistent Volume main.py's /admin/upload-image writes to (see
# IMAGES_DIR there) — reused here so a Places photo, once downloaded, is
# served by this backend forever instead of re-hitting Google. Computed
# from database.DATA_DIR rather than imported from main.py to avoid a
# circular import (main.py imports from this module).
IMAGES_DIR = database.DATA_DIR / "images"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)
BACKEND_BASE_URL = os.getenv("BACKEND_BASE_URL", "https://getway-production.up.railway.app").rstrip("/")
_PLACE_PHOTO_CONTENT_TYPES = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}


def _record_api_usage(metric: str) -> None:
    """
    Dec 2026 (Gerry's Google-usage dashboard, after the key-leak cleanup
    + her own 30/day Cloud Console cap on GetPhotoMedia) — called right
    before EVERY actual Google Places HTTP request this backend makes,
    at all 4 call sites below (_search_places, _text_search,
    search_hotels_near's own POST, and _cache_photo_to_volume's GET) —
    confirmed earlier this is the complete set; there is no other Google
    call site in this file or anywhere else in the backend. metric is
    "search" for the 3 SearchText sites, "photo" for the one
    GetPhotoMedia site. Counted once per attempt, including retries —
    a retried request that actually reaches Google counts against
    Google's own quota too, so undercounting retries here would make
    this dashboard read falsely safe. Swallows its own errors (a
    counting bug must never block or fail the real Places call it's
    just trying to track) — see database.increment_api_usage.
    """
    try:
        database.increment_api_usage(metric)
    except Exception as e:
        print(f"[Places] _record_api_usage('{metric}') failed (non-fatal, Places call proceeds): {e}")


def _build_photo_media_url(photo_name: str, max_width: int = 1600) -> str:
    return (
        f"https://places.googleapis.com/v1/{photo_name}/media"
        f"?maxWidthPx={max_width}&key={PLACES_API_KEY}&skipHttpRedirect=false"
    )


def _cache_photo_to_volume(media_url: str, _retries: int = 2) -> str:
    """
    Downloads a Google Places photo's actual bytes right now and saves them
    onto our own persistent Volume (see IMAGES_DIR above) — the same one
    /admin/upload-image already writes to — turning Google's ephemeral,
    API-key-bearing media URL into a permanent one this backend serves
    itself.

    Real bug this fixes: _build_photo_url used to hand back that raw
    Google URL directly, and it got stored as-is in the database. Places
    photo `name` tokens are NOT permanent — confirmed live with curl that
    a stop photo fetched months ago now 400s with "The photo resource in
    the request is invalid. Please retrieve it from Places API
    endpoints." Every route already has stops whose photos have quietly
    died this way (frontend's imgFallback correctly swaps in the gradient
    placeholder, which is why this reads as "missing photo" rather than a
    hard error — see POST /admin/backfill-stop-photos in main.py for
    re-fixing those). This stops it from happening to any NEW route.

    Dec 2026 security fix (Gerry — confirmed live, a route's raw Google
    photo URL with the API key visible in it, key ending "...6E2M", was
    loading directly in a visitor's browser): this used to fall back to
    the raw media_url (which has the key baked into its query string) on
    any failure here. That URL then got stored in the database and
    reloaded by EVERY future visitor's browser, hitting Google with our
    key on every single page view, forever — not just once. Now retries
    _retries times (a transient network hiccup is the common case, not a
    real/permanent failure) before giving up, and on a real failure
    returns "" — never the key-bearing URL. The caller
    (_build_photo_url) and every caller above IT already treats "" as
    "no Places photo available" and falls back to Unsplash or an empty
    photo_url, exactly as if Places had never had a photo for this place
    at all — and critically, an empty photo_url is never written into
    stop_cache (see upsert_stop_cache's own guard), so the NEXT
    generation that needs this exact stop tries Google fresh again
    instead of being stuck replaying today's failure forever.
    """
    for attempt in range(_retries):
        is_last_attempt = attempt == _retries - 1
        try:
            _record_api_usage("photo")
            resp = requests.get(media_url, timeout=10)
            if resp.status_code != 200 or not resp.content:
                if not is_last_attempt:
                    time.sleep(0.6)
                    continue
                return ""
            content_type = resp.headers.get("content-type", "").split(";")[0].strip().lower()
            extension = _PLACE_PHOTO_CONTENT_TYPES.get(content_type)
            if not extension:
                return ""
            filename = f"places_{uuid.uuid4().hex}{extension}"
            (IMAGES_DIR / filename).write_bytes(resp.content)
            return f"{BACKEND_BASE_URL}/uploads/{filename}"
        except (requests.RequestException, OSError) as e:
            if not is_last_attempt:
                time.sleep(0.6)
                continue
            print(f"[Places] Photo cache-to-volume failed after {_retries} attempt(s) — NOT falling back to "
                  f"the raw Google URL (that would leak the API key to every future visitor): {e}")
            return ""
    return ""


def _build_photo_url(photo_name: str, max_width: int = 1600) -> str:
    """
    Returns our own permanent /uploads/... URL for this Places photo, or
    "" — NEVER the raw places.googleapis.com media URL (see
    _cache_photo_to_volume's docstring for why that was a live API-key
    leak). "" covers both "there's no photo to fetch" and "Google had one
    but we couldn't download/cache it" — callers already treat either
    case the same way (fall back to Unsplash, or leave photo_url empty).
    """
    if not photo_name:
        return ""
    media_url = _build_photo_media_url(photo_name, max_width)
    return _cache_photo_to_volume(media_url)


def best_photo_name(photos: list[dict]) -> str:
    """
    Picks the best available photo (widest landscape shot, falling back to
    widest overall) from a raw Places `photos` array and returns its
    Places `name` token, or "" if the array is empty — the "which photo"
    decision, split out from photo_url_from_places_photos below so a
    caller can make this decision now, at zero extra Places cost (the
    photos array is already part of a Text Search result we have in
    hand), while DEFERRING the actual download+cache (_build_photo_url —
    the part that spends/risks something) until it's actually needed.

    Dec 2026 (Gerry's Google Places cost report): this is what lets Build
    Your Own Trip's candidate picker show every surviving candidate
    without fetching a real Google photo for each one — see
    trip_builder._place_to_candidate_dict, which stores this token as
    photo_ref and leaves photo_url empty; main.py's build_trip() resolves
    the real photo later, only for whichever candidates the traveler
    actually picks.
    """
    if not photos:
        return ""
    landscape = [p for p in photos if p.get("widthPx", 0) > p.get("heightPx", 0)]
    best = max(landscape or photos, key=lambda p: p.get("widthPx", 0))
    return best.get("name", "")


def photo_url_from_places_photos(photos: list[dict], max_width: int = 800) -> str:
    """
    Picks the best available photo (widest landscape shot, falling back to
    widest overall) from a raw Places `photos` array and returns its URL,
    or "" if the array is empty. Shared by trip_builder.py's hotel result
    conversion (candidate conversion defers this — see best_photo_name
    above) — both need this exact same "pick one good photo, then
    resolve it" logic.
    """
    name = best_photo_name(photos)
    return _build_photo_url(name, max_width) if name else ""


def _search_places(query: str, max_results: int = 1, _retries: int = 2) -> list[dict]:
    """
    Runs a Places Text Search and returns the raw places list (with photos
    field). Retries once on transient failures (timeout, connection error,
    429, 5xx) before giving up — a single retry recovers most of these, and
    the alternative is silently losing that stop's coordinates/photo
    forever, since this same call is what populates Stop.lat/lng at
    generation time. Does NOT retry genuine "not found" cases (a 200
    response with an empty/non-matching result) — retrying an unresolvable
    generic name just wastes calls.
    """
    if not PLACES_API_KEY:
        return []
    for attempt in range(_retries):
        is_last_attempt = attempt == _retries - 1
        try:
            _record_api_usage("search")
            resp = requests.post(
                SEARCH_URL,
                json={"textQuery": query, "maxResultCount": max_results},
                headers={
                    "Content-Type": "application/json",
                    "X-Goog-Api-Key": PLACES_API_KEY,
                    # Oct 2026 task 8, revised after Gerry's cost review:
                    # expanded from photos/displayName/location only, so a
                    # confirmed VIDEO-ROUTE stop also carries real Google
                    # facts (type, neighbourhood, address) instead of
                    # nothing — see _FACT_FIELDS_MASK_SUFFIX_PRO above.
                    # Deliberately the PRO-only suffix, not the Enterprise
                    # one: this call already runs on EVERY stop of EVERY
                    # video route, and Enterprise's free quota (1,000/mo)
                    # is 5x smaller than Pro's (5,000/mo) — at current
                    # traffic that would start costing money after ~55 new
                    # routes/month, for rating/priceLevel/opening-hours data
                    # this function doesn't even return yet (deferred to a
                    # later task). Staying on Pro keeps video routes inside
                    # the free quota. No rating/userRatingCount/priceLevel/
                    # regularOpeningHours fields here — see _facts_from_place,
                    # which already defaults them to 0/""/[] when absent.
                    # Task 13 (Nov 2026): is_free is still correctly derived
                    # here despite no priceLevel — _is_free_by_type's free
                    # signal comes from `types` (Basic-tier, already in this
                    # mask below), with the priceLevel half of its check
                    # simply never true (never requested = always absent),
                    # so it costs nothing extra and stays on Pro.
                    # places.types added Nov 2026 (task 14 route-quality
                    # pass): a Basic-tier field (free, no SKU change) —
                    # needed as the fallback source for place_type when
                    # Google's primaryTypeDisplayName comes back empty,
                    # which it does for a large share of real, confidently-
                    # matched places (villages/towns, streets, neighbourhoods,
                    # even some famous landmarks) — see
                    # _TYPE_DISPLAY_FALLBACK/_place_type_fallback below.
                    "X-Goog-FieldMask": "places.photos,places.displayName,places.location,places.types" + _FACT_FIELDS_MASK_SUFFIX_PRO,
                },
                timeout=6,
            )
            if resp.status_code == 200:
                return resp.json().get("places", [])
            if resp.status_code == 429 or resp.status_code >= 500:
                # Transient (rate limit / server-side) — worth a retry.
                if not is_last_attempt:
                    time.sleep(0.6)
                    continue
            print(f"[Places] HTTP {resp.status_code} for '{query}': {resp.text[:300]}")
            return []
        except requests.exceptions.RequestException as e:
            if not is_last_attempt:
                time.sleep(0.6)
                continue
            print(f"[Places] Exception searching '{query}' after {_retries} attempts: {type(e).__name__}: {e}")
            return []
    return []


# Field mask for the BROAD "Build Your Own Trip" candidate search
# (search_attractions_broad, search_activities_by_type) — separate from
# _search_places' minimal mask above (photos/displayName/location only,
# tuned for confirming ONE named place already known to exist). This one
# needs the extra signal fields Build Your Own Trip's budget classification
# and AI curation pass depend on (see trip_builder.py): priceLevel
# (paid-tier classification), rating/userRatingCount (famous-place override
# + curation input), types (free-by-type classification + junk filtering),
# businessStatus (drop permanently/temporarily closed places), id (lets
# trip_builder.dedupe_places identify the SAME real place returned by two
# different searches — e.g. the attraction search and an activity-type
# search both surfacing the same famous landmark — reliably, instead of
# only via a fuzzy displayName match).
# Oct 2026 task 8: + _FACT_FIELDS_MASK_SUFFIX_ENTERPRISE for type/address/
# area/hours (priceLevel/rating/userRatingCount were already being
# requested below, on their own, before task 8 existed — this call was
# already on the Enterprise SKU because of them, so adding
# addressComponents/regularOpeningHours/formattedAddress alongside costs no
# additional SKU tier; see _FACT_FIELDS_MASK_SUFFIX_ENTERPRISE's comment).
_ATTRACTION_SEARCH_FIELD_MASK = (
    "places.id,places.displayName,places.location,places.photos,"
    "places.types,places.businessStatus"
    + _FACT_FIELDS_MASK_SUFFIX_ENTERPRISE
)


def _text_search(query: str, field_mask: str, max_results: int = 20, _retries: int = 2) -> list[dict]:
    """
    Shared Places API (New) Text Search POST + retry/error-handling logic —
    used by search_attractions_broad and search_activities_by_type, which
    are identical except for the query string. NOT used by
    search_hotels_near, which needs an extra locationBias body field.
    """
    if not PLACES_API_KEY:
        return []
    for attempt in range(_retries):
        is_last_attempt = attempt == _retries - 1
        try:
            _record_api_usage("search")
            resp = requests.post(
                SEARCH_URL,
                json={"textQuery": query, "maxResultCount": max_results},
                headers={
                    "Content-Type": "application/json",
                    "X-Goog-Api-Key": PLACES_API_KEY,
                    "X-Goog-FieldMask": field_mask,
                },
                timeout=8,
            )
            if resp.status_code == 200:
                return resp.json().get("places", [])
            if resp.status_code == 429 or resp.status_code >= 500:
                if not is_last_attempt:
                    time.sleep(0.6)
                    continue
            print(f"[Places] Text search HTTP {resp.status_code} for '{query}': {resp.text[:300]}")
            return []
        except requests.exceptions.RequestException as e:
            if not is_last_attempt:
                time.sleep(0.6)
                continue
            print(f"[Places] Text search exception for '{query}' after {_retries} attempts: {type(e).__name__}: {e}")
            return []
    return []


def search_attractions_broad(city: str, max_results: int = 20, _retries: int = 2) -> list[dict]:
    """
    Broad Google Places Text Search for "Build Your Own Trip" candidate
    attractions in `city` (e.g. "top attractions and things to do in
    Lisbon, Portugal"). Returns the raw places list with the expanded
    field mask above — unclassified and uncurated; see trip_builder.py for
    budget classification and the AI curation pass.

    max_results=20 is the Places API (New) Text Search hard cap for a
    single call (no pagination here) — plenty for one destination's
    candidate pool once combined with the AI curation pass.
    """
    query = f"top attractions and things to do in {city}"
    return _text_search(query, _ATTRACTION_SEARCH_FIELD_MASK, max_results, _retries)


# Activity-type slug -> Places Text Search query phrase, for the Build Your
# Own Trip "what kind of activities?" wizard step. Slugs are what the
# frontend/backend pass around; the phrases are only ever used to build a
# search query here.
_ACTIVITY_TYPE_QUERY_TERMS = {
    "nightlife": "nightlife tours, bars and clubs",
    "nature": "guided hiking tours and outdoor excursions",
    "history": "guided historical walking tours",
    "beach": "boat tours, sailing and water sports",
    # Was "food tours, cooking classes and tastings" — confirmed live
    # (2026-12-05, Lisbon test) that phrase only ever surfaces paid food
    # experiences (cooking schools, guided food tours), never an actual
    # restaurant to eat a meal at — exactly Gerry's "restaurants when food
    # is selected" bug report. Restaurants/eateries now lead the query so
    # they dominate the Text Search results; food tours stay in as a
    # secondary mention so that angle isn't lost entirely.
    "food": "best restaurants, local eateries and food tours",
    "art": "art workshops and painting classes",
    "adventure": "adventure tours and adrenaline activities",
    "family": "family-friendly tours and activities",
}


def search_activities_by_type(city: str, activity_type: str, max_results: int = 15, _retries: int = 2) -> list[dict]:
    """
    Text Search for one specific activity-type slug (see
    _ACTIVITY_TYPE_QUERY_TERMS) in `city` — e.g. "nightlife, bars and clubs
    in Lisbon, Portugal". Returns [] for an unrecognized slug (main.py
    already normalizes/drops unknown slugs before calling this — this is
    just a second line of defense) rather than raising. Same field mask
    and retry/error handling as search_attractions_broad; results are
    unclassified/uncurated — main.py merges them with the plain attraction
    search results before budget filtering and AI curation.
    """
    phrase = _ACTIVITY_TYPE_QUERY_TERMS.get(activity_type)
    if not phrase:
        return []
    query = f"{phrase} in {city}"
    return _text_search(query, _ATTRACTION_SEARCH_FIELD_MASK, max_results, _retries)


def search_places_freetext(city: str, query: str, max_results: int = 10, _retries: int = 2) -> list[dict]:
    """
    Free-text Places Text Search for a specific traveler-typed query (e.g.
    "diving") in `city` — Build Your Own Trip's manual search-and-add
    feature, for something the curated attraction/activity-type candidate
    lists didn't surface. Same field mask and retry/error handling as
    search_attractions_broad; results are unclassified/uncurated — main.py
    runs them through the same AI curation pass as everything else (no
    budget filter, though — the traveler explicitly asked for this).
    """
    q = f"{query} in {city}"
    return _text_search(q, _ATTRACTION_SEARCH_FIELD_MASK, max_results, _retries)


# Field mask for the "Build Your Own Trip" hotel search (search_hotels_near)
# — same signal fields as the attraction search above (priceLevel, rating,
# userRatingCount, businessStatus), now via the shared
# _FACT_FIELDS_MASK_SUFFIX_ENTERPRISE (task 8), which also brings
# addressComponents/primaryTypeDisplayName/regularOpeningHours a hotel
# recommendation can use the same as any stop. This call was already
# Enterprise-tier before task 8 (same reasoning as _ATTRACTION_SEARCH_
# FIELD_MASK above), so this adds no new SKU cost.
_HOTEL_SEARCH_FIELD_MASK = (
    "places.displayName,places.location,places.photos,places.businessStatus"
    + _FACT_FIELDS_MASK_SUFFIX_ENTERPRISE
)


def search_hotels_near(lat: float, lng: float, city: str, radius_meters: int = 4000,
                        max_results: int = 20, _retries: int = 2) -> list[dict]:
    """
    Geographically-anchored hotel search: a bare "hotels" Text Search
    biased toward (lat, lng) via Places API (New)'s locationBias, so
    results cluster around wherever the traveler's selected attractions
    actually are — not wherever Google's own city-center bias happens to
    land a plain "hotels in {city}" query. This is what makes the LOCKED
    LOGIC guarantee possible ("cheap" budget never means a worse location):
    trip_builder.pick_hotel() filters/ranks these results, but it can only
    pick from what's actually near the traveler's chosen stops.

    The query used to be f"hotels in {city}" — dropped the destination
    name in favor of a bare "hotels" so a REGIONAL destination (e.g.
    "Tuscany, Italy" for a multi-town trip) can't have its broad-region
    text relevance compete with locationBias instead of reinforcing it.
    Turned out NOT to be the actual fix for the far-hotel bug this was
    investigating (see trip_builder.pick_hotel's _HOTEL_PREFERRED_
    DISTANCE_KM comment for the real root cause and fix) — the raw
    results already included closer options, pick_hotel's ranking just
    wasn't weighing distance. Kept anyway since it's a real, low-risk
    improvement on its own reasoning, just not sufficient by itself.

    locationBias is a soft preference, not a hard filter — Google can still
    return something outside `radius_meters` if nothing better exists.
    Returns the raw places list with the field mask above; unclassified —
    see trip_builder.pick_hotel() for the 4.0+ rating floor and budget fit.
    """
    if not PLACES_API_KEY:
        return []
    query = "hotels"
    body = {
        "textQuery": query,
        "maxResultCount": max_results,
        "locationBias": {
            "circle": {
                "center": {"latitude": lat, "longitude": lng},
                "radius": float(radius_meters),
            }
        },
    }
    for attempt in range(_retries):
        is_last_attempt = attempt == _retries - 1
        try:
            _record_api_usage("search")
            resp = requests.post(
                SEARCH_URL,
                json=body,
                headers={
                    "Content-Type": "application/json",
                    "X-Goog-Api-Key": PLACES_API_KEY,
                    "X-Goog-FieldMask": _HOTEL_SEARCH_FIELD_MASK,
                },
                timeout=8,
            )
            if resp.status_code == 200:
                return resp.json().get("places", [])
            if resp.status_code == 429 or resp.status_code >= 500:
                if not is_last_attempt:
                    time.sleep(0.6)
                    continue
            print(f"[Places] Hotel search HTTP {resp.status_code} for '{city}' near ({lat}, {lng}): {resp.text[:300]}")
            return []
        except requests.exceptions.RequestException as e:
            if not is_last_attempt:
                time.sleep(0.6)
                continue
            print(f"[Places] Hotel search exception for '{city}' after {_retries} attempts: {type(e).__name__}: {e}")
            return []
    return []


def _names_plausibly_match(query_name: str, candidate_name: str, city: str = "") -> bool:
    """
    Loose check that a Places search result is actually the place we asked
    for, not just whatever Google's text search happened to rank first.
    Word-overlap based (not exact match) since displayName often differs
    slightly in wording/punctuation from how the AI wrote the stop name.

    Dec 23 2026 fix (Gerry: two real false positives from the Dec 23
    "uncertain match" flag — "Villa Medici" vs Google's own "Villa
    Medici, Rome", and "Settimo Rooftop Bar" vs Google's own "SETTIMO
    PANORAMIC FLAVOURS OF ROME"): two changes. (1) `city`, when given, is
    stripped from BOTH word sets before comparing, so it can't inflate or
    deflate the ratio just for appearing in one name and not the other —
    optional and defaults to "" (old behavior) since most callers already
    hand this a comma-stripped query_core that never had the city in it
    anyway. (2) A SINGLE sufficiently distinctive shared word (6+
    letters, so unlikely to be a generic filler word) is now enough on
    its own, regardless of the overall ratio — "Settimo" alone matching
    is exactly this case: Google's official listing is a much longer,
    marketing-style name for the same small bar, so requiring a high
    ratio of ALL words to overlap was too strict for a real match that's
    genuinely just a shorter or longer phrasing of the same name. Still
    falls through to the plain ratio check below for two names that only
    share short/generic words — that's still the real "probably a
    different place" signal (see the "Mary" / "Mary Rome Apartment" case
    this whole check exists to catch).
    """
    strip = lambda s: re.sub(r"[^\w\s]", " ", s.lower())
    stopwords = {"the", "a", "an", "of", "at", "in", "and", "cafe", "restaurant"}
    city_words = {w for w in strip(city).split() if len(w) > 2} if city else set()
    q_words = {w for w in strip(query_name).split() if len(w) > 2 and w not in stopwords and w not in city_words}
    c_words = {w for w in strip(candidate_name).split() if len(w) > 2 and w not in stopwords and w not in city_words}
    if not q_words:
        return True
    overlap = q_words & c_words
    if any(len(w) >= 6 for w in overlap):
        return True
    return len(overlap) / len(q_words) >= 0.4


def resolve_destination_place(name: str) -> dict | None:
    """
    v12 "Best this month" fix (Nov 2026): split out of what used to be
    destination_is_real_place's own inline call so the ONE Places lookup
    for a destination can now back TWO independent checks —
    destination_matches_place (unchanged logic, see below) AND
    destination_matches_region (new, see its own docstring) — without
    doubling the Places API call generate_month_calendar makes per
    candidate. Returns the raw place dict (photos/displayName/location/
    types/addressComponents/... per _search_places' field mask) for the
    best match, or None if nothing came back or the lookup itself failed.
    Callers that need both checks should call this ONCE, cache the
    result, and pass it to both — see generate_month_calendar's
    _resolve_place_cached.
    """
    name = (name or "").strip()
    if not name:
        return None
    try:
        results = _search_places(name, max_results=1)
    except Exception as e:
        print(f"[Places] resolve_destination_place('{name}') lookup failed: {type(e).__name__}: {e}")
        return None
    return results[0] if results else None


def search_place_for_admin(name: str, destination: str) -> dict:
    """
    Dec 21 2026 (Gerry) — backs the admin panel's "Add stop" button: an
    admin types a place name, this looks it up via Places (scoped to the
    route's own city — same destination_search_city/resolve_
    destination_place/_pick_closest_match the main generation pipeline
    uses, so a manually-added stop is resolved exactly the same way an
    AI-extracted one would be) and returns enough to build a real Stop
    client-side: the matched place's own display name (which can differ
    from what the admin typed), photo, coordinates, and every task-8 fact
    (place_type/address/area_label/opening hours/rating/price_level/
    is_free/is_likely_paid).

    `destination` is the route's full destination string (e.g. "Rome,
    Italy") — same value every other call site in this file passes
    around; this function derives the city itself, so the admin panel
    doesn't need to duplicate that multi-city/multi-leg parsing logic.

    Returns {"found": False} (never raises) when nothing confidently
    matches, or when PLACES_API_KEY isn't configured — the admin panel
    shows "no match" rather than erroring, and can still add the stop by
    name alone if they choose to (it just won't have a photo/location
    until backfilled later, same as any other unconfirmed stop).
    """
    name = (name or "").strip()
    city = destination_search_city(destination or "")
    if not name or not city or not PLACES_API_KEY:
        return {"found": False}

    dest_place = resolve_destination_place(destination)
    anchor = _location_from_place(dest_place) if dest_place else None

    query = name if city.lower() in name.lower() else f"{name}, {city}"
    candidates, query_core = _search_candidates_for_query(query)
    if not candidates:
        return {"found": False}

    photo_url, location, facts = _resolve_candidates(candidates, query_core, anchor)
    if location is None and not any(facts.values()):
        return {"found": False}

    # Distance sanity, same 30km rule as fresh generation (Dec 21 2026) —
    # an admin adding "Mary Micro Bar" in Rome shouldn't be handed a
    # same-named place in Umbertide either; unlike the generation
    # pipeline there's no retry/on-screen-name here (there's no video to
    # read one from) — just report no confident match.
    if location and anchor and not _stop_location_is_plausible(location, anchor):
        print(f"[Places] admin search '{query}' matched {_haversine_km(anchor, location):.0f}km from {city} — treating as no match")
        return {"found": False}

    best = _pick_closest_match(candidates, query_core, anchor)
    matched_name = (best.get("displayName", {}) or {}).get("text", "").strip() if best else ""
    # Dec 23 2026 (Gerry) — this is an unsupervised auto-pick (the
    # editor's "+ Add stop" quick search types a name and gets ONE result
    # back, no picker) — same risk class as fresh generation, flagged the
    # same way.
    uncertain_match = _is_uncertain_match(best, query_core, city=city)

    return {
        "found": True,
        "name": matched_name or name,
        "photo_url": photo_url,
        "lat": location[0] if location else None,
        "lng": location[1] if location else None,
        "place_type": facts["place_type"],
        "address": facts["address"],
        "area_label": facts["area_label"],
        "opening_hours_weekly": facts["opening_hours_weekly"],
        "rating": facts["rating"],
        "user_rating_count": facts["user_rating_count"],
        "price_level": facts["price_level"],
        "is_free": facts["is_free"],
        "is_likely_paid": facts["is_likely_paid"],
        "uncertain_match": uncertain_match,
        "matched_google_name": matched_name if uncertain_match else "",
    }


def search_place_candidates_for_admin(name: str, destination: str, context_hint: str = "", max_results: int = 3) -> list[dict]:
    """
    Dec 23 2026 (Gerry, AI Check "missing places" Add button) — unlike
    search_place_for_admin above (which auto-picks ONE best match, used
    by the editor's own "+ Add stop" search), this returns up to
    `max_results` full candidates for the admin to pick from themselves.
    Needed specifically for the AI Check's missing-places flow: there the
    search query comes from an independent Haiku re-read of the video
    transcript, not an admin typing an exact known name, so auto-picking
    Google's own #1 result risks adding the wrong business — confirmed
    live: "Mary" auto-added "Mary Rome Apartment" (an unrelated listing)
    instead of the actual bar/bakery the creator visited.

    `name` is the place's own name (e.g. "Mary"). `context_hint` is
    optional extra search context (place-type + neighbourhood, e.g.
    "micro bar bakery Monti") used to sharpen GOOGLE'S OWN search
    ranking/recall — it's folded into the Places query text, but kept
    OUT of the plausibility check (_search_candidates_for_query's
    match_name param pins that to `name` alone), since a real, correctly
    named candidate's own Google listing won't necessarily also say
    "bakery" or "Monti".

    Each returned dict has the same shape as search_place_for_admin's
    single-match return value (minus "found"), all derived from the ONE
    Places Text Search call's own response — picking one of these later
    costs no extra Places call. Ranked by distance to the route's own
    destination anchor (same anchor search_place_for_admin uses), closest
    first. Returns [] when nothing found or PLACES_API_KEY isn't set.
    """
    city = destination_search_city(destination or "")
    name = (name or "").strip()
    context_hint = (context_hint or "").strip()
    if not name or not PLACES_API_KEY:
        return []

    dest_place = resolve_destination_place(destination)
    anchor = _location_from_place(dest_place) if dest_place else None

    search_terms = f"{name} {context_hint}".strip() if context_hint else name
    full_query = search_terms if (city and city.lower() in search_terms.lower()) else (f"{search_terms}, {city}" if city else search_terms)
    candidates, query_core = _search_candidates_for_query(full_query, match_name=name)
    if not candidates:
        return []

    def _dist_km(p):
        loc = _location_from_place(p)
        return _haversine_km(anchor, loc) if (loc and anchor) else None

    ranked = sorted(candidates, key=lambda p: (_dist_km(p) is None, _dist_km(p) or 0))

    results = []
    for p in ranked[:max_results]:
        loc = _location_from_place(p)
        facts = _facts_from_place(p, stop_name=query_core)
        photo_url = ""
        photos = p.get("photos", [])
        if photos:
            photo_candidates = photos[:5]
            landscape = [ph for ph in photo_candidates if ph.get("widthPx", 0) > ph.get("heightPx", 0)]
            best_photo = max(landscape or photo_candidates, key=lambda ph: ph.get("widthPx", 0))
            photo_url = _build_photo_url(best_photo.get("name", ""), 400)
        results.append({
            "name": (p.get("displayName", {}) or {}).get("text", "").strip(),
            "photo_url": photo_url,
            "lat": loc[0] if loc else None,
            "lng": loc[1] if loc else None,
            "place_type": facts["place_type"],
            "address": facts["address"],
            "area_label": facts["area_label"],
            "opening_hours_weekly": facts["opening_hours_weekly"],
            "rating": facts["rating"],
            "user_rating_count": facts["user_rating_count"],
            "price_level": facts["price_level"],
            "is_free": facts["is_free"],
            "is_likely_paid": facts["is_likely_paid"],
        })
    return results


def destination_matches_place(name: str, place: dict | None) -> bool:
    """
    The name-overlap check that used to be destination_is_real_place's
    entire body (see that function below) — now takes an already-resolved
    `place` (from resolve_destination_place) instead of doing its own
    Places lookup, so a caller that also needs destination_matches_region
    for the same destination doesn't pay for two network calls.
    """
    if not place:
        return False
    display_name = (place.get("displayName") or {}).get("text", "").strip()
    if not display_name:
        return False
    return _names_plausibly_match(name, display_name)


def destination_is_real_place(name: str) -> bool:
    """
    v11 "Best this month" fix (Nov 2026): the AI month-calendar generator
    (ai_analyzer.generate_month_calendar) used to occasionally put an
    EVENT's own name in the destination field itself — e.g. "Thanksgiving,
    USA nationwide", "Dragon Boat Festival (China, East Asia)" — instead
    of a real, bookable place. Harmless-looking JSON, but broken on the
    homepage card (its photo lookup has nothing real to search for) and a
    factual-accuracy problem in its own right, found during the v10
    audit. Confirms `name` resolves to an actual Google Places result
    whose own name plausibly overlaps what was asked for — the same
    "is this really the place I asked for" check the stop-resolution
    pipeline already uses (_names_plausibly_match above). Cheap (1
    result, minimal field mask, via _search_places) and good enough: a
    genuine place reliably resolves to itself, while an event name either
    returns nothing from Places or returns something whose own name
    shares no real overlap with it.

    v12 (Nov 2026): now a thin wrapper around resolve_destination_place +
    destination_matches_place (split out so generate_month_calendar can
    share one Places lookup with the new destination_matches_region check
    below) — kept as its own function since nothing about calling this
    one function for "is this real" changed for any existing caller.
    """
    return destination_matches_place(name, resolve_destination_place(name))


# v12 code-level fix (Nov 2026) — found only by Gerry's manual read-through
# of a full v11 generation: a Europe-located, globally-famous event
# (Wimbledon/London, Edinburgh Festival Fringe, Notting Hill Carnival/
# London, Oktoberfest/Munich) got past every other v11 check — event_id/
# month/location were all genuinely valid per _VERIFIED_EVENTS, and the
# destination resolved fine in destination_is_real_place (London, Edinburgh
# and Munich are all real, independently-bookable places) — because
# nothing in the pipeline ever checked that the destination's own country
# actually falls inside the CONTINENT ai_analyzer.generate_month_calendar
# was generating for at the time (region is set per region-loop iteration,
# never derived from the destination itself — see that function's
# docstring). Per-region prompting alone doesn't reliably stop the model
# reaching for a universally well-known destination/event even when it's
# outside the region it was actually asked to populate.
#
# Deliberately conservative — see destination_matches_region's docstring
# for why an unrecognized or genuinely transcontinental country is let
# through rather than rejected: this is one more net for the specific
# region-bucket bug above, not a second "is this real" check, and the
# other v11 checks already carry the main real-vs-fake burden.
_COUNTRY_CODE_TO_REGION: dict[str, str] = {
    # Europe
    "GB": "Europe", "IE": "Europe", "FR": "Europe", "DE": "Europe", "ES": "Europe",
    "PT": "Europe", "IT": "Europe", "NL": "Europe", "BE": "Europe", "CH": "Europe",
    "AT": "Europe", "GR": "Europe", "PL": "Europe", "CZ": "Europe", "SK": "Europe",
    "HU": "Europe", "RO": "Europe", "BG": "Europe", "HR": "Europe", "SI": "Europe",
    "RS": "Europe", "DK": "Europe", "SE": "Europe", "NO": "Europe", "FI": "Europe",
    "IS": "Europe", "EE": "Europe", "LV": "Europe", "LT": "Europe", "UA": "Europe",
    "MT": "Europe", "CY": "Europe", "LU": "Europe", "MC": "Europe", "AD": "Europe",
    "SM": "Europe", "VA": "Europe", "LI": "Europe", "AL": "Europe", "MK": "Europe",
    "ME": "Europe", "BA": "Europe", "MD": "Europe",
    # Asia
    "JP": "Asia", "CN": "Asia", "KR": "Asia", "TH": "Asia", "VN": "Asia",
    "IN": "Asia", "ID": "Asia", "MY": "Asia", "SG": "Asia", "PH": "Asia",
    "KH": "Asia", "LA": "Asia", "MM": "Asia", "NP": "Asia", "BT": "Asia",
    "LK": "Asia", "BD": "Asia", "PK": "Asia", "MN": "Asia", "TW": "Asia",
    "HK": "Asia", "MO": "Asia", "IR": "Asia", "UZ": "Asia", "KZ": "Asia",
    "KG": "Asia", "TJ": "Asia", "TM": "Asia", "AE": "Asia", "SA": "Asia",
    "QA": "Asia", "IL": "Asia", "JO": "Asia", "MV": "Asia",
    # Africa
    "ZA": "Africa", "EG": "Africa", "MA": "Africa", "KE": "Africa", "TZ": "Africa",
    "RW": "Africa", "UG": "Africa", "ET": "Africa", "GH": "Africa", "NG": "Africa",
    "BJ": "Africa", "BW": "Africa", "NA": "Africa", "ZW": "Africa", "ZM": "Africa",
    "MG": "Africa", "TN": "Africa", "SN": "Africa", "CI": "Africa", "MU": "Africa",
    "SC": "Africa",
    # North America (incl. Central America/Caribbean, by common
    # travel-industry convention — matches how this app's own REGIONS
    # filter groups them, see index.html's REGIONS array)
    "US": "North America", "CA": "North America", "MX": "North America",
    "CR": "North America", "PA": "North America", "GT": "North America",
    "BZ": "North America", "HN": "North America", "NI": "North America",
    "SV": "North America", "CU": "North America", "JM": "North America",
    "DO": "North America", "BS": "North America", "BB": "North America",
    "TT": "North America", "PR": "North America", "AG": "North America",
    "GD": "North America", "LC": "North America", "VC": "North America",
    "KN": "North America", "DM": "North America",
    # South America
    "BR": "South America", "AR": "South America", "CL": "South America",
    "PE": "South America", "CO": "South America", "BO": "South America",
    "EC": "South America", "VE": "South America", "UY": "South America",
    "PY": "South America", "GY": "South America", "SR": "South America",
    # Oceania
    "AU": "Oceania", "NZ": "Oceania", "FJ": "Oceania", "PG": "Oceania",
    "VU": "Oceania", "WS": "Oceania", "TO": "Oceania", "FM": "Oceania",
    "PW": "Oceania", "KI": "Oceania", "SB": "Oceania", "NC": "Oceania",
    "PF": "Oceania", "GU": "Oceania",
}

# Countries genuinely split across two continents by common geographic
# convention (Europe/Asia), where picking a side would be arbitrary —
# never rejected on a region mismatch regardless of which region asked.
_AMBIGUOUS_TRANSCONTINENTAL = {"RU", "TR", "GE", "AZ", "AM"}

# The 6 region names this app's region filter actually uses (see
# index.html's REGIONS array / ai_analyzer._REGION_ORDER) — anything else
# passed as expected_region is treated as "can't check this", not a
# mismatch.
_KNOWN_REGIONS = {"Europe", "Asia", "Africa", "North America", "South America", "Oceania"}


def destination_matches_region(place: dict | None, expected_region: str) -> bool:
    """
    Returns False ONLY on a confirmed country/region mismatch (e.g. a
    London result when expected_region is "North America") — True for a
    genuine match, a missing/unresolved place, an unrecognized country
    code, or a transcontinental country in _AMBIGUOUS_TRANSCONTINENTAL.
    See the comment above _COUNTRY_CODE_TO_REGION for why this stays
    conservative rather than trying to be a second "is this real" check.

    Takes an already-resolved `place` dict (from resolve_destination_place)
    — no network call here, so it's free to call alongside
    destination_matches_place for the same cached lookup.
    """
    if not place or expected_region not in _KNOWN_REGIONS:
        return True
    country_code = ""
    for comp in place.get("addressComponents") or []:
        if "country" in (comp.get("types") or []):
            country_code = (comp.get("shortText") or "").strip().upper()
            break
    if not country_code or country_code in _AMBIGUOUS_TRANSCONTINENTAL:
        return True
    actual_region = _COUNTRY_CODE_TO_REGION.get(country_code)
    if not actual_region:
        return True
    return actual_region == expected_region


def resolve_destination_country(destination: str) -> dict:
    """
    Task 13 (Nov 2026, visa-by-country): resolves an itinerary's free-text
    `destination` (e.g. "Vienna, Austria", "Bari", "Cairo & Luxor") to its
    real country via the SAME Places lookup already used for v11's region
    validation (resolve_destination_place + the addressComponents country
    component — see destination_matches_region above).

    Returns {"name": "", "code": ""} when Places has no confident match or
    the match has no country component — the frontend's iVisaUrl already
    treats an empty code as "fall back to iVisa's generic homepage",
    exactly like before this existed, so there's no broken state here,
    only "couldn't improve on the old generic link for this one".

    For a multi-leg destination ("Mexico City to Cancún, Mexico") this
    resolves the FULL string via one Places search rather than splitting
    it first — same approach destination_search_city's fallback already
    relies on (the country is usually still identifiable even when the
    specific multi-city phrasing confuses a plain name search), and
    multi-LEG but single-COUNTRY is the overwhelmingly common case for
    this app's routes.

    Dec 2026 (Gerry, Build Your Own Trip country filter): now backed by
    database.destination_country_cache — a destination's real country is
    effectively permanent, so after the first resolution for a given
    destination string, every later call (visa-by-country on a repeat
    route request, or the new per-candidates-request country filter in
    main.py — different budgets/activity_types for the same city no
    longer each pay for their own lookup) reads the cache instead of
    making a new Places search. An unresolved result is cached too, so an
    unresolvable destination isn't re-queried forever either.
    """
    cached = database.get_destination_country_cache(destination)
    if cached is not None:
        return cached
    place = resolve_destination_place(destination)
    country = _country_from_place(place)
    database.save_destination_country_cache(destination, country)
    return country


def _country_from_place(place: dict | None) -> dict:
    """
    Body of resolve_destination_country, split out so a caller that
    already has the `place` dict (enrich_itinerary_with_photos — it also
    needs the same place's lat/lng as a stop-matching anchor, see
    _pick_closest_match) can get the country from it without a second,
    duplicate Places API call for the same destination.
    """
    if not place:
        return {"name": "", "code": ""}
    for comp in place.get("addressComponents") or []:
        if "country" in (comp.get("types") or []):
            return {
                "name": (comp.get("longText") or "").strip(),
                "code": (comp.get("shortText") or "").strip().upper(),
            }
    return {"name": "", "code": ""}


def filter_places_by_destination_country(raw_places: list[dict], destination_country_code: str) -> list[dict]:
    """
    Drops any place whose own addressComponents country code doesn't
    match destination_country_code. Real bug this fixes (Gerry, Dec 2026,
    live test): a "China" Build Your Own Trip food search returned "Wo Hop
    · Chinese Restaurant · Manhattan" — Google's Text Search textQuery
    alone isn't geographically restrictive, so a cuisine-keyword match
    ("Chinese restaurant") can outrank actual location with nothing else
    constraining the search to the right country.

    destination_country_code="" (couldn't be resolved — see
    resolve_destination_country) skips filtering entirely, and a place
    with no country component of its own is KEPT rather than dropped —
    fails open in both directions, same permissive-unless-proven-wrong
    philosophy as fits_budget above, so a geocoding gap never wipes out an
    otherwise-legitimate destination's candidates.
    """
    if not destination_country_code:
        return raw_places
    kept = []
    dropped_names = []
    for p in raw_places:
        code = _country_from_place(p).get("code", "")
        if not code or code == destination_country_code:
            kept.append(p)
        else:
            dropped_names.append(p.get("displayName", {}).get("text", "?"))
    if dropped_names:
        print(f"[Places] Dropped {len(dropped_names)} place(s) outside destination country "
              f"{destination_country_code}: {', '.join(dropped_names[:10])}")
    return kept


def destination_search_city(destination: str) -> str:
    """
    Best-effort city/region name to append to a stop's own name when
    searching Places or Unsplash (so a generic stop name like "Zócalo"
    doesn't get confused with a same-named place elsewhere), and the
    (city, stop name) key used for stop_cache lookups/writes — every call
    site that needs either MUST go through this one function, or cache
    reads and writes silently stop matching each other.

    For a normal single-destination route ("Vienna, Austria") this is
    just the part before the first comma/&/and — unchanged from the
    original logic this replaces (inlined identically at 7 call sites
    before Nov 2026's task 14 route-quality pass).

    For a multi-city or multi-leg route ("Mexico City to Cancún, Mexico",
    "Hawaii (Oahu & Maui), USA") that first-split heuristic used to grab a
    garbled fragment and glue it onto EVERY stop regardless of which leg
    it's actually on: "Mexico City to Cancún" appended to "Taxco" or
    "Zócalo" (nowhere near Mexico City OR Cancún specifically — confirmed
    live as the reason Zócalo's Places search came back with literally no
    match, despite being one of the most famous squares in the Americas);
    or even "Hawaii (Oahu" for "Hawaii (Oahu & Maui), USA" (the split
    regex matched the "&" inside the parens before it ever reached the
    comma). Detected via a standalone "to" or a "(" in the string; falls
    back to the country name after the LAST comma instead — less specific
    than a real city, but always geographically correct for every single
    stop on a multi-leg route, which beats a wrong or nonsensical one
    every time.
    """
    d = (destination or "").strip()
    is_multi_leg = bool(re.search(r"\bto\b", d, re.IGNORECASE)) or "(" in d
    if is_multi_leg and "," in d:
        return d.rsplit(",", 1)[-1].strip()
    return re.split(r"\s*(?:,|&|\band\b)\s*", d, maxsplit=1, flags=re.IGNORECASE)[0].strip()


def _haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    """
    Great-circle distance between two (lat, lng) points, in km. Local copy
    of trip_builder._haversine_km — not imported from there to avoid a
    places.py <-> trip_builder.py circular import (trip_builder already
    imports from places).
    """
    lat1, lng1 = math.radians(a[0]), math.radians(a[1])
    lat2, lng2 = math.radians(b[0]), math.radians(b[1])
    dlat, dlng = lat2 - lat1, lng2 - lng1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlng / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


# Nov 2026 (Gerry's "т.7 follow-up" bug report): a stop search like
# "Giolitti, Rome" or "Bordalo II, Porto" can match several real places
# sharing the same (or a near-identical chain) name — e.g. a second
# Giolitti branch out near Termini station, far from the famous one near
# the Pantheon that the video actually showed; Bordalo II's street-art
# rabbit sculpture is in Vila Nova de Gaia, but a same-named result can
# resolve to central Porto instead. Without any geographic check, the
# code just took Google's own top-ranked name match — which ranks by
# text relevance/popularity, NOT by which branch is actually in this
# destination. This constant is the "reject a match that's too far"
# half of Gerry's own fix suggestion — see _pick_closest_match below for
# the "prefer the closest of several candidates" half.
_MAX_STOP_DISTANCE_FROM_ANCHOR_KM = 60.0


def _cluster_center(locations: list[tuple[float, float] | None]) -> tuple[float, float] | None:
    """
    Centroid (mean lat, mean lng) of a set of already-resolved points,
    skipping any None entries; None if nothing usable was given. Local
    duplicate of trip_builder.cluster_center — not imported from there,
    same reason as _haversine_km above (trip_builder already imports from
    places, so the reverse import would be circular).

    Used to build each DAY's own proximity anchor (see
    enrich_itinerary_with_photos/backfill_stop_facts's per-day
    re-anchoring pass) instead of one single whole-itinerary anchor —
    Gerry's Nov 2026 fix for multi-city routes (Hawaii's Oahu + Maui;
    Mexico City → Cancún): a single destination-level anchor sits
    somewhere between two real sub-destinations, which can be closer to
    the WRONG city's same-named place than a same-day stop's own
    neighbors would be.
    """
    valid = [loc for loc in locations if loc is not None]
    if not valid:
        return None
    lat = sum(p[0] for p in valid) / len(valid)
    lng = sum(p[1] for p in valid) / len(valid)
    return (lat, lng)


def _pick_closest_match(candidates: list[dict], query_core: str, anchor: tuple[float, float] | None) -> dict | None:
    """
    Given Places results already filtered to plausible name matches,
    returns the one to use. With no anchor (destination-level lat/lng
    unavailable), keeps the old behavior: Google's own top-ranked match.
    With an anchor, prefers whichever candidate is geographically closest
    to it — this alone fixes the "wrong branch" bug, since the real,
    video-shown branch is virtually always the closer one. A candidate
    beyond _MAX_STOP_DISTANCE_FROM_ANCHOR_KM is only used when nothing
    closer exists at all (a genuinely far-flung stop on a real multi-town
    regional route must still get a result, not silently none) — logged
    either way so a true "too far, something's wrong" case is visible in
    Railway logs rather than silently accepted.
    """
    if not candidates:
        return None
    if anchor is None:
        return candidates[0]
    scored = []
    for place in candidates:
        loc = _location_from_place(place)
        dist = _haversine_km(anchor, loc) if loc else None
        scored.append((dist, place))
    with_distance = [(d, p) for d, p in scored if d is not None]
    if not with_distance:
        return candidates[0]  # none of the matches had usable coordinates at all
    with_distance.sort(key=lambda dp: dp[0])
    best_dist, best_place = with_distance[0]
    if best_dist > _MAX_STOP_DISTANCE_FROM_ANCHOR_KM:
        name = best_place.get("displayName", {}).get("text", "")
        print(f"[Places] '{query_core}' best match '{name}' is {best_dist:.0f}km from the destination anchor — no closer candidate, using it anyway")
    return best_place


def _is_uncertain_match(place: dict | None, query_core: str, city: str = "") -> bool:
    """
    Dec 23 2026 (Gerry: "mark a fallback-resolved stop as uncertain, don't
    let a wrong place like 'Mary Rome Apartment' slip in silently") — True
    when `place` (whatever _pick_closest_match ultimately chose) does NOT
    itself plausibly name-match `query_core`. That only happens when
    _search_candidates_for_query's raw-fallback kicked in (see that
    function's docstring — triggered when NOTHING in Google's results
    passed the loose word-overlap check, so Google's own top-ranked
    result was used anyway rather than dropping the stop's coordinates
    entirely).

    `city` (round 2, Gerry: false positives — "Villa Medici" vs Google's
    "Villa Medici, Rome") is passed through to _names_plausibly_match so
    the destination city can't skew the comparison either way — every
    call site here already has it in scope.

    Recomputed post-hoc here instead of threading a bool through every
    _search_candidates_for_query call site (there are several, most of
    which don't attach this to a Stop at all) — cheap (same
    word-overlap check, just re-run once on the FINAL winner) and keeps
    every other caller untouched.
    """
    if not place:
        return False
    display_name = (place.get("displayName") or {}).get("text", "")
    return not _names_plausibly_match(query_core, display_name, city=city)


def _location_from_place(place: dict) -> tuple[float, float] | None:
    """
    Extracts (lat, lng) from a Places API (New) result's `location` field
    (only present now that the field mask includes "places.location").
    Returns None when absent rather than (0, 0), which would otherwise
    silently plot a stop in the Gulf of Guinea on the route Map view.
    """
    loc = place.get("location") or {}
    lat, lng = loc.get("latitude"), loc.get("longitude")
    if lat is None or lng is None:
        return None
    return (lat, lng)


def _empty_facts() -> dict:
    """A fresh all-empty facts dict — task 8's "Places has nothing to say
    about this place" answer. Always a new dict (never a shared/mutated
    default) since callers may fill it in piecemeal."""
    return {
        "place_type": "", "address": "", "area_label": "",
        "opening_hours_weekly": [], "rating": 0.0, "user_rating_count": 0,
        "price_level": "", "is_free": False, "is_likely_paid": False,
    }


def _place_type_display(place: dict) -> str:
    """Google's own human-readable category for a place, e.g. "Art museum"
    (Places' primaryTypeDisplayName) — never our own guess at a category."""
    return ((place.get("primaryTypeDisplayName") or {}).get("text") or "").strip()


# Nov 2026 (task 14 route-quality pass): primaryTypeDisplayName (above) is
# genuinely EMPTY for a large share of real, confidently-matched places —
# confirmed live across a 20-stop sample of "missing Google data" stops:
# 70% actually had a full formattedAddress (Places found them fine) but no
# display-name type at all — villages/towns (Qrendi, Frigiliana, Taxco),
# streets (Victoria Street, Champs-Élysées), neighbourhoods (Trastevere),
# and even a famous landmark (Casa Milà). Google's raw `types` array (a
# Basic-tier field — always returned, no extra SKU cost, just needed in the
# field mask — see _search_places) is far more reliable, just machine-coded
# rather than human-readable, so this maps the common ones a travel stop
# can plausibly be to a short display label. Checked in array order (a
# place's own types list leads with its most-specific type), first match
# wins. Deliberately NOT exhaustive — covers the categories that actually
# show up on a travel itinerary, with "Landmark" as the catch-all for the
# two broadest, near-universal types (tourist_attraction/point_of_interest)
# so a real, confirmed place essentially never has to come back with no
# type label at all.
_TYPE_DISPLAY_FALLBACK = {
    "museum": "Museum", "art_gallery": "Art gallery",
    "church": "Church", "hindu_temple": "Temple", "mosque": "Mosque",
    "synagogue": "Synagogue", "place_of_worship": "Place of worship",
    "park": "Park", "national_park": "National park",
    "natural_feature": "Natural landmark", "beach": "Beach",
    "zoo": "Zoo", "amusement_park": "Amusement park", "aquarium": "Aquarium",
    "shopping_mall": "Shopping", "market": "Market",
    "night_club": "Nightlife", "bar": "Bar", "cafe": "Café",
    "restaurant": "Restaurant", "bakery": "Bakery", "food": "Restaurant",
    "lodging": "Hotel", "campground": "Campground",
    "route": "Street", "neighborhood": "Neighbourhood",
    "sublocality": "Neighbourhood", "sublocality_level_1": "Neighbourhood",
    "locality": "Village/town", "administrative_area_level_3": "Village/town",
    "stadium": "Stadium", "plaza": "Square", "marina": "Marina",
    "spa": "Spa", "casino": "Casino",
    "tourist_attraction": "Landmark", "point_of_interest": "Landmark",
}


def _place_type_fallback(place: dict) -> str:
    """Fallback category label from Google's raw `types` array — see
    _TYPE_DISPLAY_FALLBACK above for why/when this is needed."""
    for t in place.get("types") or []:
        label = _TYPE_DISPLAY_FALLBACK.get(t)
        if label:
            return label
    return ""


# Place `types` that indicate a free-to-enter outdoor attraction — used to
# classify a place as free when it has no priceLevel at all, which is
# normal for this category (Google's priceLevel field is really meant for
# restaurants/bars/paid attractions, not parks). Shared by both pipelines
# that need an is_free judgment from a raw Places result: Build Your Own
# Trip's budget-tier filtering (trip_builder.fits_budget) and, as of task
# 13 (Nov 2026), video-extracted stops' facts (_facts_from_place below) —
# moved here from trip_builder.py so both can use the one definition.
#
# Deliberately does NOT include "historical_landmark" or "monument" — real
# bug: those two types are too ambiguous to treat as a reliable free
# signal. Many world-famous PAID attractions (the Colosseum, Arc de
# Triomphe) carry these exact types despite requiring a paid ticket, so
# including them here was silently marking those as is_free=True.
#
# "route" added task 13: a public street/road segment — confirmed live as
# a real gap on both Bari ("Corso Vittorio Emanuele II, Bari") and Vienna
# ("Graben & Kohlmarkt") routes, both typed "route" by Places and both
# showing the ticket button despite being ordinary public streets. Unlike
# historical_landmark/monument above, this one has no ambiguity to guard
# against: nothing with Places type "route" is a ticketed, admission-
# charging entity — a street cannot require a ticket to walk down.
#
# national_park/state_park REMOVED (task 13 review, Nov 2026): most
# charge a real entrance fee worldwide (Yellowstone, Yosemite, and most
# others) — Gerry's rule applies: when genuinely unsure, don't claim
# free. This lookup has no priceLevel at all to double-check with (see
# _is_free_by_type's docstring below), so there's no way to tell a paid
# national park from a free local one here — type alone isn't a reliable
# enough signal for this one, unlike plaza/beach/route.
_FREE_TYPE_HINTS = {
    "park", "plaza", "hiking_area", "natural_feature", "beach", "square",
    "garden", "observation_deck", "route",
}

# Types that are NEVER free, regardless of anything else — checked even
# when the SAME place also carries a type from _FREE_TYPE_HINTS. This
# matters because Google commonly DOUBLE-tags a place with both a
# specific and a generic type — e.g. a real-world confirmed case:
# Haleakalā National Park came back typed ["national_park", "park", ...],
# so merely removing "national_park"/"state_park" from _FREE_TYPE_HINTS
# (first attempt, Nov 2026) did NOT stop it: the generic "park" type
# alongside it still matched the hint set. Listing them here instead
# blocks them unconditionally, before the hint-set check ever runs, no
# matter what else the place is also typed as. Botanical gardens, zoos
# and amusement parks are the same story (plenty are ALSO typed "park")
# and are overwhelmingly paid attractions worldwide — same reasoning as
# national_park/state_park: no priceLevel to confirm either way at this
# field-mask tier, so the type itself is treated as a reliable NEGATIVE
# signal here rather than just "not asserted free".
_NEVER_FREE_TYPES = {
    "botanical_garden", "zoo", "amusement_park", "national_park", "state_park",
}

# Name-based version of the same rule, broader and independent of
# `types`: ANY place whose name contains "garden", "gardens", or
# "botanical" is never free. This exists because plenty of real paid
# gardens are typed plain "park"/"tourist_attraction" rather than
# "botanical_garden" (Keukenhof, Gardens by the Bay below are both
# examples) — type alone would miss them, but the name itself is a
# reliable tell. Checked case-insensitively against BOTH the place's own
# Places displayName AND the original stop/query name passed in — Nov
# 2026 fix: checking displayName alone missed two confirmed live cases
# (Upper Barrakka Gardens, Villa Borghese Gardens) because Places' fuzzy
# name-match (_names_plausibly_match, ~40% word overlap) can confidently
# match a candidate whose OWN displayName lacks "garden(s)" even though
# it's the same place we display under a "...Gardens" name — e.g. Google
# lists Rome's Villa Borghese park as plain "Villa Borghese", no
# "Gardens" in its displayName at all, even though that's exactly what
# we call it and it's the same paid-adjacent place either way.
_NEVER_FREE_NAME_SUBSTRINGS = ("garden", "gardens", "botanical")

# Named backstop (Nov 2026, task 13 review): specific, famous paid
# places that slip past BOTH rules above — their Places `types` carry a
# free hint (park/plaza/etc, not the never-free types) AND their name
# has none of "garden"/"gardens"/"botanical" in it. Kept as an explicit
# list per Gerry's instruction, as a backstop alongside (not instead of)
# the two general rules above — e.g. "Tivoli Gardens" and "Keukenhof"
# are now also caught by the name rule, but stay listed here too for
# certainty. Matched as a case-insensitive substring of displayName.
# Deliberately NOT an attempt at a general "paid park" detector (there
# isn't one available at this field-mask tier — see _is_free_by_type's
# docstring): any OTHER paid place not covered by these three rules can
# still slip through as a false "free" until it's reported and added.
_PAID_DESPITE_FREE_TYPE = {
    "park güell", "parc güell",  # Barcelona — timed-entry paid ticket
    "keukenhof",  # Netherlands — paid seasonal garden
    "gardens by the bay",  # Singapore — the ticketed domes specifically
    "tivoli gardens",  # Copenhagen — paid amusement park/pleasure garden
    # Generic phrase rule (Gerry, Nov 2026 dry-run review): ANY place with
    # "Cultural Park" in its name, not just one named example — confirmed
    # live case: Garuda Wisnu Kencana Cultural Park (Bali) came back
    # is_free=true (type "park", no "garden" in the name), but it's a real
    # paid cultural park (~125,000 IDR entry). Unlike the other entries
    # above, this one is intentionally a generic phrase rather than one
    # specific place, since "Cultural Park" names a whole category of
    # ticketed attractions worldwide, the same way "amusement_park" does
    # as a TYPE — this is its name-based equivalent for places Google
    # doesn't type that way.
    "cultural park",
}


def _is_free_by_type(place: dict, stop_name: str = "") -> bool:
    """
    See the three rule sets above for what this excludes and why. This
    lookup (video-route stops) never has Places' priceLevel to fall back
    on — it stays on the cheaper Pro tier (see the field mask comment on
    enrich_itinerary_with_photos) — so `types`/`displayName` are the only
    signals available; every exclusion rule here exists because type
    alone was confirmed (or is strongly expected) to produce a false
    "free" on a real, paid attraction.

    `stop_name`: the original stop/query name as WE display it (optional,
    defaults to "" for callers that don't have a separate target name —
    e.g. trip_builder's broad-category candidates, where the Places
    result IS the name). When given, the name-based rules below check it
    in addition to the matched place's own displayName, since the two
    can legitimately differ (fuzzy matching can confirm a candidate whose
    displayName doesn't say "Gardens" even though that's what we call
    it) — see _NEVER_FREE_NAME_SUBSTRINGS' docstring.
    """
    types = set(place.get("types", []) or [])
    if types & _NEVER_FREE_TYPES:
        return False
    if not (types & _FREE_TYPE_HINTS) or place.get("priceLevel"):
        return False
    display_name = ((place.get("displayName") or {}).get("text") or "").strip().lower()
    stop_name = (stop_name or "").strip().lower()
    if any(sub in display_name or sub in stop_name for sub in _NEVER_FREE_NAME_SUBSTRINGS):
        return False
    if any(paid in display_name or paid in stop_name for paid in _PAID_DESPITE_FREE_TYPE):
        return False
    return True


# Task 13 follow-up (Nov 2026, "three states" fix): is_free's job is only
# "are we CONFIDENT this is free" — a False from it never meant "confident
# paid", just "not confident free", but the frontend used to treat it that
# way anyway (showed "Get tickets" on any !is_free stop). That's wrong for
# a real, free public place we're merely uncertain about by type/name alone
# — confirmed live: Villa Borghese and Upper Barrakka Gardens are genuinely
# free, is_free correctly says False for them (their name matches the
# garden rule), but they are NOT ticketed attractions, so they should get
# neither the "Free" label nor a ticket button. This second, independent
# classification exists to name the ONLY types/signals we're actually
# confident mean "this charges admission" — the frontend now shows: Free
# when is_free; "Get tickets" when is_likely_paid; neither otherwise.
# "And similar" per Gerry's instruction — picked the other common
# definitely-ticketed attraction types Places uses that aren't already
# covered by _NEVER_FREE_TYPES above (which exists for a different reason:
# blocking false "free", not asserting "paid"); some types overlap both
# sets on purpose (e.g. a zoo should never be free AND should get tickets).
_LIKELY_PAID_TYPES = {
    "museum", "art_gallery", "aquarium", "planetarium",
    "zoo", "amusement_park", "water_park",
    "national_park", "state_park", "botanical_garden",
}


def _is_likely_paid_by_type(place: dict, stop_name: str = "") -> bool:
    """
    True only when we have a REAL signal this is a ticketed attraction —
    never the mere absence of a free signal (that's what makes this safe
    to use as "show Get tickets", unlike the old `!is_free` shortcut).
    Three signals, any one is enough:
      1. A type in _LIKELY_PAID_TYPES (museum, zoo, aquarium, etc.).
      2. A real Places priceLevel that isn't PRICE_LEVEL_FREE — only ever
         present on the Enterprise-tier lookup (trip_builder), never on
         the Pro-tier video-stop lookup, but checked here too so both
         pipelines share one function and neither has to remember this.
      3. The place/stop name matches _PAID_DESPITE_FREE_TYPE — these are
         specific, famous attractions we KNOW are paid (that's why they're
         in that list at all), unlike the general "garden" name rule in
         _is_free_by_type, which only means "uncertain", not "paid", and
         is deliberately NOT repeated here.
    """
    types = set(place.get("types", []) or [])
    if types & _LIKELY_PAID_TYPES:
        return True
    price_level = place.get("priceLevel", "") or ""
    if price_level and price_level != "PRICE_LEVEL_FREE":
        return True
    display_name = ((place.get("displayName") or {}).get("text") or "").strip().lower()
    stop_name = (stop_name or "").strip().lower()
    if any(paid in display_name or paid in stop_name for paid in _PAID_DESPITE_FREE_TYPE):
        return True
    return False


def _city_label_from_components(place: dict) -> str:
    """
    Pulls the actual city/town name out of Places' addressComponents —
    deliberately NOT the same thing as _area_label_from_components below
    (that one is a neighbourhood on purpose, e.g. "Trastevere"). Added
    Dec 2026 for Build Your Own Trip's candidate picker: a country-wide
    destination (e.g. "China") can return candidates spread across many
    distant cities with no indication on the card of which city each one
    is in, so a traveler trying to keep their picks in "1-2 nearby
    regions" has nothing to go on. Prefers a true "locality" component;
    falls back to "administrative_area_level_2" (county/prefecture-level,
    covers small towns Places doesn't tag with a locality) then
    "administrative_area_level_1" (province/state, last resort for a
    rural place with neither). Returns "" when Places has none of these.
    """
    components = place.get("addressComponents") or []
    for wanted in ("locality", "administrative_area_level_2", "administrative_area_level_1"):
        for comp in components:
            if wanted in (comp.get("types") or []):
                return (comp.get("longText") or comp.get("shortText") or "").strip()
    return ""


def _area_label_from_components(place: dict) -> str:
    """
    Pulls a neighbourhood/area name out of Places' addressComponents —
    task 8: this used to be an AI guess (hotel stops only); now it's
    Google's own geocoded component, for every stop. Prefers a true
    "neighborhood" component; falls back to the broader "sublocality"
    level when a place has no finer neighbourhood data (both read as "the
    area" to a traveler, unlike "locality", which is the whole city).
    Returns "" when Places has neither.
    """
    components = place.get("addressComponents") or []
    for wanted in ("neighborhood", "sublocality", "sublocality_level_1"):
        for comp in components:
            if wanted in (comp.get("types") or []):
                return (comp.get("longText") or comp.get("shortText") or "").strip()
    return ""


def _opening_hours_weekly(place: dict) -> list[str]:
    """
    Google's own 7-line weekly schedule text (e.g. "Monday: 9:00 AM – 6:00
    PM"), verbatim — task 8. Deliberately NOT "open now" or "today's
    hours": those are only correct at the moment they're fetched and go
    stale the instant this gets cached/reused for a later visitor, so
    "open now"/"today" is computed by the frontend from this weekly
    schedule at render time instead, never stored.
    """
    hours = (place.get("regularOpeningHours") or {}).get("weekdayDescriptions") or []
    return [str(h).strip() for h in hours if str(h).strip()]


def _facts_from_place(place: dict, stop_name: str = "") -> dict:
    """Bundles every task-8 Google-sourced fact for one matched place, plus
    (task 13, Nov 2026) is_free and is_likely_paid — see _empty_facts for
    the shape when nothing is known. `stop_name`: see _is_free_by_type's
    docstring — passed through so the name-based free/paid rules also see
    our own display name, not just Places' possibly-different matched
    name."""
    return {
        "place_type": _place_type_display(place) or _place_type_fallback(place),
        "address": (place.get("formattedAddress") or "").strip(),
        "area_label": _area_label_from_components(place),
        "opening_hours_weekly": _opening_hours_weekly(place),
        "rating": place.get("rating", 0) or 0.0,
        "user_rating_count": place.get("userRatingCount", 0) or 0,
        "price_level": place.get("priceLevel", "") or "",
        "is_free": _is_free_by_type(place, stop_name=stop_name),
        "is_likely_paid": _is_likely_paid_by_type(place, stop_name=stop_name),
    }


def _strip_parenthetical(name: str) -> str:
    """
    Strips a trailing "(...)" annotation from a place name, e.g.
    "Zócalo (Plaza de la Constitución)" -> "Zócalo". Used as a one-time
    retry in _get_place_photo_location_and_facts below.
    """
    return re.sub(r"\s*\([^)]*\)\s*$", "", name).strip()


def _get_place_photo_location_and_facts(query: str, max_width: int = 800, anchor: tuple[float, float] | None = None) -> tuple[str, tuple[float, float] | None, dict]:
    """
    Same name-matching logic as _get_place_photo_url, but also returns the
    matched place's (lat, lng) — used to populate Stop.lat/Stop.lng for the
    route Map view (index.html) — AND its task-8 facts dict (see
    _facts_from_place), all for free: everything rides along on the same
    Text Search response already fetched for the photo. Returns ("", None,
    _empty_facts()) when nothing confidently matches; returns ("", location,
    facts) when a confident name match has coordinates/facts but no usable
    photo — a stop can still get a map pin and real facts without a photo.

    `anchor` (Nov 2026 fix), when given, is the destination's own (lat,
    lng) — see enrich_itinerary_with_photos/backfill_stop_facts, which
    resolve it once per itinerary via resolve_destination_place. Used to
    pick the closest of several same-named Places matches rather than
    whichever one Google's text relevance ranked first — see
    _pick_closest_match's docstring for the real-world bug this fixes.
    Safe to omit (defaults to the old no-location-check behavior) for any
    call site that doesn't have a destination-level anchor handy.

    Fallback (Nov 2026 — Zócalo, Mexico City): when the stop's name has a
    parenthetical annotation like "Zócalo (Plaza de la Constitución)" and
    the full form finds no confident match, retries ONCE with the
    annotation stripped. Google's Text Search can fail to resolve the
    combined form even though the bare name alone matches cleanly — this
    costs one extra Places call, only ever on an otherwise-failed lookup.
    """
    result = _get_place_photo_location_and_facts_core(query, max_width, anchor)
    _photo_url, location, facts = result
    if location is not None or any(facts.values()):
        return result  # already got a usable match — no need to retry

    query_core, _, rest = query.partition(",")
    if "(" not in query_core:
        return result  # nothing to strip, retrying would just repeat the same search

    stripped_core = _strip_parenthetical(query_core)
    if not stripped_core or stripped_core == query_core:
        return result

    retry_query = f"{stripped_core},{rest}" if rest else stripped_core
    print(f"[Places] No match for '{query}' — retrying without parenthetical as '{retry_query}'")
    return _get_place_photo_location_and_facts_core(retry_query, max_width, anchor)


def _search_candidates_for_query(query: str, match_name: str = "") -> tuple[list[dict], str]:
    """
    Front half of _get_place_photo_location_and_facts_core: runs the
    Places Text Search for `query` and returns its name-matching
    candidates (Google's own relevance order, NOT yet narrowed to one)
    plus query_core (the name portion before the first comma).

    Split out (Nov 2026, per-day anchoring fix) so a caller that needs to
    pick a final match against MORE THAN ONE possible anchor — see
    enrich_itinerary_with_photos/backfill_stop_facts's per-day
    re-anchoring pass — can do so by calling _resolve_candidates twice on
    this SAME list, without paying for a second Places call just to
    re-rank results it already has.

    `match_name` (Dec 23 2026, AI Check "Add" picker fix): override for
    the plausibility check below, used when `query` carries EXTRA search
    context beyond the place's own name (place-type hint + neighbourhood
    — e.g. query="Mary micro bar bakery Monti Rome" but the place is just
    named "Mary"). Without this, the word-overlap ratio gets diluted by
    all the extra context words and can reject a real, correctly-named
    candidate just because its own Google listing doesn't also say
    "bakery" or "Monti". Omit it (every call site but
    search_place_candidates_for_admin does) to keep the old behavior:
    query_core derived from `query` itself.
    """
    # max_results raised 3 -> 5 (Nov 2026 wrong-branch fix): one Places
    # Text Search call either way (cost is per-request, not per-result),
    # but a same-named "wrong branch" place is sometimes ranked #4-#5 by
    # Google's own text relevance — _pick_closest_match can only prefer
    # the geographically-closer candidate if it's actually in this list.
    places = _search_places(query, max_results=5)
    query_core = match_name.strip() if match_name.strip() else query.split(",")[0]
    if not places:
        print(f"[Places] No places found for '{query}'")
        return [], query_core
    name_matches = [p for p in places if _names_plausibly_match(query_core, p.get("displayName", {}).get("text", ""))]
    if not name_matches:
        # Dec 23 2026 fix (Gerry, "Villa Medici missing coordinates"): a
        # real, correctly-ranked place can have a Google listing name that
        # shares NO words with how a traveler/the AI names it — Villa
        # Medici's own Google listing is "Académie de France à Rome", zero
        # word overlap with "Villa Medici", so the loose name check above
        # rejected it outright even though it was Google's #1-ranked,
        # correct result. Falling back to Google's own raw search ranking
        # (instead of giving up with an empty list) still goes through the
        # caller's anchor-based pick (_pick_closest_match) and the
        # geo-sanity check further downstream
        # (places._stop_location_is_plausible) — both still guard against
        # a truly wrong/unrelated result; this only stops a REAL match
        # from being thrown away before either one gets a chance to see it.
        print(f"[Places] No name-overlap match for '{query}' among {len(places)} result(s) — "
              f"using Google's own top ranking instead of dropping the stop")
        return places, query_core
    return name_matches, query_core


def _resolve_candidates(candidates: list[dict], query_core: str, anchor: tuple[float, float] | None, max_width: int = 800) -> tuple[str, tuple[float, float] | None, dict]:
    """
    Back half of _get_place_photo_location_and_facts_core: picks the best
    of `candidates` for `anchor` (see _pick_closest_match) — among several
    same-named candidates, prefers the one closest to the anchor instead
    of blindly taking Google's own top-ranked match, which was the root
    cause of real stops resolving to the wrong branch (Giolitti near
    Termini instead of the Pantheon one; Bordalo II's rabbit in central
    Porto instead of Vila Nova de Gaia) — then extracts (photo_url,
    location, facts) from the winner.

    Pure and side-effect-free (beyond logging), so it's cheap to call
    twice against two different anchors on the same candidate list — see
    _search_candidates_for_query's docstring.
    """
    place = _pick_closest_match(candidates, query_core, anchor)
    if not place:
        return "", None, _empty_facts()
    location = _location_from_place(place)
    facts = _facts_from_place(place, stop_name=query_core)
    photos = place.get("photos", [])
    if not photos:
        return "", location, facts
    photo_candidates = photos[:5]
    landscape = [p for p in photo_candidates if p.get("widthPx", 0) > p.get("heightPx", 0)]
    best = max(landscape or photo_candidates, key=lambda p: p.get("widthPx", 0))
    return _build_photo_url(best.get("name", ""), max_width), location, facts


def _get_place_photo_location_and_facts_core(query: str, max_width: int = 800, anchor: tuple[float, float] | None = None) -> tuple[str, tuple[float, float] | None, dict]:
    """
    Original single-attempt body of _get_place_photo_location_and_facts —
    see that function's docstring. Now built from the two split-out
    halves above (_search_candidates_for_query + _resolve_candidates);
    external behavior is unchanged.
    """
    candidates, query_core = _search_candidates_for_query(query)
    if not candidates:
        return "", None, _empty_facts()  # already logged inside _search_candidates_for_query
    photo_url, location, facts = _resolve_candidates(candidates, query_core, anchor, max_width)
    if location is None and not any(facts.values()):
        print(f"[Places] No confident name match for '{query}' — skipping photo rather than risk a wrong one")
    return photo_url, location, facts


def _get_place_photo_and_location(query: str, max_width: int = 800) -> tuple[str, tuple[float, float] | None]:
    """
    Thin wrapper around _get_place_photo_location_and_facts for call sites
    that only need the photo+location (kept so nothing else has to
    change) — see that function for the real logic.
    """
    url, location, _facts = _get_place_photo_location_and_facts(query, max_width)
    return url, location


def _get_place_photo_url(query: str, max_width: int = 800) -> str:
    """
    Given a search query (e.g. "Cafe 67, Rome"), returns one photo URL or
    "". Thin wrapper around _get_place_photo_and_location for call sites
    that only need the photo — kept so nothing else has to change.
    """
    url, _ = _get_place_photo_and_location(query, max_width)
    return url


def _unsplash_candidates(query: str, per_page: int = 6) -> list[dict]:
    """
    Fetches raw Unsplash search results (id, urls, likes, user, links) for
    one query. Excludes Unsplash+ ("plus") photos — those are a separate
    paid license tier and get served with a visible tiled watermark unless
    the requesting app has an Unsplash+ subscription, which this app
    doesn't. Regular free-tier Unsplash photos have no such restriction.
    """
    if not UNSPLASH_ACCESS_KEY:
        return []
    try:
        resp = requests.get(
            UNSPLASH_SEARCH_URL,
            params={"query": query, "per_page": per_page, "orientation": "landscape"},
            headers={"Authorization": f"Client-ID {UNSPLASH_ACCESS_KEY}"},
            timeout=6,
        )
        # Unsplash returns these on every response (even successful ones) —
        # logging them means a rate-limit problem shows up immediately in
        # Railway logs instead of being guessed at after the fact. Demo-tier
        # apps get 50/hour; Production-tier gets 5000/hour.
        limit = resp.headers.get("X-Ratelimit-Limit")
        remaining = resp.headers.get("X-Ratelimit-Remaining")
        if limit and remaining:
            print(f"[Unsplash] Rate limit: {remaining}/{limit} remaining this hour")
        if resp.status_code != 200:
            print(f"[Unsplash] HTTP {resp.status_code} for '{query}': {resp.text[:200]}")
            return []
        results = resp.json().get("results", [])
        return [r for r in results if not r.get("plus")]
    except Exception as e:
        print(f"[Unsplash] Exception for '{query}': {type(e).__name__}: {e}")
        return []


def _attribution_from_candidate(c: dict) -> UnsplashAttribution:
    """
    Extracts the fields Unsplash's API guidelines require us to display
    whenever a photo is shown: the photographer's name + profile link, and
    a link to the photo's own Unsplash page.
    """
    user = c.get("user") or {}
    return UnsplashAttribution(
        photographer_name=user.get("name", ""),
        photographer_url=(user.get("links") or {}).get("html", ""),
        unsplash_url=(c.get("links") or {}).get("html", ""),
    )


def trigger_unsplash_download_url(download_location: str) -> None:
    """
    Fires Unsplash's required "download" tracking event given a photo's
    own download_location URL directly — the shared implementation
    _trigger_unsplash_download (below) uses when it already has the raw
    candidate dict, and main.py's /admin/set-cover-photo uses directly
    when the admin panel sends back just the URL it was given earlier
    (see get_cover_photo_candidates — round-tripping the whole raw
    candidate to the frontend and back isn't worth it for one string).
    Best-effort: this should never block or fail the caller's response.
    """
    if not download_location or not UNSPLASH_ACCESS_KEY:
        return
    try:
        requests.get(
            download_location,
            headers={"Authorization": f"Client-ID {UNSPLASH_ACCESS_KEY}"},
            timeout=4,
        )
    except Exception as e:
        print(f"[Unsplash] Download-tracking ping failed (non-fatal): {type(e).__name__}: {e}")


def _trigger_unsplash_download(c: dict) -> None:
    """Fires the download ping for a photo that's actually being used (not just browsed in search results) — part of Unsplash's API guidelines for Production access."""
    trigger_unsplash_download_url((c.get("links") or {}).get("download_location", ""))


def best_fresh_unsplash_photo(query: str, used_ids: set | None = None) -> tuple[str, UnsplashAttribution | None]:
    """
    Returns (url, attribution) for the best-liked Unsplash result for
    `query` that isn't already in `used_ids`, or ("", None) if nothing
    came back. Shared by enrich_itinerary_with_photos (which passes a set
    it tracks across every stop in one itinerary, so the same photo never
    shows twice on one route page) and trip_builder.hotel_to_recommendation_dict
    (a one-off lookup — pass None, a fresh set is used).
    """
    if used_ids is None:
        used_ids = set()
    for c in sorted(_unsplash_candidates(query, per_page=10), key=lambda r: r.get("likes", 0), reverse=True):
        cid, url = c.get("id"), c.get("urls", {}).get("full")
        if url and cid not in used_ids:
            used_ids.add(cid)
            _trigger_unsplash_download(c)
            return url, _attribution_from_candidate(c)
    return "", None


def _destination_country(destination: str) -> str:
    """
    Best-effort country name: the part after the LAST comma in a
    'City, Country' or multi-leg 'A to B, Country' destination string.
    Returns "" when destination has no comma at all (rare — nearly every
    destination the AI writes is "City, Country").
    """
    parts = destination.split(",")
    return parts[-1].strip() if len(parts) > 1 else ""


# Dec 24 2026 round 10 (Gerry: a Naples route's cover photo came back as a
# water lily — Unsplash tags a flower cultivar "Naples", and a bare city
# name, even combined with "beautiful"/"sunset"/"scenic", is ambiguous
# enough to match it) — require at least one of these words in a
# candidate's own alt_description/description before it's considered for
# a destination hero/gallery/cover photo. A candidate with NO description
# at all is rejected too (can't confirm it's actually a city shot), same
# as one that's clearly something else entirely.
_URBAN_SIGNAL_WORDS = (
    "building", "buildings", "architecture", "street", "streets", "city",
    "cityscape", "skyline", "rooftop", "rooftops", "bridge", "tower",
    "cathedral", "church", "plaza", "square", "harbor", "harbour", "port",
    "downtown", "urban", "town", "houses", "canal", "alley", "facade",
    "aerial", "panorama", "coastline", "waterfront", "promenade",
    "old town", "landmark", "monument", "castle", "palace", "village",
    "boat", "coast", "island", "market", "temple", "mosque",
)


def _looks_urban(candidate: dict) -> bool:
    text = " ".join(filter(None, [
        candidate.get("alt_description") or "",
        candidate.get("description") or "",
    ])).lower()
    if not text:
        return False
    return any(word in text for word in _URBAN_SIGNAL_WORDS)


def _unsplash_query_terms(destination: str) -> tuple[list[str], list[str]]:
    """
    Returns (primary_queries, fallback_queries) for a destination's hero/
    gallery/cover photo search — every query now embeds the disambiguated
    "{city}, {country} city" pattern (Gerry's round-10 fix) as its base,
    varied with a travel-photo descriptor for gallery diversity, instead
    of a bare city name that can collide with an unrelated same-named
    thing on Unsplash (a flower cultivar, a person, etc.).
    """
    city = destination_search_city(destination)
    country = _destination_country(destination)
    base = f"{city}, {country} city" if country else f"{city} city"
    primary = [
        f"{base} aerial view",
        f"{base} skyline",
        f"{base} street",
        f"{base} landmark",
        f"{base} architecture",
    ]
    fallback = [base, f"{base} travel"]
    return primary, fallback


def _get_destination_gallery_unsplash(destination: str, count: int = 5) -> list[dict]:
    """
    Returns up to `count` curated, high-resolution travel photo entries for
    a destination from Unsplash, each as {"url": ..., "likes": ...}. Uses
    several distinct queries (rather than one broad query) so the gallery
    shows varied shots instead of several near-duplicate frames from the
    same photo session. Falls back to an empty list if no key is
    configured or all requests fail.

    Cached by (destination, count) — see database.get_destination_gallery_cache.
    Real bug this fixes: called fresh on EVERY /trip/build with no caching
    at all, burning 2-5+ Unsplash queries each time against a free-tier
    50-requests/hour cap shared with every other Unsplash call in the app —
    several Build Your Own Trip previews for popular destinations in the
    same hour could exhaust it, silently starving whichever photo fetch
    ran later in that same request (see get_car_rental_photo_unsplash).
    A destination's gallery doesn't change traveler-to-traveler, so this is
    safe to share across everyone building a trip to the same place.
    """
    cached = database.get_destination_gallery_cache(destination, count)
    if cached is not None:
        for p in cached:
            p["attribution"] = UnsplashAttribution(**p["attribution"]) if p.get("attribution") else None
        return cached

    if not UNSPLASH_ACCESS_KEY:
        print("[Unsplash] No API key — skipping destination gallery")
        return []

    # Dec 24 2026 round 10 (Gerry: Naples' cover photo came back as a
    # water lily) — every query now embeds "{city}, {country} city" as its
    # base (see _unsplash_query_terms), disambiguating a bare city name
    # that can otherwise collide with an unrelated same-named thing on
    # Unsplash (a flower cultivar, a person, etc.), and each candidate
    # must also pass _looks_urban below before it's even considered.
    queries, fallback_queries = _unsplash_query_terms(destination)

    # Overlapping queries (e.g. "Cairo aerial view" and "Cairo landmark")
    # very often surface the exact same handful of iconic photos as each
    # other's top result — deduping on URL alone let 3 near-identical
    # skyline shots into the same gallery. Tracking used photo IDs *across
    # every query* and falling through to the next-best candidate within
    # a query (instead of giving up on that query) fixes it properly.
    #
    # IMPORTANT: always sample at least 2 distinct queries and pool their
    # candidates together before picking the best `count`, even when
    # count=1. Stopping the loop the moment len(photos) >= count meant
    # count=1 (set to conserve Unsplash quota) searched ONLY the first
    # query term ("aerial view") and kept whatever came back — no chance
    # to compare against "scenic", "landmark", etc. That's what was
    # producing consistently mediocre hero photos, not a lack of good
    # photos on Unsplash. Comparing across a small pool first, then
    # keeping only the top `count`, costs one extra API call but fixes
    # the actual quality regression.
    sample_query_count = max(2, count)
    used_ids: set[str] = set()
    candidate_pool: list[dict] = []
    queries_to_try = (queries + fallback_queries)[:sample_query_count]
    for query in queries_to_try:
        for c in _unsplash_candidates(query):
            if not _looks_urban(c):
                continue
            cid = c.get("id")
            url = c.get("urls", {}).get("full")
            if not url or cid in used_ids:
                continue
            used_ids.add(cid)
            candidate_pool.append({
                "url": url,
                "likes": c.get("likes", 0),
                "attribution": _attribution_from_candidate(c),
                "_raw": c,
            })

    candidate_pool.sort(key=lambda p: p["likes"], reverse=True)
    photos = candidate_pool[:count]
    for p in photos:
        _trigger_unsplash_download(p.pop("_raw"))

    # If the small sample somehow didn't fill `count` (rare — an obscure
    # destination with thin Unsplash coverage), top up from the remaining
    # fallback queries before giving up.
    if len(photos) < count:
        for query in (queries + fallback_queries)[sample_query_count:]:
            if len(photos) >= count:
                break
            for c in sorted(_unsplash_candidates(query), key=lambda r: r.get("likes", 0), reverse=True):
                if not _looks_urban(c):
                    continue
                cid = c.get("id")
                url = c.get("urls", {}).get("full")
                if not url or cid in used_ids:
                    continue
                used_ids.add(cid)
                _trigger_unsplash_download(c)
                photos.append({"url": url, "likes": c.get("likes", 0), "attribution": _attribution_from_candidate(c)})
                break

    if not photos:
        # Last resort: Unsplash returned nothing at all — either a
        # transient rate-limit/network failure, or a genuinely thin
        # Unsplash library for this destination. Confirmed live: a fresh
        # New York build came back with a fully empty gallery this way,
        # leaving the route with no hero photo and the homepage's
        # "Hotels in X" banner with no photo either (it reuses this same
        # gallery). A destination should never end up completely
        # photo-less, so fall back to a Google Places Text Search for the
        # destination itself — the same photo source already proven
        # reliable for hotels/stops elsewhere in this file. Tried
        # Wikipedia's and Wikivoyage's REST summary APIs here first
        # (free, no key) but both frequently returned a flag, a map, or
        # an unrelated building instead of a real destination photo for
        # exactly the big, well-known places most likely to be searched
        # (confirmed live: "Norway" → the Norwegian flag icon, "New York
        # City" → a district map graphic) — worse than showing nothing.
        if PLACES_API_KEY:
            fallback_candidates = _search_places(destination, max_results=1)
            fallback_url = photo_url_from_places_photos(fallback_candidates[0].get("photos", [])) if fallback_candidates else ""
            if fallback_url:
                photos = [{"url": fallback_url, "likes": 0, "attribution": None}]
                print(f"[Unsplash] Gallery for '{destination}': 0 Unsplash photos — used a Google Places fallback instead")

    print(f"[Unsplash] Gallery for '{destination}': {len(photos)} photos (sampled {len(queries_to_try)} queries, {len(candidate_pool)} candidates)")
    serializable = [
        {"url": p["url"], "likes": p["likes"], "attribution": p["attribution"].model_dump() if p["attribution"] else None}
        for p in photos
    ]
    # Short TTL when nothing came back — same reasoning as
    # get_car_rental_photo_unsplash's cache: an empty result here could be
    # a genuine "no good photos" OR a transient rate-limit/network failure,
    # and a normal 30-day TTL would lock in the latter as if it were the
    # former.
    database.save_destination_gallery_cache(destination, count, serializable, ttl_days=30 if photos else 0.25)
    return photos


def get_cover_photo_candidates(destination: str, count: int = 6) -> list[dict]:
    """
    Dec 24 2026 round 10 (Gerry: the admin panel's new "Change cover
    photo" button) — fresh, UNCACHED set of up to `count` urban Unsplash
    candidates for one destination, for a human to pick from. Same
    disambiguated query pattern and _looks_urban filter
    _get_destination_gallery_unsplash uses for the automatic hero/gallery
    pick, just returned as full candidates (url + attribution +
    download_location) instead of auto-selected by likes alone — picking
    is Gerry's call here, not the algorithm's.

    Deliberately NOT cached (unlike the gallery above): this is a rare,
    admin-only, interactive action — she may click it again to see a
    different offering, and should see what Unsplash has RIGHT NOW, not a
    30-day-old cached set.

    Deliberately does NOT fire Unsplash's required "download" tracking
    ping here — that only fires once a candidate is actually CHOSEN (see
    main.py's /admin/set-cover-photo, which receives the picked
    candidate's own download_location back from the frontend) — showing 6
    thumbnails to pick from is a search results view, not "using" any one
    of them yet.
    """
    if not UNSPLASH_ACCESS_KEY:
        return []
    primary, fallback = _unsplash_query_terms(destination)
    used_ids: set[str] = set()
    pool: list[dict] = []
    for query in primary + fallback:
        for c in _unsplash_candidates(query, per_page=8):
            if not _looks_urban(c):
                continue
            cid = c.get("id")
            url = c.get("urls", {}).get("full")
            if not url or cid in used_ids:
                continue
            used_ids.add(cid)
            pool.append({
                "url": url,
                "likes": c.get("likes", 0),
                "attribution": _attribution_from_candidate(c),
                "download_location": (c.get("links") or {}).get("download_location", ""),
            })
        if len(pool) >= count * 2:
            break
    pool.sort(key=lambda p: p["likes"], reverse=True)
    chosen = pool[:count]
    print(f"[Unsplash] Cover photo candidates for '{destination}': {len(chosen)} (sampled {len(pool)} urban candidates)")
    return [
        {
            "url": p["url"],
            "attribution": p["attribution"].model_dump() if p["attribution"] else None,
            "download_location": p["download_location"],
        }
        for p in chosen
    ]


_WIKIPEDIA_REST_TIMEOUT = 4
_WIKIPEDIA_OPENSEARCH_URL = "https://en.wikipedia.org/w/api.php"
_WIKIPEDIA_SUMMARY_URL_TMPL = "https://en.wikipedia.org/api/rest_v1/page/summary/{title}"


def wikipedia_photo_for_place(name: str, city: str = "") -> tuple[str, str]:
    """
    Free, no-key photo fallback for one named Build Your Own Trip
    candidate (a specific attraction/restaurant, e.g. "Forbidden City") —
    NOT the same use case as the Wikipedia/Wikivoyage attempt abandoned
    above in _get_destination_gallery_unsplash: that one was for a whole
    COUNTRY/CITY destination photo and failed because Wikipedia's own
    article for a broad place name is often a flag or a district map, not
    a photo. A specific named landmark/restaurant is a meaningfully
    different, much narrower lookup and should hit its own dedicated
    article far more often — but this hasn't been live-verified (this
    function's network calls couldn't be tested from the sandbox this was
    written in), so watch the hit rate after this ships and roll back to
    icon-only if it disappoints.

    Dec 2026 fix (Gerry, live test: Temple of Heaven got no Wikipedia
    photo on a China trip) — confirmed live against the real Wikipedia
    API: opensearch is stricter about title matching than expected.
    Appending ANY extra word — even the CORRECT city — can push a
    well-known, uniquely-named landmark's search off its own article
    entirely ("Yu Garden Shanghai" returns NOTHING; bare "Yu Garden"
    resolves perfectly). And the ORIGINAL bug here was worse still: this
    function used to always get the traveler's typed destination as
    `city` ("China" — a whole country, not a specific city), which is
    actively wrong far more often than it helps ("Temple of Heaven
    China" also returns nothing; "Temple of Heaven Beijing" works).

    So: try the bare NAME first — true for the large majority of named
    attractions/restaurants, which already have clean, unique Wikipedia
    titles close to their real name — and only fall back to appending
    `city` as a SECOND attempt if that finds nothing at all, to still
    help a genuinely generic name (e.g. "Central Park") land on the
    right one. (1) MediaWiki's opensearch API resolves a query to the
    single best-matching article title; (2) the REST summary API for
    that resolved title gives a thumbnail + the page's own URL (for the
    required Wikimedia photo credit).

    Returns (photo_url, wikipedia_page_url), both "" on ANY failure,
    disambiguation page, or missing thumbnail — same never-raises
    contract as every other photo helper in this file. Called once per
    candidate at curation time (not per page view) and cached alongside
    everything else in trip_candidates_cache, so a miss or a slow response
    here costs nothing more than this one search.
    """
    if not name:
        return "", ""
    try:
        queries = [name]
        if city and city.strip().lower() != name.strip().lower():
            queries.append(f"{name} {city}".strip())
        title = ""
        for query in queries:
            title = _wikipedia_opensearch_title(query)
            if title:
                break
        if not title:
            return "", ""

        resp = requests.get(
            _WIKIPEDIA_SUMMARY_URL_TMPL.format(title=urllib.parse.quote(title.replace(" ", "_"))),
            timeout=_WIKIPEDIA_REST_TIMEOUT,
            headers={"User-Agent": "GetWay/1.0 (gogetway.com)"},
        )
        if resp.status_code != 200:
            return "", ""
        data = resp.json()
        if data.get("type") == "disambiguation":
            return "", ""
        thumbnail_url = (data.get("thumbnail") or {}).get("source", "")
        page_url = (data.get("content_urls") or {}).get("desktop", {}).get("page", "")
        if not thumbnail_url or not page_url:
            return "", ""
        return thumbnail_url, page_url
    except Exception as e:
        print(f"[Wikipedia] Photo lookup failed for '{name}' (non-fatal, falls back to icon): {type(e).__name__}: {e}")
        return "", ""


def _wikipedia_opensearch_title(query: str) -> str:
    """
    Single opensearch call -> the best-matching article title, or "" on
    no match/any failure. Split out of wikipedia_photo_for_place so that
    function can try more than one query (bare name, then name+city).
    """
    resp = requests.get(
        _WIKIPEDIA_OPENSEARCH_URL,
        params={"action": "opensearch", "search": query, "limit": 1, "namespace": 0, "format": "json"},
        timeout=_WIKIPEDIA_REST_TIMEOUT,
        headers={"User-Agent": "GetWay/1.0 (gogetway.com)"},
    )
    if resp.status_code != 200:
        return ""
    result = resp.json()
    titles = result[1] if len(result) > 1 else []
    return titles[0] if titles else ""


def get_car_rental_photo_unsplash(destination: str) -> tuple[str, UnsplashAttribution | None]:
    """
    One themed photo (a car/road scene actually IN the destination, not a
    generic stock car) for the "Rent a car in {city}" banner — same
    Unsplash-search-and-attribute pattern as _get_destination_gallery_unsplash,
    just with driving-specific query terms instead of generic travel ones.
    Real bug this fixes: models.Itinerary never had a car_rental_photo_url
    field at all, so that banner's <img> always had an empty src and fell
    straight to the plain icon+gradient placeholder — every single time,
    for every trip, regardless of destination. Returns ("", None) if
    nothing usable is found (no key configured, or all queries came up
    empty) — the frontend's existing icon+gradient fallback still applies.

    Cached by destination — see database.get/save_car_rental_photo_cache.
    This is the LAST Unsplash fetch in /trip/build's sequence (after the
    hero/gallery fetch above, which alone can burn 2-5+ queries), so
    without caching it's also the first one starved whenever a burst of
    Build Your Own Trip previews pushes the free-tier 50-requests/hour cap
    — confirmed live: a Norway build got a real hero/gallery photo but an
    empty car_rental_photo_url.
    """
    cached = database.get_car_rental_photo_cache(destination)
    if cached is not None:
        attribution = UnsplashAttribution(**cached["attribution"]) if cached.get("attribution") else None
        return cached["url"], attribution

    city = destination_search_city(destination)
    queries = [f"{city} scenic road drive", f"{city} road trip", f"{city} countryside road"]
    for query in queries:
        candidates = sorted(_unsplash_candidates(query, per_page=6), key=lambda r: r.get("likes", 0), reverse=True)
        if candidates:
            best = candidates[0]
            url = best.get("urls", {}).get("full", "")
            if url:
                _trigger_unsplash_download(best)
                attribution = _attribution_from_candidate(best)
                database.save_car_rental_photo_cache(destination, url, attribution.model_dump())
                return url, attribution
    print(f"[Unsplash] No car rental photo found for '{destination}'")
    # Short TTL for a "nothing found" result — _unsplash_candidates returns
    # [] both for a genuine no-match AND for a transient failure (rate
    # limit, network error, timeout), so a normal 30-day TTL risks locking
    # in a rate-limit blip as if it were a permanent "no good photo exists"
    # — the exact bug this caching was added to fix. A few hours is enough
    # to stop a retry storm without outliving the rate-limit window.
    database.save_car_rental_photo_cache(destination, "", None, ttl_days=0.25)
    return "", None


# Google Places is now tried first for every specific-name stop regardless
# of category — it has real photos of the actual entity (crowd-sourced from
# Google Maps), whereas Unsplash is keyword-matched stock photography that
# can return something merely thematically similar rather than the actual
# restaurant/beach/landmark. Unsplash-by-name is only the fallback when
# Places has no listing/photo for that specific place.

# Rough Unsplash query term per category — used as a fallback photo when a
# stop's name isn't a real, searchable place (see enrich_itinerary_with_photos).
_CATEGORY_PHOTO_TERMS = {
    "hotel": "hotel room interior",
    "food": "cafe restaurant food",
    "sight": "landmark",
    "activity": "adventure activity",
    "beach": "tropical beach",
    "village": "village street",
}


def enrich_itinerary_with_photos(itinerary) -> None:
    """
    Mutates the itinerary in-place:
      - gallery_photo_urls / hero_photo_url: Unsplash (curated destination shots)
      - each stop's photo_url: Google Places first for ANY specific-name
        stop (real photo of the actual entity, any category); Unsplash
        search-by-name as fallback when Places has no listing/photo for
        that specific place; a category-matched Unsplash photo as the
        final fallback when the AI couldn't confirm a specific name at all
        (`is_specific_name=False`).
    """
    # Destination gallery from Unsplash — the *best-liked* photo doubles as
    # the hero, not just whichever of the 5 queries happened to run first
    # (that previously meant "aerial view" always won the hero slot even
    # when "sunset" or "landmark" returned a much more striking photo).
    # count=5, not 1: the route page's "getting to know [destination]"
    # intro section shows a swipeable photo gallery. Safe to raise now
    # (this used to be kept at 1 to conserve Unsplash's free-tier quota)
    # because this function is cached by (destination, count) — see
    # database.get/save_destination_gallery_cache.
    gallery = _get_destination_gallery_unsplash(itinerary.destination, count=5)
    itinerary.gallery_photo_urls = [p["url"] for p in gallery]
    itinerary.gallery_attributions = [p["attribution"] for p in gallery]
    hero = max(gallery, key=lambda p: p["likes"]) if gallery else None
    itinerary.hero_photo_url = hero["url"] if hero else ""
    itinerary.hero_attribution = hero["attribution"] if hero else None
    print(f"[Photos] Hero: {itinerary.destination} → {bool(itinerary.hero_photo_url)}")

    # Single primary city (e.g. "Cairo" from "Cairo & Luxor") — same
    # derivation used for the gallery above (destination_search_city).
    # Deliberately not the full multi-city string: appending "Cairo &
    # Luxor" to every stop's search query would bias a Luxor stop's
    # photo/Maps search toward Cairo just because it shares the trip. For
    # a multi-leg route (" to " or "(" in the destination), falls back to
    # the country name instead of a garbled city fragment — see that
    # function's docstring. The AI usually already writes the correct
    # city into stop.name itself (e.g. "Egyptian Museum, Cairo") — the
    # fallback below only kicks in when it didn't.
    city = destination_search_city(itinerary.destination)

    # Task 13 (visa-by-country) + Nov 2026 wrong-branch fix: ONE Places
    # lookup for the WHOLE itinerary (not per stop) backs both the country
    # (as before — see _country_from_place) AND a destination-level
    # anchor point, reused for every stop below so a same-named place in
    # the wrong part of town/region doesn't get silently picked over the
    # real one (see _pick_closest_match). Calling resolve_destination_place
    # directly here, instead of through resolve_destination_country, is
    # what keeps this to the same single Places call as before — a second
    # call for the anchor alone would have doubled this function's cost.
    _dest_place = resolve_destination_place(itinerary.destination)
    country = _country_from_place(_dest_place)
    itinerary.destination_country = country["name"]
    itinerary.destination_country_code = country["code"]
    destination_anchor = _location_from_place(_dest_place) if _dest_place else None

    used_ids: set[str] = set()  # avoid repeating a photo across stop cards

    def _best_fresh_unsplash(query: str) -> tuple[str, dict | None]:
        return best_fresh_unsplash_photo(query, used_ids)

    for day in itinerary.days:
        # Nov 2026 fix (Gerry's Phase A bug report, item 3): a single
        # whole-itinerary anchor (destination_anchor above) is too coarse
        # for a real multi-city route — e.g. Hawaii's Oahu + Maui, or
        # Mexico City → Cancún — where one day's stops cluster around a
        # DIFFERENT sub-destination than another day's. Below is a 2-pass
        # per-day re-anchoring: pass 1 does a provisional Places pick for
        # each of today's stops against the whole-trip anchor (same as
        # before) purely to find out roughly where today's OWN stops are;
        # pass 2 recomputes the pick against TODAY's own cluster center
        # instead, so a same-day cluster of stops outvotes the whole-trip
        # anchor when they disagree. No extra Places cost: pass 2 re-ranks
        # the SAME candidate list pass 1 already fetched (see
        # _search_candidates_for_query/_resolve_candidates's docstrings),
        # it never searches again.
        day_entries = []  # (stop, candidates, query_core, name_query, is_specific)
        for stop in day.stops:
            is_specific = getattr(stop, "is_specific_name", True)
            name_query = stop.name if city.lower() in stop.name.lower() else f"{stop.name}, {city}"
            # Dec 21 2026 fix (Gerry): when the AI actually read a name off
            # the screen (a Maps card, an on-screen caption/sign) — see
            # models.Stop.on_screen_name — that verbatim text is a far more
            # reliable PLACES SEARCH term than the AI's own (sometimes
            # imprecise) reading of the name: "Mary - Microforno e
            # Gelateria" visible on screen got written up as "Mary Micro
            # Bar", and the vaguer name led Places to the wrong branch.
            # search_query drives the actual Places lookup below;
            # name_query (unchanged) still drives logging and the
            # Unsplash/category fallbacks further down, and stop.name
            # itself — what the traveler sees — is untouched either way.
            on_screen_name = (getattr(stop, "on_screen_name", "") or "").strip()
            if on_screen_name:
                search_query = on_screen_name if city.lower() in on_screen_name.lower() else f"{on_screen_name}, {city}"
            else:
                search_query = name_query

            # Nov 2026 (task 14): a generic activity description ("Snorkelling
            # with sea turtles, Oahu", "ATV Ride Experience, Ubud") was never
            # going to match a Places business listing — is_specific already
            # being False means the block below correctly skips the Places
            # call, but place_type stayed blank forever since nothing else
            # set it. "Activity" here is a plain hardcoded label, not a
            # Places fact — the small stop-facts line has something to show
            # instead of nothing, same label CAT_CONFIG already uses for the
            # category badge above it. The GetYourGuide booking button
            # (frontend, category === 'activity') doesn't depend on this.
            if stop.category == "activity" and not is_specific:
                stop.place_type = "Activity"

            # Reuse a photo/address/facts already saved from a PREVIOUS
            # route for this exact city+stop name (e.g. the Colosseum
            # showing up again in a second Rome route) — skips the
            # Places/Unsplash lookup entirely, which both saves the API
            # call and means Gerry's earlier manual fix for this stop
            # carries over automatically instead of needing to be redone
            # every time.
            cached = database.get_cached_stop(city, stop.name)
            if cached:
                stop.photo_url = cached["photo_url"]
                if cached.get("maps_url_override"):
                    stop.maps_url_override = cached["maps_url_override"]
                if cached.get("lat") is not None and cached.get("lng") is not None:
                    stop.lat = cached["lat"]
                    stop.lng = cached["lng"]
                # Task 8 facts (place_type/address/area_label/opening hours/
                # rating/price_level), plus task 13's is_free — empty
                # strings/lists/zeros/False on rows saved before each
                # existed, which is fine: the frontend
                # already treats an empty fact as "don't show this field".
                stop.place_type = cached.get("place_type", "") or ""
                stop.address = cached.get("address", "") or ""
                stop.area_label = cached.get("area_label", "") or ""
                stop.opening_hours_weekly = cached.get("opening_hours_weekly") or []
                stop.rating = cached.get("rating", 0.0) or 0.0
                stop.user_rating_count = cached.get("user_rating_count", 0) or 0
                stop.price_level = cached.get("price_level", "") or ""
                stop.is_free = cached.get("is_free", False) or False  # task 13: False
                                                                        # on rows saved
                                                                        # before this existed
                stop.is_likely_paid = cached.get("is_likely_paid", False) or False
                print(f"[Cache] Reused saved photo for '{stop.name}' in {city}")
                continue

            # Unconfirmed HOTEL stops get one extra chance before falling
            # back to generic photos: the AI's own description (e.g.
            # "Beachfront resort hotel, Cala Sant Vicenç area") is often
            # specific enough for Places to surface an actual, real,
            # bookable hotel that matches the style/area — even though it's
            # not confirmed as the exact one shown in the video. When that
            # happens, upgrade the stop to that real hotel: real name, real
            # photo, and real booking links (previously there was no way to
            # "Book this hotel" at all here, since the AI's own description
            # isn't a real bookable entity — only a generic search was
            # possible). is_specific_name stays False so the frontend still
            # shows the "similar match, not confirmed" disclaimer — this is
            # a real place, just not confirmed as THE place from the clip.
            if stop.category == "hotel" and not is_specific and PLACES_API_KEY:
                hotel_candidates = _search_places(name_query, max_results=1)
                if hotel_candidates:
                    real_name = hotel_candidates[0].get("displayName", {}).get("text", "").strip()
                    photos = hotel_candidates[0].get("photos", [])
                    if real_name and photos:
                        print(f"[Places] Upgraded unconfirmed hotel '{stop.name}' → real match '{real_name}'")
                        stop.name = real_name
                        stop.similar_hotel_is_real = True
                        stop.photo_url, location, facts = _get_place_photo_location_and_facts(f"{real_name}, {city}")
                        if location:
                            stop.lat, stop.lng = location
                        stop.place_type = facts["place_type"]
                        stop.address = facts["address"]
                        stop.area_label = facts["area_label"]
                        stop.opening_hours_weekly = facts["opening_hours_weekly"]
                        stop.rating = facts["rating"]
                        stop.user_rating_count = facts["user_rating_count"]
                        stop.price_level = facts["price_level"]
                        stop.is_free = facts["is_free"]
                        stop.is_likely_paid = facts["is_likely_paid"]
                        booking_query = f"{real_name}, {city}"
                        # Task 7: same dated-search rule as every other
                        # Booking/Expedia link in the app — see
                        # ai_analyzer._hotel_checkin_checkout.
                        checkin, checkout = _hotel_checkin_checkout(getattr(itinerary, "duration", ""))
                        stop.booking_url = _booking_affiliate_url(booking_query, checkin, checkout)
                        stop.expedia_url = _expedia_affiliate_url(booking_query, checkin, checkout)

            if is_specific and PLACES_API_KEY:
                # Don't double up the city if the AI already wrote it into
                # the name (e.g. "Nile Corniche, Cairo") — searching
                # "Nile Corniche, Cairo, Cairo & Luxor" is redundant and
                # doesn't help Places match the right place. Uses
                # search_query (on_screen_name when the AI actually read
                # one off the screen, name_query otherwise — see above).
                candidates, query_core = _search_candidates_for_query(search_query)
                # Zócalo-parenthetical retry (Nov 2026 — Mexico City): when
                # the stop's name has a parenthetical annotation like
                # "Zócalo (Plaza de la Constitución)" and the full form
                # finds no match at all, retry ONCE with the annotation
                # stripped — Google's Text Search can fail to resolve the
                # combined form even though the bare name alone matches
                # cleanly. Costs one extra Places call, only on an
                # otherwise-empty result.
                if not candidates:
                    q_core_only, _, rest = search_query.partition(",")
                    if "(" in q_core_only:
                        stripped_core = _strip_parenthetical(q_core_only)
                        if stripped_core and stripped_core != q_core_only:
                            retry_query = f"{stripped_core},{rest}" if rest else stripped_core
                            print(f"[Places] No match for '{search_query}' — retrying without parenthetical as '{retry_query}'")
                            candidates, query_core = _search_candidates_for_query(retry_query)
                day_entries.append((stop, candidates, query_core, name_query, is_specific))
            else:
                day_entries.append((stop, [], "", name_query, is_specific))

        # Pass 1 — provisional pick per stop against the whole-trip anchor,
        # purely to find out where TODAY's stops roughly are.
        provisional_locations = []
        for _stop, candidates, query_core, _name_query, _is_specific in day_entries:
            if candidates:
                provisional_place = _pick_closest_match(candidates, query_core, destination_anchor)
                provisional_locations.append(_location_from_place(provisional_place) if provisional_place else None)
            else:
                provisional_locations.append(None)

        # Falls back to the whole-trip anchor when today has fewer than 2
        # resolved stops to cluster (nothing meaningfully "local" to prefer
        # over the trip-wide anchor yet).
        day_anchor = _cluster_center(provisional_locations) or destination_anchor
        if day_anchor != destination_anchor:
            print(f"[Places] Day {day.day}: using this day's own anchor {day_anchor} instead of the whole-trip anchor")

        # Pass 2 — final pick against TODAY's own anchor, committed to each stop.
        stops_to_drop: set[int] = set()
        for stop, candidates, query_core, name_query, is_specific in day_entries:
            if candidates:
                stop.photo_url, location, facts = _resolve_candidates(candidates, query_core, day_anchor)  # Places photo — no Unsplash attribution needed
                # Dec 23 2026 (Gerry, uncertain-match flagging) — tracks
                # whichever (candidates, query_core, anchor) triple ends up
                # actually winning below, including the distance retry a
                # few lines down, so the post-hoc _is_uncertain_match check
                # at the bottom of this block re-picks against the SAME
                # data that produced stop.lat/lng, not pass 2's first try.
                winning_candidates, winning_core, winning_anchor = candidates, query_core, day_anchor

                # Dec 21 2026 fix (Gerry: "Mary Micro Bar, Monti" resolved
                # 156km away in Umbertide) — day_anchor above only PICKS
                # among several candidates, it never REJECTS the one
                # answer Places gave back when there's only one (or when
                # every candidate happens to be far). Checked against
                # destination_anchor specifically, NOT day_anchor:
                # day_anchor is itself built (pass 1, above) from a
                # provisional pick that can be this exact same wrong-city
                # match — e.g. a day with only one stop, which resolves
                # far away, makes day_anchor THE far location, silently
                # defeating any check against it. The whole-trip anchor is
                # Gerry's own "градa на маршрута" (the route's city) and
                # doesn't share that failure mode.
                if location and destination_anchor and not _stop_location_is_plausible(location, destination_anchor):
                    retried_ok = False
                    # Dec 22 2026 fix (Gerry): retry once with the plain
                    # "name + city" query before dropping. Only meaningful
                    # when the first attempt used on_screen_name instead
                    # of name_query (see search_query above) — otherwise
                    # this retry would just repeat the exact same query
                    # and get the exact same answer, so it's skipped.
                    if search_query != name_query:
                        retry_candidates, retry_core = _search_candidates_for_query(name_query)
                        if retry_candidates:
                            retry_photo, retry_location, retry_facts = _resolve_candidates(retry_candidates, retry_core, destination_anchor)
                            if retry_location and _stop_location_is_plausible(retry_location, destination_anchor):
                                stop.photo_url, location, facts = retry_photo, retry_location, retry_facts
                                winning_candidates, winning_core, winning_anchor = retry_candidates, retry_core, destination_anchor
                                retried_ok = True
                                print(f"[Places] '{search_query}' was too far — retried with '{name_query}' → now within range")
                    if not retried_ok:
                        print(f"[Places] Dropping stop '{stop.name}' — resolved match is too far from the destination ({_haversine_km(destination_anchor, location):.0f}km)")
                        stops_to_drop.add(id(stop))
                        stop.photo_url = ""
                        location = None
                        facts = _empty_facts()
                        winning_candidates = []  # dropped — nothing to flag as uncertain either

                if location is None and not any(facts.values()):
                    print(f"[Places] No confident name match for '{name_query}' — skipping photo rather than risk a wrong one")
                if location:
                    stop.lat, stop.lng = location

                # Dec 23 2026 (Gerry: "mark a fallback-resolved stop as
                # uncertain") — re-picks against whichever candidate set
                # actually won above (free, no extra Places call) and
                # flags it when that pick never plausibly name-matched in
                # the first place — see _search_candidates_for_query's
                # raw-fallback and _is_uncertain_match's docstrings.
                if winning_candidates:
                    picked_place = _pick_closest_match(winning_candidates, winning_core, winning_anchor)
                    stop.match_uncertain = _is_uncertain_match(picked_place, winning_core, city=city)
                    if stop.match_uncertain:
                        stop.matched_google_name = (picked_place.get("displayName", {}) or {}).get("text", "") if picked_place else ""
                        print(f"[Places] '{winning_core}' — uncertain match, Google returned '{stop.matched_google_name}' (flagged for admin review)")
                # Task 8: facts (place_type/address/area_label/opening
                # hours/rating/price_level), plus task 13's is_free, come
                # ONLY from Places, never from the AI — see
                # _facts_from_place. Left at their Stop-default empty
                # values when Places had no confident match (facts is
                # _empty_facts() in that case).
                stop.place_type = facts["place_type"]
                stop.address = facts["address"]
                stop.area_label = facts["area_label"]
                stop.opening_hours_weekly = facts["opening_hours_weekly"]
                stop.rating = facts["rating"]
                stop.user_rating_count = facts["user_rating_count"]
                stop.price_level = facts["price_level"]
                stop.is_free = facts["is_free"]
                stop.is_likely_paid = facts["is_likely_paid"]
                print(f"[Places] Stop: {name_query} → photo={bool(stop.photo_url)} coords={bool(location)}")

            if not stop.photo_url and is_specific:
                # Places had no listing/photo for this specific place (or no
                # API key configured) — fall back to an Unsplash search BY
                # NAME. This is a weaker match than Places (Unsplash is
                # keyword-matched stock photography, not a business photo
                # directory — it can return something merely thematically
                # similar rather than the actual place), so it only kicks in
                # when Places genuinely has nothing.
                stop.photo_url, stop.photo_attribution = _best_fresh_unsplash(name_query)
                print(f"[Photos] Unsplash (named) fallback for '{stop.name}' → {bool(stop.photo_url)}")

            if stop.photo_url:
                continue

            # Either the AI flagged this as a generic/invented name, there's
            # no API key configured, or the attempt above found nothing.
            # Even when a stop isn't a specific bookable place, its own
            # name is usually a much better photo search term than a
            # generic category label — "ATV / Quad Bike Rental, Santorini"
            # should find ATV photos, not just generic island scenery.
            # Only fall back to the category term if that search comes up
            # empty (e.g. the name is too much of a sentence to match).
            stop.photo_is_fallback = True  # reaching this point always means
                                             # no confident name-match photo —
                                             # flagged for the admin panel.
            stop.photo_url, stop.photo_attribution = _best_fresh_unsplash(name_query)
            if not stop.photo_url:
                term = _CATEGORY_PHOTO_TERMS.get(stop.category, "travel")
                stop.photo_url, stop.photo_attribution = _best_fresh_unsplash(f"{city} {term}".strip())
            print(f"[Photos] Fallback for '{stop.name}' → {bool(stop.photo_url)}")

        # Dec 21 2026 fix (Gerry): drop any stop flagged above as resolving
        # to the wrong place (too far from today's anchor, or the wrong
        # neighbourhood, with no better candidate found even after the
        # neighbourhood-scoped retry) — "по-добре без спирката, отколкото
        # с грешна" (better no stop than a wrong one). Filtered by
        # identity, not equality, since Stop has no natural unique key.
        if stops_to_drop:
            day.stops = [s for s in day.stops if id(s) not in stops_to_drop]


_MAX_STOP_DISTANCE_STRICT_KM = 30.0  # Gerry's Dec 21 2026 tightened threshold
                                       # for THIS geo-sanity check specifically
                                       # — deliberately separate from
                                       # _MAX_STOP_DISTANCE_FROM_ANCHOR_KM
                                       # above (60km, used only to RANK
                                       # candidates, never to reject one),
                                       # so this stricter reject behavior
                                       # stays scoped to fresh video-route
                                       # generation (enrich_itinerary_with_
                                       # photos) and doesn't change BYOT/
                                       # hotel-search/backfill behavior
                                       # elsewhere. Distance-only (Dec 21
                                       # 2026, same day): an earlier version
                                       # of this also checked the stop's
                                       # neighbourhood against a creator-
                                       # named hint — reverted same day,
                                       # see models.Stop.on_screen_name's
                                       # docstring for why.


def _stop_location_is_plausible(location: tuple[float, float], anchor: tuple[float, float]) -> bool:
    """
    Dec 21 2026 fix (Gerry: "Mary Micro Bar, Monti" resolved 156km away in
    Umbertide) — the actual geo-sanity check applied to a stop's resolved
    Places match, on top of (not instead of) _pick_closest_match's
    existing "prefer the closest candidate" logic: rejects a match that's
    too far from the destination (_MAX_STOP_DISTANCE_STRICT_KM — tighter
    than _MAX_STOP_DISTANCE_FROM_ANCHOR_KM, which only ranks candidates
    and never rejects one).
    """
    return _haversine_km(anchor, location) <= _MAX_STOP_DISTANCE_STRICT_KM


def backfill_destination_country(itinerary) -> bool:
    """
    Task 13 backfill: sets destination_country/destination_country_code on
    a route generated before task 13 existed — one Places call for the
    WHOLE route (not per stop, unlike backfill_stop_facts below), so this
    is the function main.py's /admin/backfill-destination-country calls.
    Returns True if a country was found (False left the fields as they
    were — "" on an old route, same as always).
    """
    country = resolve_destination_country(itinerary.destination)
    if not country["code"]:
        return False
    itinerary.destination_country = country["name"]
    itinerary.destination_country_code = country["code"]
    return True


def backfill_stop_facts(itinerary) -> int:
    """
    Task 8 backfill (Nov 2026): force-refreshes every stop's Places facts
    (place_type/address/area_label/opening_hours_weekly/rating/price_level,
    plus task 13's is_free) on a route that was generated BEFORE task 8 (or
    task 13) existed. Also the function main.py's /admin/backfill-is-free
    calls to retroactively fix is_free on routes generated before task 13,
    without touching descriptions — see that endpoint.

    Deliberately does NOT go through enrich_itinerary_with_photos' normal
    database.get_cached_stop() short-circuit. That cache is keyed by
    (city, stop name) and almost every stop on an old route already has a
    row there from its ORIGINAL generation — but that row was written
    before facts existed, so its place_type/address/etc. are all empty.
    Trusting the cache here would hit that empty row on every single stop
    and silently leave the backfill a no-op. So this always does a fresh
    Places Text Search per stop (same Pro-tier mask as _search_places —
    see _FACT_FIELDS_MASK_SUFFIX_PRO) and then writes the result back into
    the cache (upsert_stop_cache) so every OTHER route sharing this exact
    stop (e.g. the Colosseum across several Rome routes) picks up the same
    facts for free the next time IT loads, without its own Places call.

    Touches facts, and now ALWAYS lat/lng too when a fresh confident match
    has coordinates — Nov 2026 fix: this used to only fill lat/lng when
    the stop didn't already have ANY (`stop.lat is None or stop.lng is
    None`), which quietly protected a stop's OLD, possibly-wrong
    coordinates from ever being corrected by a later refresh — confirmed
    live as the cause of a real bug: "Cafe Bali" (a Bali route) had a
    correct, freshly-refreshed Bali address but kept stale coordinates
    pointing to Indiana, USA, 15,998 km away, because they were already
    non-null from an earlier bad match. refresh_places=true (the only
    caller of this function) means "trust this fresh Places data" — there
    is no separate manual lat/lng override field (unlike
    maps_url_override, which this still never touches) for this to
    clobber. Never touches photo_url either, so a photo Gerry already
    manually fixed for this stop is left alone.

    Activity-category stops with no confirmed specific name (e.g.
    "Snorkelling with sea turtles, Oahu", "ATV Ride Experience, Ubud") are
    skipped entirely — Places has nothing to match a generic activity
    description against, so every call for one of these was a guaranteed
    paid miss. place_type is set to the plain "Activity" label instead
    (matches enrich_itinerary_with_photos' new-route behavior — see
    there), and the frontend already has a working GetYourGuide button
    for this category regardless of place_type.

    Returns how many stops got at least one new fact (Places had no
    confident match for the rest, which is fine — they just keep their
    empty defaults, same as any other stop Places can't resolve).
    """
    filled = 0
    city = destination_search_city(itinerary.destination)
    # Nov 2026 wrong-branch fix (see _pick_closest_match): same one-call
    # destination anchor pattern as enrich_itinerary_with_photos, so a
    # refresh through this path also prefers the stop match nearest the
    # destination instead of Google's top-ranked same-named result.
    _dest_place = resolve_destination_place(itinerary.destination)
    destination_anchor = _location_from_place(_dest_place) if _dest_place else None
    for day in itinerary.days:
        # Nov 2026 fix (Gerry's Phase A bug report, item 3): same 2-pass
        # per-day re-anchoring as enrich_itinerary_with_photos — see that
        # function's comment above its own day loop for the full
        # explanation (Hawaii's Oahu+Maui / Mexico City→Cancún problem).
        # No extra Places cost: pass 2 re-ranks the same candidate list
        # pass 1 already fetched.
        day_entries = []  # (stop, candidates, query_core, name_query)
        for stop in day.stops:
            if stop.category == "activity" and not getattr(stop, "is_specific_name", True):
                stop.place_type = stop.place_type or "Activity"
                continue
            name_query = stop.name if city.lower() in stop.name.lower() else f"{stop.name}, {city}"
            candidates, query_core = _search_candidates_for_query(name_query)
            if not candidates:
                q_core_only, _, rest = name_query.partition(",")
                if "(" in q_core_only:
                    stripped_core = _strip_parenthetical(q_core_only)
                    if stripped_core and stripped_core != q_core_only:
                        retry_query = f"{stripped_core},{rest}" if rest else stripped_core
                        print(f"[Backfill] No match for '{name_query}' — retrying without parenthetical as '{retry_query}'")
                        candidates, query_core = _search_candidates_for_query(retry_query)
            day_entries.append((stop, candidates, query_core, name_query))

        provisional_locations = []
        for _stop, candidates, query_core, _name_query in day_entries:
            if candidates:
                provisional_place = _pick_closest_match(candidates, query_core, destination_anchor)
                provisional_locations.append(_location_from_place(provisional_place) if provisional_place else None)
            else:
                provisional_locations.append(None)
        day_anchor = _cluster_center(provisional_locations) or destination_anchor

        for stop, candidates, query_core, name_query in day_entries:
            if not candidates:
                print(f"[Backfill] No Places match for '{stop.name}' in {city}")
                continue
            photo_url, location, facts = _resolve_candidates(candidates, query_core, day_anchor)
            if not any(facts.values()):
                print(f"[Backfill] No confident Places match for '{stop.name}' in {city}")
                continue
            stop.place_type = facts["place_type"]
            stop.address = facts["address"]
            stop.area_label = facts["area_label"]
            stop.opening_hours_weekly = facts["opening_hours_weekly"]
            stop.rating = facts["rating"]
            stop.user_rating_count = facts["user_rating_count"]
            stop.price_level = facts["price_level"]
            stop.is_free = facts["is_free"]
            stop.is_likely_paid = facts["is_likely_paid"]
            if location:
                stop.lat, stop.lng = location

            # Dec 23 2026 (Gerry) — this is the AI Check's "auto-fix" path
            # (an unsupervised re-resolve, same risk class as fresh
            # generation) — flag it the same way enrich_itinerary_with_photos
            # does. Free, no extra Places call.
            picked_place = _pick_closest_match(candidates, query_core, day_anchor)
            stop.match_uncertain = _is_uncertain_match(picked_place, query_core, city=city)
            if stop.match_uncertain:
                stop.matched_google_name = (picked_place.get("displayName", {}) or {}).get("text", "") if picked_place else ""
                print(f"[Backfill] '{query_core}' — uncertain match, Google returned '{stop.matched_google_name}' (flagged for admin review)")
            database.upsert_stop_cache(
                city, stop.name, stop.photo_url or photo_url,
                maps_url_override=stop.maps_url_override or "",
                lat=stop.lat, lng=stop.lng, facts=facts,
            )
            filled += 1
    return filled


def apply_cached_stop_facts(itinerary) -> int:
    """
    Nov 2026: reads each stop's Places facts back out of stop_cache instead
    of calling the Places API — for when backfill_stop_facts() already ran
    on this route (so stop_cache is already fresh, since that function
    always writes its results there even on a dry run) and only the AI
    description needs regenerating. Costs nothing: no network call, just a
    local DB read per stop. Returns NO row (or a row with no photo_url —
    see database.get_cached_stop) for a stop stop_cache never backfilled,
    which just leaves that stop's facts as they already were — same
    behavior as backfill_stop_facts() skipping a stop Places had no match
    for, so callers can treat the two functions interchangeably.

    Does NOT touch lat/lng (those only matter for the map/distance view,
    already handled by backfill_stop_facts the first time) and does not
    write anything back — purely a read.
    """
    filled = 0
    city = destination_search_city(itinerary.destination)
    for day in itinerary.days:
        for stop in day.stops:
            cached = database.get_cached_stop(city, stop.name)
            if not cached or not any([cached["place_type"], cached["address"], cached["area_label"]]):
                continue
            stop.place_type = cached["place_type"]
            stop.address = cached["address"]
            stop.area_label = cached["area_label"]
            stop.opening_hours_weekly = cached["opening_hours_weekly"]
            stop.rating = cached["rating"]
            stop.user_rating_count = cached["user_rating_count"]
            stop.price_level = cached["price_level"]
            stop.is_free = cached.get("is_free", False) or False
            stop.is_likely_paid = cached.get("is_likely_paid", False) or False
            filled += 1
    return filled


# ── GetYourGuide live location auto-resolve (Correction 2, 2026-11-30) ─────
# Gerry's ask: for a city outside the hand-verified GYG_LOCATIONS map in
# index.html, look up its GetYourGuide location automatically through an
# OFFICIAL partner tool rather than guessing or hand-maintaining every
# possible city. GYG's own documented public widget (the same embed their
# WordPress plugin ships, used here with Gerry's real partner_id) takes a
# free-text `q=` search and, confirmed live, resolves it server-side —
# the response HTML already contains the destination's canonical
# getyourguide.com/<slug>-l<id>/ link with no JavaScript needed to read
# it. That's a different endpoint from the broken `/s/?q=` *search
# results* page (index.html's gygLocationUrl comment, and
# ai_analyzer._attach_booking_urls above) — this one is the widget's own
# server-rendered "destination" link, confirmed to come back correctly
# for a real city (q=kyoto -> kyoto-l96826) while the broken one always
# shows Sydney regardless of query.
#
# IMPORTANT caveat, also confirmed live: this search has the same kind of
# fuzzy fallback as the broken one — an unrecognized or ambiguous query
# still returns SOME popular destination rather than "no results" (e.g.
# nonsense text once fell back to Krakow; "Petra" and "Amman" each came
# back with the OTHER one's neighboring city). _gyg_slug_matches_city
# below is the guard against that: a resolution is only trusted if the
# slug text plausibly corresponds to the city that was searched for.
# Anything that fails that check is treated exactly like "not found" —
# same "hide rather than show the wrong city" rule as the static map.
#
# This can't run client-side: confirmed live that a cross-origin
# `fetch()` to widget.getyourguide.com from gogetway.com's own JS fails
# with a CORS error (the endpoint is meant to be loaded in an <iframe>,
# not read via fetch) — so it has to be this backend making the call,
# via /resolve/gyg-location in main.py, with the result cached in
# database.gyg_location_cache so the same city is never looked up twice.

import unicodedata
import urllib.parse

_GYG_WIDGET_URL = "https://widget.getyourguide.com/default/activites.frame"


def _gyg_normalize(text: str) -> str:
    """
    Lowercase, accent-stripped, punctuation-collapsed-to-hyphens form used
    for both the free-text city query and the slug comparison below —
    same normalization shape as index.html's _gygCityKey, kept in sync by
    hand since this runs server-side in a different language.
    """
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    return text.strip("-")


def _gyg_slug_matches_city(city_key: str, slug: str) -> bool:
    """
    True only if `slug` (e.g. "kyoto-l96826") plausibly resolves the
    normalized `city_key` (e.g. "mexico-city") that was searched for —
    guards against the widget's fuzzy fallback returning some unrelated
    popular destination for a query it didn't recognize (see this
    section's module comment above for confirmed live examples).
    """
    slug_name = re.sub(r"-l\d+$", "", slug or "")
    if not city_key or not slug_name:
        return False
    return city_key in slug_name or slug_name in city_key


def resolve_gyg_location(city: str) -> str | None:
    """
    Looks up `city` against GYG's official widget search (see module
    comment above), validates the match, and returns a full
    getyourguide.com URL with Gerry's partner_id attached — or None if
    nothing confidently matched. Checks database.gyg_location_cache
    first and always writes back to it (including a None result, which
    is itself a cached answer — "already looked up, no match" — not a
    miss to retry), so the live widget is only ever called once per city.
    """
    city_key = _gyg_normalize(city)
    if not city_key:
        return None

    found, cached_url = database.get_gyg_location_cache(city_key)
    if found:
        return cached_url

    url: str | None = None
    try:
        params = {
            "id": "gw-resolve",
            "partner_id": _GYG_PARTNER_ID,
            "widget": "activities",
            "number_of_items": "1",
            "locale_code": "en-US",
            "q": city,
        }
        resp = requests.get(_GYG_WIDGET_URL, params=params, timeout=6)
        if resp.ok:
            # The widget's server-rendered HTML embeds the destination's
            # canonical link as a plain <a href>, e.g.
            # https://getyourguide.com/kyoto-l96826/?partner_id=UC97KXN —
            # same simple regex approach as everywhere else in this file
            # that reads a known field out of Google's/third parties'
            # response bodies, no HTML parser needed for one fixed shape.
            m = re.search(
                r'href="https://getyourguide\.com/([a-z0-9-]+-l\d+)/\?partner_id=',
                resp.text,
            )
            if m and _gyg_slug_matches_city(city_key, m.group(1)):
                url = f"https://getyourguide.com/{m.group(1)}/?partner_id={_GYG_PARTNER_ID}"
    except requests.RequestException as e:
        print(f"[GYG resolve] '{city}' request failed: {e} — not caching, worth retrying later")
        return None  # network hiccup — don't cache a failure as a permanent "not found"

    database.save_gyg_location_cache(city_key, url)
    return url
