"""
trip_builder.py — "Build Your Own Trip" candidate curation (Phase A) and
hotel selection (Phase B).

Phase A turns a broad Google Places attraction search
(places.search_attractions_broad) into a clean, budget-appropriate
candidate list for a destination:
  1. Filter out closed places (businessStatus) — is_open()
  2. Classify each place into which budget tier(s) it fits — paid places by
     priceLevel, free places (parks/plazas/outdoor monuments) by type, and
     the most famous places (by rating x review count) always included
     regardless of tier — fits_budget()
  3. AI curation pass (Claude Haiku) over the filtered raw results — drops
     junk/duplicates, rewrites descriptions in GetWay's site tone —
     curate_candidates()

Same spirit as quality_check.py: deterministic/countable filtering stays in
plain Python (free, exact, instant); the one genuine judgment call (which
raw Places results are actually worth showing, and how to describe them)
goes to Haiku.

Phase B picks a single recommended hotel, geographically anchored to the
traveler's selected attractions:
  4. cluster_center() — centroid of the selected attractions' coordinates
  5. pick_hotel() — from places.search_hotels_near() results biased toward
     that centroid, picks the best budget-tier fit among hotels that are
     open AND 4.0+ rated — LOCKED LOGIC: "cheap" only ever changes which
     room-rate tier gets picked, never location quality or star rating.
  6. hotel_to_recommendation_dict() — shapes the chosen hotel into a
     TripHotelRecommendation-ready dict, with real Booking.com/Expedia
     affiliate links built via the SAME functions ai_analyzer.py already
     uses for video-extracted hotel stops (no new affiliate-link logic).

Phase C assembles the actual day-by-day itinerary from the traveler's
selections, in the SAME Stop/DayPlan/Itinerary shape the video-generated
routes already use:
  7. group_into_days() — one greedy nearest-neighbor path across ALL
     selected attractions (_nearest_neighbor_order), split into `days`
     contiguous chunks. A contiguous slice of an already-proximity-ordered
     path is naturally a geographic cluster, and day N+1 starts near where
     day N ended — minimizes backtracking both within a day and across the
     whole trip without a full routing-optimization solve.
  8. assemble_days() — turns those day-clusters (+ the Phase B hotel) into
     DayPlan-shaped dicts of Stop-shaped dicts.
  9. recommend_car_rental() — a SEPARATE Claude Haiku call reasoning from
     real-world knowledge of the destination itself (driving conditions,
     transit quality, parking) — deliberately NOT a geometric heuristic
     based on how spread out the selected stops are.

Deliberately does NOT touch the database — main.py owns the (city, budget[,
location]) cache read/write, same division of responsibility as
quality_check.py (this module is pure logic; main.py wires it to storage).
"""

import json
import math
import re
import statistics
from concurrent.futures import ThreadPoolExecutor

import anthropic
from places import (
    photo_url_from_places_photos, best_photo_name, best_fresh_unsplash_photo, _facts_from_place, _is_free_by_type,
    _city_label_from_components, wikipedia_photo_for_place,
)
from ai_analyzer import _booking_affiliate_url, _expedia_affiliate_url

_client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env

# Claude Haiku 4.5 standard rate, $ per million tokens — same figures used
# in quality_check.py and troll_filter.py.
_HAIKU_INPUT_PER_MTOK = 1.00
_HAIKU_OUTPUT_PER_MTOK = 5.00


def _haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Great-circle distance between two (lat, lng) points, in km. Shared
    by pick_hotel's distance sanity check (Phase B) and the day-clustering
    path-ordering (Phase C)."""
    lat1, lng1 = math.radians(a[0]), math.radians(a[1])
    lat2, lng2 = math.radians(b[0]), math.radians(b[1])
    dlat, dlng = lat2 - lat1, lng2 - lng1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlng / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))

# Places API (New) businessStatus values. Missing entirely (some results
# don't set it) is treated as open — Google's own default assumption.
_CLOSED_STATUSES = {"CLOSED_TEMPORARILY", "CLOSED_PERMANENTLY"}

# Which Places (New) priceLevel enum values are appropriate for each budget
# tier. Free places are handled separately by type (_FREE_TYPE_HINTS) —
# relying on priceLevel alone would starve every tier, since most
# attractions never set it.
_PRICE_LEVEL_BY_TIER = {
    "cheap": {"PRICE_LEVEL_FREE", "PRICE_LEVEL_INEXPENSIVE"},
    "mid": {"PRICE_LEVEL_FREE", "PRICE_LEVEL_INEXPENSIVE", "PRICE_LEVEL_MODERATE"},
    "luxury": {"PRICE_LEVEL_FREE", "PRICE_LEVEL_MODERATE", "PRICE_LEVEL_EXPENSIVE", "PRICE_LEVEL_VERY_EXPENSIVE"},
}

# A place this well-established is shown regardless of budget tier — e.g.
# the Eiffel Tower belongs on a "cheap" trip's candidate list too, even
# though it has no useful priceLevel signal either way.
_FAMOUS_MIN_RATING = 4.5
_FAMOUS_MIN_REVIEWS = 2000


def is_open(place: dict) -> bool:
    """True unless Places explicitly reports this place as closed."""
    return place.get("businessStatus", "") not in _CLOSED_STATUSES


def dedupe_places(raw_places: list[dict]) -> list[dict]:
    """
    Deduplicates a list of raw Places results — used when merging multiple
    Text Search calls (the plain attraction search + one call per
    requested activity type) before AI curation, so a place returned by
    two different searches (e.g. a famous landmark showing up in both "top
    attractions" and "historical sites") doesn't get shown twice or cost a
    second curation judgment. Prefers Places' own `id` field when present
    (the most reliable identifier); falls back to a lowercased/trimmed
    displayName match when `id` is missing. Order-preserving — first
    occurrence wins.
    """
    seen: set[str] = set()
    result: list[dict] = []
    for place in raw_places:
        key = place.get("id") or place.get("displayName", {}).get("text", "").strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        result.append(place)
    return result


def _is_famous(place: dict) -> bool:
    rating = place.get("rating", 0) or 0
    reviews = place.get("userRatingCount", 0) or 0
    return rating >= _FAMOUS_MIN_RATING and reviews >= _FAMOUS_MIN_REVIEWS


def fits_budget(place: dict, budget: str) -> bool:
    """
    True if `place` (a raw Places API (New) result — see
    places.search_attractions_broad) belongs on the candidate list for
    `budget` ("cheap" | "mid" | "luxury").
    """
    if _is_famous(place):
        return True
    if _is_free_by_type(place):
        return True
    price_level = place.get("priceLevel", "")
    if not price_level:
        # Neither ACTIVITY-TYPE results (guided tours, classes, boat trips —
        # see places.search_activities_by_type) NOR plain ATTRACTION results
        # reliably have Google's priceLevel set — that field is really meant
        # for restaurants/bars/hotels. This used to gate unpriced ACTIVITIES
        # on budget=="mid", which silently excluded nearly every genuine
        # activity whenever the traveler picked "cheap" or "luxury" — real
        # bug: this is why a Norway search once returned only 2 activities
        # total. The same gate was still applied to unpriced ATTRACTIONS,
        # though, and country-wide/less-touristy destinations (e.g. Norway
        # outside Oslo/Bergen) have plenty of genuine, well-known attractions
        # Google never priced AND that don't clear _is_famous's 2000-review
        # bar — real bug: this is why a Norway search once returned only 3
        # attractions total, for the identical reason already fixed for
        # activities above. Let both sections through regardless of tier
        # when there's no price signal; the AI curation pass's own
        # is_free/estimated_price judgment (real knowledge, not a blunt
        # Places-data guess) is a far better filter for these than assuming
        # "mid" by default.
        return True
    return price_level in _PRICE_LEVEL_BY_TIER.get(budget, set())


# Ordinal rank of each Places (New) priceLevel value, cheapest first — used
# only by filter_candidates_by_budget's fallback below, to pick the
# CHEAPEST excluded places when a whole section would otherwise come back
# empty (never "fall back to a random expensive one").
_PRICE_LEVEL_RANK = {
    "PRICE_LEVEL_FREE": 0,
    "PRICE_LEVEL_INEXPENSIVE": 1,
    "PRICE_LEVEL_MODERATE": 2,
    "PRICE_LEVEL_EXPENSIVE": 3,
    "PRICE_LEVEL_VERY_EXPENSIVE": 4,
}


def filter_candidates_by_budget(open_places: list[dict], budget: str) -> list[dict]:
    """
    Real bug this fixes (Gerry, Dec 2026): Rome, "food" interest, medium
    budget -> zero restaurants in the final route. fits_budget() above
    lets a place through unconditionally whenever Google sets NO
    priceLevel at all — true for nearly every attraction/activity — but
    applies a strict tier check whenever Google DOES set one, and
    priceLevel is the one field Google reliably sets for restaurants
    specifically (its own docstring above: "really meant for restaurants/
    bars/hotels"). In a touristy city centre, nearby restaurants often get
    tagged EXPENSIVE, so a plain fits_budget filter can zero out an entire
    "food" search even when a cheaper restaurant existed right next to it
    in the same raw results — and even when it didn't, showing nothing is
    worse than showing the best (cheapest) option actually available.

    Buckets `open_places` by (_section, _activity_type) — so a "food"
    search is judged only against other food results, never against
    attractions — and applies fits_budget() per bucket. Only for a bucket
    that comes back completely empty despite having raw candidates does
    this fall back to including that bucket's CHEAPEST-priced places
    instead of dropping the category outright (never "only expensive when
    cheaper exists": the fallback always sorts ascending by price rank
    first). Attractions/activities almost never hit the fallback path at
    all, since they almost never carry a priceLevel in the first place —
    this changes nothing for them.
    """
    from collections import defaultdict
    buckets: dict[tuple, list[dict]] = defaultdict(list)
    for p in open_places:
        key = (p.get("_section", "attraction"), p.get("_activity_type", ""))
        buckets[key].append(p)

    out: list[dict] = []
    for places_in_bucket in buckets.values():
        fitted = [p for p in places_in_bucket if fits_budget(p, budget)]
        if fitted:
            out.extend(fitted)
            continue
        priced = [p for p in places_in_bucket if p.get("priceLevel")]
        if not priced:
            continue  # genuinely nothing in this bucket, priced or not
        priced.sort(key=lambda p: _PRICE_LEVEL_RANK.get(p.get("priceLevel", ""), 99))
        cheapest_rank = _PRICE_LEVEL_RANK.get(priced[0].get("priceLevel", ""), 99)
        cheapest = [p for p in priced if _PRICE_LEVEL_RANK.get(p.get("priceLevel", ""), 99) == cheapest_rank]
        print(f"[TripBuilder] Budget filter left 0 of {len(places_in_bucket)} places for a bucket — "
              f"falling back to its {len(cheapest)} cheapest-priced place(s) instead of showing none")
        out.extend(cheapest)
    return out


def _place_to_candidate_dict(place: dict, description: str = "", category: str = "sight",
                              section: str = "attraction", estimated_price: str = "",
                              is_free: bool | None = None, is_full_day: bool = False) -> dict:
    """
    Converts one raw Places result into a TripCandidate-shaped dict.

    `is_free`: pass the AI curation pass's own per-candidate judgment when
    available — it has real-world knowledge _is_free_by_type's blunt
    Places-type list doesn't (e.g. Cinecittà World, a paid theme park
    Places tags with the generic "park" type, which the type heuristic
    alone would wrongly call free). None (the default, used by the
    AI-failure fallback path in curate_candidates) falls back to
    _is_free_by_type(place).

    `is_full_day`: the AI curation pass's judgment on whether this typically
    takes most/all of a day to visit (theme park, day-trip island, major
    hike, etc.) — see group_into_days. Always False on the AI-failure
    fallback path (no AI judgment available then).

    photo_url/photo_attribution_url are left empty here on purpose (see the
    Dec 2026 cost-fix comment below) — curate_candidates fills them in
    afterwards, in one batched/parallel pass over the whole candidate list
    via _enrich_with_wikipedia_photos, rather than one-by-one here (a
    network call per candidate inside this function would run serially and
    add real latency to an already-slow endpoint).
    """
    loc = place.get("location") or {}
    # Fix (Dec 2026, Gerry's Google Places cost report): the picker shows
    # every candidate that survives AI curation, not just whichever ones
    # the traveler ends up selecting — fetching a real Google photo for
    # all of them here was the single biggest driver behind "Places API
    # Place Details Photos" cost (confirmed on her Google Cloud bill:
    # 16,112 photo fetches against only 6,074 Text Search calls, almost
    # all of which stayed free). best_photo_name picks which Places photo
    # this candidate has at ZERO extra cost (it's already in the Text
    # Search result in hand) without downloading it; main.py's build_trip
    # resolves the real photo_url later, via photo_ref, only for
    # whichever candidates the traveler actually picks (plus the hotel,
    # which was already resolved just once, unchanged).
    photo_ref = best_photo_name(place.get("photos", []))
    photo_url = ""
    photo_attribution_url = ""
    name = place.get("displayName", {}).get("text", "")
    # Task 8: place_type/address/area_label/opening_hours_weekly (plus
    # rating/user_rating_count/price_level, which this dict already had)
    # come from the SAME raw Places result, via the one shared helper
    # places._facts_from_place — keeps Build Your Own Trip candidates on
    # the exact same Places-only-facts rule as video-extracted stops.
    facts = _facts_from_place(place)
    return {
        "name": name,
        "description": description or name,
        "category": category,
        "photo_url": photo_url,
        "photo_ref": photo_ref,
        "photo_attribution_url": photo_attribution_url,
        "city_label": _city_label_from_components(place),
        "rating": facts["rating"],
        "user_rating_count": facts["user_rating_count"],
        "price_level": facts["price_level"],
        "place_type": facts["place_type"],
        "address": facts["address"],
        "area_label": facts["area_label"],
        "opening_hours_weekly": facts["opening_hours_weekly"],
        "is_free": _is_free_by_type(place) if is_free is None else is_free,
        "lat": loc.get("latitude"),
        "lng": loc.get("longitude"),
        "is_famous": _is_famous(place),
        "section": section,
        "estimated_price": estimated_price,
        "is_full_day": is_full_day,
    }


_CURATION_SYSTEM = """You are curating raw Google Places search results into a clean candidate-attraction list for GetWay, a travel itinerary app.

You will receive a destination and a JSON array of raw candidates, each with an "index", "name", "types", "rating", and "user_rating_count".

Your job for EACH candidate:
1. Decide whether it's a genuine, tourist-worthy attraction, activity, or place to eat — DROP anything that clearly isn't (parking garages, generic ATMs/banks, gas stations, residential buildings, chain pharmacies, ordinary grocery stores/supermarkets/convenience stores, anything that isn't actually a place a traveler would choose to visit).
2. DROP near-duplicates of another candidate in the same list (e.g. two listings for the same landmark under slightly different names) — keep only the better-named one.
3. Assign one category: sight | food | activity | beach | village. Never "hotel" — this list never includes accommodation. Base this ONLY on what the place actually IS, never on which search found it: use "sight" for a place primarily visited/viewed — a museum, landmark, church, historical site, viewpoint, or park — even if it was found via an activity-type search, if that's genuinely what it is. Use "activity" for a bookable experience or thing you DO rather than a place you visit to look at — a guided tour, cooking class, boat trip, theme park ride, adventure/adrenaline activity, art workshop. A grocery store, supermarket, convenience store, department store, or shopping mall is NEVER "food" even if it sells food or has a food court — use "sight" for it if it's genuinely a notable, well-known attraction in its own right (e.g. a famous landmark mall or market hall), otherwise drop it per rule 1 (not a place a traveler specifically chooses to visit).
4. "estimated_price" — a short realistic ballpark price string (e.g. "€16", "€10-15", "€25-30") ONLY for a paid attraction/activity/tour you have reasonably confident general knowledge of — well-known museums, monuments, landmarks, popular tours. Leave it as "" (empty string) whenever the place is free, OR whenever you are not confident enough in a specific number to avoid a misleading guess. Never invent a precise-sounding price for a place you don't actually have real knowledge of — a missing estimate is far better than a wrong one.
5. "is_free" — true if this SPECIFIC place is free to enter/visit with no admission charge, false if it normally requires paying an entry fee or is a paid activity/experience/tour/class. Use your real knowledge of the specific place — don't default to true. When genuinely unsure, false is the safer default (a rough price estimate is better than wrongly claiming something is free).
6. "is_full_day" — true if visiting this properly typically takes most or all of a full day (a theme park, a day-trip island, a large safari/wildlife park, a major hiking trail, a full-day fjord or boat cruise, a distant day excursion). false for anything shorter (most museums, landmarks, quick tours, restaurants, viewpoints) — false is the default for the vast majority of places, so only mark true when you're genuinely confident it eats an entire day.

Note: you are NOT asked for a description here anymore — descriptions are now written in a separate pass, strictly grounded in verified Google Places facts (see ai_analyzer.generate_grounded_descriptions), to avoid this curation pass inventing unverifiable color.

Reply with ONLY valid JSON, no markdown fences:
{"candidates": [{"index": 0, "category": "sight", "is_free": false, "estimated_price": "€16", "is_full_day": false}]}

Only include entries you decided to KEEP — dropped candidates simply don't appear in the array. "index" must exactly match an index from the input. "estimated_price" must be present on every kept entry, as "" when not applicable/not confident. "is_free" and "is_full_day" must be present on every kept entry as booleans."""


def _price_string_means_free(price: str) -> bool:
    """
    True if `price` (an AI-written estimated_price string) actually means
    free — either containing the word "free" (case-insensitive, e.g.
    "Free", "free entry") or a price range whose LOWEST number is zero in
    any common form ("€0", "$0", "0", "0€", "€0-5" — that last one
    genuinely means "can be free"). This is the final, authoritative check
    for the canonical free representation (is_free=True,
    estimated_price="") — applied regardless of whether the AI's own
    is_free field already said true or a stray free-ish price string is
    what actually signals it (real bug this half fixes: "Le Palme" showed
    "~€0" instead of "Free" because the original narrower pattern — exact
    "free" or a single zero amount — didn't catch every free-ish form the
    AI can write).
    """
    normalized = (price or "").strip().lower()
    if not normalized:
        return False
    if re.search(r"\bfree\b", normalized):
        return True
    numbers = re.findall(r"\d+(?:\.\d+)?", normalized)
    if not numbers:
        return False
    try:
        return min(float(n) for n in numbers) == 0
    except ValueError:
        return False


def curate_candidates(destination: str, raw_places: list[dict]) -> tuple[list[dict], float]:
    """
    Runs the AI curation pass over `raw_places` (already filtered for
    open/budget-fit — see is_open() and fits_budget() above) and returns
    (candidates, cost_usd), where each candidate is a plain dict ready for
    models.TripCandidate(**candidate).

    Never raises: on any AI failure this falls back to returning every
    input place unfiltered, with its own Places displayName standing in
    for a description — a slightly rougher candidate list beats a broken
    endpoint (same non-fatal philosophy as quality_check.ai_quality_check).
    """
    if not raw_places:
        return [], 0.0

    payload_places = [
        {
            "index": i,
            "name": place.get("displayName", {}).get("text", ""),
            "types": place.get("types", []),
            "rating": place.get("rating", 0),
            "user_rating_count": place.get("userRatingCount", 0),
        }
        for i, place in enumerate(raw_places)
    ]

    cost_usd = 0.0
    try:
        response = _client.messages.create(
            model="claude-haiku-4-5-20251001",  # cheapest/fastest — this is a curation pass, not the main analysis
            # 8000, not 4000: a realistic merged candidate list (broad
            # attraction search + several activity-type searches, e.g. the
            # "Mix of Everything" activity-type option in index.html) can
            # send 60-140 raw places through this call. Once is_free was
            # added alongside estimated_price/description/category, that's
            # enough per-candidate output to truncate the JSON reply mid-
            # object well before 4000 tokens (confirmed by estimating
            # realistic response size at increasing candidate counts — see
            # this fix's commit message for the numbers) — which throws in
            # json.loads() and silently lands in the except block below,
            # every time. stop_reason logging there now confirms this
            # directly if it ever recurs.
            max_tokens=8000,
            system=_CURATION_SYSTEM,
            messages=[{"role": "user", "content": json.dumps({
                "destination": destination,
                "candidates": payload_places,
            }, ensure_ascii=False)}],
        )
        usage = getattr(response, "usage", None)
        if usage:
            cost_usd = (
                usage.input_tokens * _HAIKU_INPUT_PER_MTOK
                + usage.output_tokens * _HAIKU_OUTPUT_PER_MTOK
            ) / 1_000_000

        raw = response.content[0].text.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        result = json.loads(raw)

        candidates = []
        for item in result.get("candidates", []):
            idx = item.get("index")
            if idx is None or not (0 <= idx < len(raw_places)):
                continue
            estimated_price = item.get("estimated_price", "") or ""
            candidate = _place_to_candidate_dict(
                raw_places[idx],
                category=item.get("category", "sight"),
                section=raw_places[idx].get("_section", "attraction"),
                estimated_price=estimated_price,
                is_free=bool(item.get("is_free", False)),
                is_full_day=bool(item.get("is_full_day", False)),
            )
            # Final authority on the canonical free representation,
            # regardless of which signal actually caught it: the AI's own
            # stated is_free, OR a free-ish estimated_price string it wrote
            # instead (still possible even with is_free asked for
            # explicitly — models don't always keep two fields perfectly in
            # sync with each other).
            if candidate["is_free"] or _price_string_means_free(estimated_price):
                candidate["is_free"] = True
                candidate["estimated_price"] = ""
            # ROOT CAUSE of a real bug: Google Places Text Search occasionally
            # returns a result with no `location` field at all — confirmed by
            # inspecting a live saved Norway trip where an "art workshops"
            # activity-type search surfaced two geographically nonsensical
            # results (one a well-known Utah, USA landmark) that both came
            # back with lat=None, lng=None. Left in, a coordinate-less
            # candidate is worse than merely "not on the map": since
            # _nearest_neighbor_order pushes every coordinate-less
            # attraction to the END of its path (nothing to route it by),
            # several of them can land CONTIGUOUSLY and get sliced into the
            # SAME day by _split_evenly_by_proximity — producing a day with
            # zero mappable stops at all ("No map coordinates for this day
            # yet."), not just one missing pin. Dropped here instead, before
            # the traveler can ever select one — it's not just unmappable,
            # it's also unverifiable as actually being IN the destination.
            if candidate["lat"] is None or candidate["lng"] is None:
                print(f"[TripBuilder] Dropping candidate '{candidate.get('name')}' — Places returned no location "
                      f"for it (can't be placed on the map or trusted as being in {destination})")
                continue
            candidates.append(candidate)
        _enrich_with_wikipedia_photos(candidates, destination)
        return candidates, cost_usd

    except Exception as e:
        # `response` may not exist at all if messages.create() itself raised
        # (network/auth error) before ever assigning it — locals().get()
        # avoids a NameError in that case, unlike referencing `response`
        # directly. When it DOES exist (e.g. the exception came from
        # json.loads on a truncated reply), stop_reason="max_tokens" is the
        # single most useful piece of evidence for diagnosing this again
        # without another round of guessing.
        stop_reason = getattr(locals().get("response"), "stop_reason", None)
        stop_reason_note = f" (stop_reason={stop_reason})" if stop_reason else ""
        print(f"[TripBuilder] AI curation failed (non-fatal, returning unfiltered list): {type(e).__name__}: {e}{stop_reason_note}")
        fallback_candidates = [
            _place_to_candidate_dict(p, section=p.get("_section", "attraction"))
            for p in raw_places
        ]
        # Same coordinate-less filter as the AI-success path above — a
        # candidate Places couldn't geolocate is dropped here too, not just
        # on the happy path.
        fallback_result = [c for c in fallback_candidates if c["lat"] is not None and c["lng"] is not None]
        _enrich_with_wikipedia_photos(fallback_result, destination)
        return fallback_result, cost_usd


def _enrich_with_wikipedia_photos(candidates: list[dict], city: str) -> None:
    """
    Mutates `candidates` in place, filling photo_url/photo_attribution_url
    via the free Wikipedia fallback (places.wikipedia_photo_for_place) —
    see that function's docstring for the lookup itself and its caveats.
    Run once, in parallel (network-bound, so threads are the right tool —
    same pattern main.py already uses for the per-activity-type Places
    searches), over the WHOLE candidate list after AI curation, never
    per-candidate inside _place_to_candidate_dict: that would run each
    lookup serially and add real latency to an endpoint that's already
    slow (15-24s of Haiku curation alone per the timing comment above).
    Never raises — wikipedia_photo_for_place's own contract already
    guarantees ("", "") on any failure, so a lookup that fails just leaves
    that candidate with no photo (same as before this fix — falls back to
    the category icon on the frontend).
    """
    if not candidates:
        return
    # Dec 2026 fix (Gerry, live test): was passing the SAME broad `city`
    # (the traveler's typed destination, e.g. "China" — a whole country)
    # to every candidate. Each candidate already carries its own accurate
    # city_label (e.g. "Beijing", set in _place_to_candidate_dict) — use
    # that instead, falling back to the broad destination only for a
    # candidate Places didn't resolve a locality for at all.
    with ThreadPoolExecutor(max_workers=min(len(candidates), 10)) as pool:
        results = list(pool.map(
            lambda c: wikipedia_photo_for_place(c["name"], c.get("city_label") or city),
            candidates,
        ))
    for c, (photo_url, attribution_url) in zip(candidates, results):
        c["photo_url"] = photo_url
        c["photo_attribution_url"] = attribution_url


# ── Phase B: hotel selection ─────────────────────────────────────────────

# LOCKED LOGIC: a hotel must be this well-rated no matter the budget tier —
# "cheap" only ever changes which room-rate tier gets picked among hotels
# that already clear this bar, never location quality or star rating.
_HOTEL_MIN_RATING = 4.0

# Ordinal position of each Places (New) priceLevel value, used to measure
# how close a hotel's price is to the tier we're targeting.
_HOTEL_PRICE_RANK = {
    "PRICE_LEVEL_FREE": 0,
    "PRICE_LEVEL_INEXPENSIVE": 1,
    "PRICE_LEVEL_MODERATE": 2,
    "PRICE_LEVEL_EXPENSIVE": 3,
    "PRICE_LEVEL_VERY_EXPENSIVE": 4,
}

# Target rank per budget tier. "luxury" sits between EXPENSIVE(3) and
# VERY_EXPENSIVE(4) rather than locking onto only the priciest result —
# there often isn't a VERY_EXPENSIVE hotel near a given attraction cluster,
# and an EXPENSIVE one right next to the traveler's picks is a better
# recommendation than a VERY_EXPENSIVE one across town.
_HOTEL_TARGET_RANK = {"cheap": 1, "mid": 2, "luxury": 3.5}

# ROOT CAUSE of a real bug (see pick_hotel's docstring): places.
# search_hotels_near's locationBias is only a soft ranking preference in
# Places API (New) Text Search, NOT a hard geographic filter — Google can
# and does return text-relevant results well outside the biased circle.
# Without an explicit distance check, ranking purely by price/rating could
# (and did) pick a hotel over 1000km from the traveler's actual trip. This
# is a hard cutoff enforced BEFORE price/rating ranking, independent of
# whatever radius was used to bias the search itself.
_HOTEL_MAX_DISTANCE_FROM_ANCHOR_KM = 25.0

# Second real bug this fixes (Phase G verification pass): the 25km cutoff
# above is a binary include/exclude filter, but the ranking below it never
# considered distance at all — a highly-rated hotel at 24km and one at
# 2km were equally eligible, so a slightly-better-rated far one could (and
# did) beat a closer one on the price/rating tiebreak alone. Confirmed
# live: a Tuscany, Italy trip anchored on the Tower of Pisa alone picked a
# 4.4-star countryside hotel 24.8km away over anything actually near Pisa.
# This tighter band is checked FIRST, before price/rating — a hotel within
# it always beats one outside it, regardless of rating; the wide 25km
# cutoff above only kicks in as a fallback when nothing qualifies within
# this tighter one, so a real destination with genuinely sparse close-by
# options still gets *a* hotel instead of none.
_HOTEL_PREFERRED_DISTANCE_KM = 6.0


def _hotel_distance_from_anchor_km(hotel: dict, anchor: tuple[float, float]) -> float | None:
    """Returns the hotel's distance from `anchor` in km, or None if it has no usable coordinates."""
    loc = hotel.get("location") or {}
    lat, lng = loc.get("latitude"), loc.get("longitude")
    if lat is None or lng is None:
        return None
    return _haversine_km(anchor, (lat, lng))


def cluster_center(locations: list[tuple[float | None, float | None]]) -> tuple[float, float] | None:
    """
    Centroid (mean lat, mean lng) of the traveler's selected attractions —
    good enough to anchor a hotel search near "the middle of what they
    picked" without needing a real geographic-clustering algorithm. None
    entries (missing coordinates) are skipped; returns None if nothing
    usable was given.
    """
    valid = [(lat, lng) for lat, lng in locations if lat is not None and lng is not None]
    if not valid:
        return None
    lat = sum(p[0] for p in valid) / len(valid)
    lng = sum(p[1] for p in valid) / len(valid)
    return (lat, lng)


def pick_hotel(hotels: list[dict], budget: str, anchor: tuple[float, float] | None = None) -> dict | None:
    """
    Selects the single best hotel from raw Places hotel-search results
    (places.search_hotels_near) for `budget` ("cheap" | "mid" | "luxury").
    Returns None if no open, 4.0+-rated, geographically-plausible hotel is
    present at all.

    A hotel with no priceLevel at all (common — Places doesn't always set
    it for lodging) is treated as a neutral fit rather than penalized or
    guessed at, and ranked by rating weighted by review count in that
    case (see sort_key below) — honest
    uncertainty beats a false-precision price match.

    `anchor` should be the same (lat, lng) center passed to
    places.search_hotels_near for this same search — when given, any
    result farther than _HOTEL_MAX_DISTANCE_FROM_ANCHOR_KM is excluded
    BEFORE price/rating ranking (see that constant's comment for why this
    exists — it's a real-bug fix, not defensive paranoia). Pass None only
    when no anchor is available; every current call site always has one.
    """
    eligible = [
        h for h in hotels
        if is_open(h) and (h.get("rating", 0) or 0) >= _HOTEL_MIN_RATING
    ]
    # Distance from each hotel to the anchor, computed once here and reused
    # both for the hard 25km cutoff below and for sort_key's distance
    # bucket — avoids recomputing it per sort comparison.
    distances: dict[int, float] = {}
    if anchor is not None:
        still_eligible = []
        for h in eligible:
            dist = _hotel_distance_from_anchor_km(h, anchor)
            if dist is None or dist > _HOTEL_MAX_DISTANCE_FROM_ANCHOR_KM:
                name = h.get("displayName", {}).get("text", "?")
                print(f"[TripBuilder] Excluding hotel '{name}' — "
                      f"{'no coordinates' if dist is None else f'{dist:.0f}km from anchor (max {_HOTEL_MAX_DISTANCE_FROM_ANCHOR_KM:.0f}km)'}")
                continue
            distances[id(h)] = dist
            still_eligible.append(h)
        eligible = still_eligible
    if not eligible:
        return None

    target_rank = _HOTEL_TARGET_RANK[budget]

    def sort_key(h):
        dist = distances.get(id(h))
        far = dist is not None and dist > _HOTEL_PREFERRED_DISTANCE_KM
        price_level = h.get("priceLevel", "")
        rank = _HOTEL_PRICE_RANK.get(price_level, target_rank)  # unknown price → neutral fit
        rating = h.get("rating", 0) or 0
        reviews = h.get("userRatingCount", 0) or 0
        # Real bug fixed here (Gerry, Dec 2026, China test): a 4.9-rated/
        # 23-review hotel was chosen over much better-attested nearby
        # options, because this used to rank on raw rating alone with no
        # regard for how many people that rating actually represents.
        # Weight rating by review volume instead — same prominence formula
        # already used elsewhere in this codebase (main.py's candidate-
        # payload cap) — so a handful of 5-star/single-digit-review hotels
        # can no longer outrank a well-reviewed one on rating alone.
        prominence = rating * math.log(reviews + 1)
        return (far, abs(rank - target_rank), -prominence)

    eligible.sort(key=sort_key)
    return eligible[0]


def hotel_to_recommendation_dict(hotel: dict, city: str) -> dict:
    """
    Converts one raw Places hotel result (places.search_hotels_near),
    already chosen by pick_hotel(), into a TripHotelRecommendation-shaped
    dict — including real Booking.com/Expedia affiliate links built with
    the SAME functions ai_analyzer.py already uses for video-extracted
    hotel stops (_booking_affiliate_url / _expedia_affiliate_url): same
    affiliate accounts, no new link logic written for this feature.
    """
    name = hotel.get("displayName", {}).get("text", "")
    loc = hotel.get("location") or {}
    query = f"{name} {city}".strip()
    photo_url = photo_url_from_places_photos(hotel.get("photos", []))
    if not photo_url:
        # Real bug this fixes: unlike video-extracted routes' hotel stops
        # (places.enrich_itinerary_with_photos gives those a 3-layer
        # fallback — Places, then Unsplash-by-name, then a generic
        # category photo), a Build Your Own Trip hotel had exactly ONE
        # attempt: a bare Places photo lookup with nothing to fall back to
        # if that specific hotel simply has no photos in Places (common
        # for smaller/newer listings) — confirmed as a real gap, not a
        # hypothetical. Mirrors that same fallback chain here.
        photo_url, _ = best_fresh_unsplash_photo(query)
        if not photo_url:
            photo_url, _ = best_fresh_unsplash_photo(f"{city} hotel room interior")
    # Task 8: same shared Places-facts helper _place_to_candidate_dict uses
    # above — area_label now comes from Places' real addressComponents
    # instead of always being left empty, and place_type/address/
    # opening_hours_weekly are new.
    facts = _facts_from_place(hotel)
    return {
        "name": name,
        "description": "",
        "photo_url": photo_url,
        "rating": facts["rating"],
        "user_rating_count": facts["user_rating_count"],
        "price_level": facts["price_level"],
        "property_type": "",
        "area_label": facts["area_label"],
        "place_type": facts["place_type"],
        "address": facts["address"],
        "opening_hours_weekly": facts["opening_hours_weekly"],
        "lat": loc.get("latitude"),
        "lng": loc.get("longitude"),
        "booking_url": _booking_affiliate_url(query),
        "expedia_url": _expedia_affiliate_url(query),
    }


# ── Phase C: day-by-day itinerary assembly ──────────────────────────────

def _nearest_neighbor_order(attractions: list[dict]) -> list[dict]:
    """
    Orders `attractions` (each a dict with "lat"/"lng") into a single
    greedy nearest-neighbor path, starting from the westmost point (an
    arbitrary but deterministic choice, so the same selection always
    produces the same order) — a simple, defensible heuristic for
    minimizing backtracking across the whole trip. NOT a full TSP solve;
    Build Your Own Trip doesn't need routing-optimization-grade precision.

    Attractions missing coordinates are appended at the end, in their
    original order — there's nothing to route them by.
    """
    with_coords = [a for a in attractions if a.get("lat") is not None and a.get("lng") is not None]
    without_coords = [a for a in attractions if a.get("lat") is None or a.get("lng") is None]
    if not with_coords:
        return without_coords

    remaining = with_coords[:]
    start = min(remaining, key=lambda a: a["lng"])
    remaining.remove(start)
    path = [start]

    while remaining:
        last = path[-1]
        nxt = min(remaining, key=lambda a: _haversine_km((last["lat"], last["lng"]), (a["lat"], a["lng"])))
        remaining.remove(nxt)
        path.append(nxt)

    return path + without_coords


def _split_evenly_by_proximity(attractions: list[dict], num_slots: int) -> list[list[dict]]:
    """
    One nearest-neighbor path across `attractions` (_nearest_neighbor_order),
    cut into `num_slots` contiguous day-groups at that path's LARGEST
    geographic gaps — not at fixed even-count boundaries. Used by
    group_into_days() for whichever attractions AREN'T full-day items.

    Real bug this fixes: even-count slicing ignores where the actual
    distance jumps in the path are. For a country-wide destination (e.g.
    Norway) where selected attractions cluster into a handful of far-apart
    regions, a fixed-size cut can land mid-cluster — pairing the last stop
    of one region with the first stop of a totally different region into
    the SAME day (observed: two same-day stops 160km / ~6.5 hours apart).
    Cutting at the biggest gaps instead keeps each day's stops as close
    together as the underlying candidate pool allows for the given number
    of slots, while a contiguous slice of an already-proximity-ordered path
    still means slot N+1 picks up near where slot N ended.

    Attractions with no coordinates (nothing to compute a gap from) are
    excluded from the gap search and distributed afterward across slots via
    the old even-count-with-remainder rule — their day placement doesn't
    affect same-day travel distance either way.
    """
    num_slots = max(1, num_slots)
    ordered = _nearest_neighbor_order(attractions)
    with_coords = [a for a in ordered if a.get("lat") is not None and a.get("lng") is not None]
    without_coords = [a for a in ordered if a.get("lat") is None or a.get("lng") is None]

    n = len(with_coords)
    if n <= num_slots:
        # Not enough located attractions to fill every slot — one per slot,
        # same degenerate case the old even-count split already handled.
        slots: list[list[dict]] = [[a] for a in with_coords]
        slots.extend([] for _ in range(num_slots - n))
    else:
        gap_distances = [
            _haversine_km((with_coords[i]["lat"], with_coords[i]["lng"]),
                          (with_coords[i + 1]["lat"], with_coords[i + 1]["lng"]))
            for i in range(n - 1)
        ]
        cut_after_indices = sorted(
            sorted(range(n - 1), key=lambda i: gap_distances[i], reverse=True)[:num_slots - 1]
        )
        slots = []
        start = 0
        for i in cut_after_indices:
            slots.append(with_coords[start:i + 1])
            start = i + 1
        slots.append(with_coords[start:])

    base, remainder = divmod(len(without_coords), num_slots)
    idx = 0
    for slot_i in range(num_slots):
        size = base + (1 if slot_i < remainder else 0)
        slots[slot_i].extend(without_coords[idx:idx + size])
        idx += size

    # Real bug this fixes (confirmed live, 2026-12-05, Lisbon test — Gerry's
    # "more logical day ordering" report): slots come out in PATH order,
    # which starts wherever _nearest_neighbor_order's arbitrary-but-
    # deterministic westmost-point rule happens to start — for a selection
    # spanning a city plus a nearby day-trip town (e.g. central Lisbon +
    # Belém + Sintra), that's often the day-trip town, not the city itself.
    # build_trip() anchors the hotel to Day 1's cluster (see its own
    # comment), so Day 1 landing on a 1-2-stop day-trip cluster put the
    # traveler's hotel for the WHOLE multi-night stay in that day-trip town
    # instead of the city where most of their selected stops actually are.
    # Sorting slots by descending size (stable — same-size slots keep their
    # original path order relative to each other) puts the richest, most
    # representative cluster first instead: that's normally the traveler's
    # actual home base, a smaller day-trip-sized cluster now lands later in
    # the trip instead of anchoring it, and nothing about the clustering or
    # the within-day stop order changes, just which day number each
    # cluster is assigned to.
    slots.sort(key=len, reverse=True)
    return slots


def group_into_days(attractions: list[dict], num_days: int) -> list[list[dict]]:
    """
    Groups `attractions` into up to `num_days` day-clusters.

    Full-day attractions (is_full_day=True — a theme park, a day-trip
    island, a major hike; see _CURATION_SYSTEM's is_full_day judgment)
    each claim an ENTIRE day of their own, in nearest-neighbor order
    relative to each other — matching the same rule ai_analyzer.py's
    video-extraction prompt already applies to AI-generated routes ("a
    major full-day attraction gets its own day — don't pack anything else
    alongside it"). Everything else is then proximity-clustered
    (_split_evenly_by_proximity) into whatever day slots remain.

    JUDGMENT CALL — flagged for review: if full-day items alone would need
    more days than `num_days` allows, the overflow ones demote back to
    regular treatment (clustered in with everything else) rather than
    being silently dropped — losing a place the traveler explicitly
    selected felt worse than under-representing how long it actually
    takes to see it. Similarly, if EVERY day slot gets claimed by a
    full-day item, any regular attractions left over get appended as one
    extra day beyond `num_days` rather than lost — assemble_days() still
    only drops genuinely EMPTY trailing days, never a day with content.

    Ordering is simple, not fully optimized: full-day days come first,
    then the regular-attraction days — not interleaved by geography
    between the two groups. Good enough for a sensible itinerary without
    a much more complex joint-optimization pass.
    """
    num_days = max(1, num_days)
    full_day_items = [a for a in attractions if a.get("is_full_day")]
    regular_items = [a for a in attractions if not a.get("is_full_day")]

    days: list[list[dict]] = []
    ordered_full_day = _nearest_neighbor_order(full_day_items)
    for item in ordered_full_day[:num_days]:
        days.append([item])
    # Overflow full-day items (more of them than num_days allows) demote to
    # regular treatment rather than being dropped.
    regular_items = regular_items + ordered_full_day[num_days:]

    remaining_slots = num_days - len(days)
    if regular_items:
        if remaining_slots > 0:
            days.extend(_split_evenly_by_proximity(regular_items, remaining_slots))
        else:
            # Every day slot is already claimed by a full-day item — add
            # the leftover regular attractions as one more day rather than
            # losing them.
            days.append(_nearest_neighbor_order(regular_items))
    return days


def _candidate_dict_to_stop(candidate: dict) -> dict:
    """
    Converts one selected TripCandidate-shaped dict into a Stop-shaped
    dict. is_specific_name=True: this is a real, confirmed Places result
    the traveler explicitly picked, not an AI guess at a name.
    """
    return {
        "name": candidate.get("name", ""),
        "category": candidate.get("category") or "sight",
        "description": candidate.get("description", ""),
        "photo_url": candidate.get("photo_url", ""),
        "is_specific_name": True,
        "lat": candidate.get("lat"),
        "lng": candidate.get("lng"),
        "is_free": candidate.get("is_free", False),
        "estimated_price": candidate.get("estimated_price", ""),
        "is_full_day": candidate.get("is_full_day", False),
        # Task 8 facts — carried through from _place_to_candidate_dict
        # (places._facts_from_place), same fields a video-extracted Stop
        # gets from places.enrich_itinerary_with_photos.
        "rating": candidate.get("rating", 0.0) or 0.0,
        "user_rating_count": candidate.get("user_rating_count", 0) or 0,
        "price_level": candidate.get("price_level", "") or "",
        "place_type": candidate.get("place_type", "") or "",
        "address": candidate.get("address", "") or "",
        "area_label": candidate.get("area_label", "") or "",
        "opening_hours_weekly": candidate.get("opening_hours_weekly") or [],
    }


def _hotel_dict_to_stop(hotel: dict) -> dict:
    """Converts the Phase B TripHotelRecommendation-shaped dict into a Stop-shaped dict."""
    return {
        "name": hotel.get("name", ""),
        "category": "hotel",
        "description": hotel.get("description", ""),
        "photo_url": hotel.get("photo_url", ""),
        "is_specific_name": True,
        "property_type": hotel.get("property_type", ""),
        "area_label": hotel.get("area_label", ""),
        "booking_url": hotel.get("booking_url", ""),
        "expedia_url": hotel.get("expedia_url", ""),
        "lat": hotel.get("lat"),
        "lng": hotel.get("lng"),
        # Task 8 facts — see _candidate_dict_to_stop above.
        "rating": hotel.get("rating", 0.0) or 0.0,
        "user_rating_count": hotel.get("user_rating_count", 0) or 0,
        "price_level": hotel.get("price_level", "") or "",
        "place_type": hotel.get("place_type", "") or "",
        "address": hotel.get("address", "") or "",
        "opening_hours_weekly": hotel.get("opening_hours_weekly") or [],
    }


# Defense-in-depth for the SAME class of bug pick_hotel's anchor filter
# fixes at the source (see _HOTEL_MAX_DISTANCE_FROM_ANCHOR_KM above): any
# Stop — hotel or attraction — could in principle end up with a
# geographically wrong coordinate from a bad Places match. Rather than
# trust every upstream source to always be right, every built itinerary
# gets one final pass: a Stop whose coordinates are wildly far from the
# REST OF ITS OWN DAY gets its coordinates dropped and a warning logged,
# so the map view just shows no pin/line for that stop instead of drawing
# a route across half the globe. The stop itself (name/description/card)
# is never removed — only its lat/lng.
#
# Real bug this fixes: this used to compare every stop against ONE median
# for the WHOLE itinerary, not per day. A genuinely large-area multi-day
# trip (e.g. Norway — Oslo one day, a fjord town hundreds of km away a few
# days later) legitimately has days far apart from EACH OTHER, so that
# whole-trip median falsely flagged entire later days as "implausible" and
# wiped their map coordinates (Day 3/4 showing "No map coordinates for
# this day yet." even though the data was correct). Stops WITHIN a single
# day, though, genuinely should be close together — group_into_days
# already clusters same-day stops by proximity — so a stop wildly far
# from its own day's median is still a real red flag worth catching.
_MAX_STOP_DISTANCE_FROM_DAY_MEDIAN_KM = 100.0


def _drop_implausible_stop_coordinates(days: list[dict]) -> None:
    """Mutates `days` in place — see the module comment above this function."""
    for day in days:
        with_coords = [s for s in day["stops"] if s.get("lat") is not None and s.get("lng") is not None]
        if len(with_coords) < 2:
            # Distinguishes the two very different reasons a day's map can
            # end up empty ("No map coordinates for this day yet." in
            # index.html's renderMapForDay): this sanity check never ran
            # (nothing to compare against), so if the day ALSO has zero
            # stops with coordinates, those stops never had lat/lng coming
            # IN — a Places/AI-curation upstream gap, not this function
            # dropping anything. Logged so a recurrence of the "map won't
            # load" report can be matched against this line instead of
            # guessed at again.
            if not with_coords and day["stops"]:
                names = ", ".join(s.get("name", "?") for s in day["stops"])
                print(f"[TripBuilder] Day {day.get('day')} has {len(day['stops'])} stop(s) with NO coordinates "
                      f"at all (never dropped by the sanity check — they arrived without lat/lng): {names}")
            continue  # nothing to sanity-check this day against
        median_point = (
            statistics.median(s["lat"] for s in with_coords),
            statistics.median(s["lng"] for s in with_coords),
        )
        for s in with_coords:
            dist = _haversine_km(median_point, (s["lat"], s["lng"]))
            if dist > _MAX_STOP_DISTANCE_FROM_DAY_MEDIAN_KM:
                print(f"[TripBuilder] Dropping coordinates for stop '{s.get('name')}' (day {day.get('day')}) — "
                      f"{dist:.0f}km from that day's other stops (likely a bad Places match)")
                s["lat"] = None
                s["lng"] = None


def ensure_food_stop_per_day(days: list[dict], food_candidates: list[dict]) -> None:
    """
    Mutates `days` (assemble_days' own day_groups, before the hotel Stop
    or _drop_implausible_stop_coordinates run) in place: for every day
    with no 'food'-category stop, adds the nearest available
    food_candidates item to that day.

    Real bug this fixes (Gerry, Dec 2026, Rome live test): "food" was one
    of the traveler's chosen interests, and the Dec 17 fix already makes
    restaurants show up in the picker — but Build Your Own Trip is still
    opt-in selection, so a traveler who picked attractions but never
    personally ticked a restaurant card still got a route with zero food
    stops despite explicitly asking for "food" as an interest. This
    guarantees at least one per day instead, regardless of what got
    manually selected.

    food_candidates are TripCandidate-shaped dicts (category == 'food')
    from the SAME cached candidate pool the traveler picked from in
    /trip/candidates — see main.py's build_trip for where these come
    from. Zero new Google cost in the common case (cache hit); this
    function itself makes no network calls at all. A food candidate
    already present among the day's own stops (the traveler DID pick one)
    is never duplicated — each candidate is used at most once across the
    whole itinerary.
    """
    if not food_candidates:
        return
    used_names = {s.get("name") for day in days for s in day.get("stops", [])}
    available = [
        c for c in food_candidates
        if c.get("name") not in used_names and c.get("lat") is not None and c.get("lng") is not None
    ]
    for day in days:
        if not available:
            break
        stops = day.get("stops", [])
        if any(s.get("category") == "food" for s in stops):
            continue
        coords = [(s["lat"], s["lng"]) for s in stops if s.get("lat") is not None and s.get("lng") is not None]
        if not coords:
            continue  # no mappable stops to anchor near — don't guess a location for this day
        center = cluster_center(coords)
        available.sort(key=lambda c: _haversine_km(center, (c["lat"], c["lng"])))
        chosen = available.pop(0)
        stops.append(_candidate_dict_to_stop(chosen))


def assemble_days(attractions: list[dict], num_days: int, hotel: dict | None,
                   food_candidates: list[dict] | None = None) -> list[dict]:
    """
    Turns selected TripCandidate-shaped attraction dicts (+ optionally a
    Phase B TripHotelRecommendation-shaped hotel dict) into a list of
    DayPlan-shaped dicts, ready for models.DayPlan(**d).

    JUDGMENT CALL — flagged for review: the hotel Stop always goes first
    in Day 1, matching the same convention ai_analyzer.py's video-
    extraction prompt already uses ("put the hotel in Day 1 — it's the
    base the traveler returns to"). This isn't a new rule invented for
    Phase C, just applied consistently here too.

    JUDGMENT CALL — flagged for review: day labels are plain "Day N" —
    Phase C doesn't run an AI pass to write a themed label (e.g. "Old
    Town & Harbour") the way video extraction does; that would need an
    extra model call this phase's spec didn't ask for.

    JUDGMENT CALL — flagged for review: if `num_days` exceeds how many
    attractions were selected, trailing empty days are dropped — the
    returned itinerary can have fewer days than requested rather than
    padding with content-free days. It can also have exactly ONE more day
    than requested in the rare case where every day slot got claimed by a
    full-day attraction (see group_into_days) and regular attractions were
    still left over — those get their own extra day rather than being lost.

    `food_candidates` (Dec 2026, Gerry's Rome live-test fix): optional
    list of TripCandidate-shaped food-category dicts, not necessarily
    selected by the traveler — when given, ensure_food_stop_per_day runs
    BEFORE the implausible-coordinate sanity check below, so an injected
    restaurant gets the exact same "too far from this day's other stops"
    safety net as every hand-picked stop. None/[] (the default) skips
    this entirely — unchanged behavior for any other caller.
    """
    day_groups = group_into_days(attractions, num_days)
    days: list[dict] = []
    for i, group in enumerate(day_groups, start=1):
        stops: list[dict] = []
        if i == 1 and hotel:
            stops.append(_hotel_dict_to_stop(hotel))
        stops.extend(_candidate_dict_to_stop(a) for a in group)
        if not stops:
            continue  # drop empty trailing days
        days.append({"day": i, "label": f"Day {i}", "stops": stops})

    if not days:
        # Edge case: no attractions selected and no hotel found — keep a
        # single empty Day 1 rather than returning an itinerary with zero
        # days at all.
        days = [{"day": 1, "label": "Day 1", "stops": []}]

    if food_candidates:
        ensure_food_stop_per_day(days, food_candidates)

    _drop_implausible_stop_coordinates(days)
    return days


_CAR_RENTAL_SYSTEM = """You are a travel expert advising whether a traveler visiting a specific destination should rent a car for their trip.

Decide based on REAL-WORLD knowledge of the destination itself — its actual driving conditions, parking availability, traffic, public transit quality, and geographic layout. Do NOT reason from a list of stop names or how spread out they are; reason about the destination as a place, using what you actually know about it.

Examples of the judgment expected:
- New York City: large and spread out, but driving is a nightmare (traffic, parking, one-way grids) and transit/walking covers it well — no car recommended.
- A rural region, a multi-town or island destination, or somewhere with poor public transit — car recommended.
- A dense, walkable European old-town city with good transit — no car recommended, even if the surrounding region is large.
- A destination genuinely requiring travel between towns with no good transit link — car recommended.

Reply with ONLY valid JSON, no markdown fences:
{"car_rental_recommended": true, "car_rental_note": "Short, concrete reason, e.g. 'Public transit doesn't connect these towns well.'"}

car_rental_note must be an empty string if car_rental_recommended is false. Keep the note under 20 words and concrete — not generic filler like "cars are convenient"."""


def recommend_car_rental(destination: str) -> tuple[bool, str, float]:
    """
    Claude Haiku call reasoning with real-world knowledge about whether
    `destination` is a car-rental-worthy trip — deliberately NOT a
    geometric/distance heuristic based on how spread out the selected
    stops are (a big, spread-out city like New York is still a driving
    nightmare; a small but transit-poor island genuinely needs a car).
    Populates the same car_rental_recommended/car_rental_note fields the
    video-extraction pipeline already sets (see ai_analyzer.py's
    SYSTEM_PROMPT) — same contract, different source, same locked logic.

    Returns (recommended, note, cost_usd). Never raises — on any failure
    falls back to (False, "", 0.0), same non-fatal philosophy as the rest
    of this module and quality_check.py.
    """
    try:
        response = _client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=200,
            system=_CAR_RENTAL_SYSTEM,
            messages=[{"role": "user", "content": f"Destination: {destination}"}],
        )
        usage = getattr(response, "usage", None)
        cost_usd = 0.0
        if usage:
            cost_usd = (
                usage.input_tokens * _HAIKU_INPUT_PER_MTOK
                + usage.output_tokens * _HAIKU_OUTPUT_PER_MTOK
            ) / 1_000_000

        raw = response.content[0].text.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        result = json.loads(raw)
        recommended = bool(result.get("car_rental_recommended", False))
        note = str(result.get("car_rental_note") or "").strip() if recommended else ""
        return recommended, note, cost_usd
    except Exception as e:
        print(f"[TripBuilder] Car rental recommendation failed (non-fatal): {type(e).__name__}: {e}")
        return False, "", 0.0
