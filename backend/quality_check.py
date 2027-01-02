"""
quality_check.py — AI Quality Check for generated itineraries.

Runs a QA pass over a generated Itinerary BEFORE it reaches the admin's
review queue: flags stops with generic/unnamed places, missing or invalid
coordinates, and missing photos.

IMPORTANT: this only flags problems — it never approves, rejects, or
publishes anything. Final approval is always a manual decision in the
admin panel (POST /admin/approve/{video_id}).

By design this does NOT check:
  - Hotel presence: GetWay auto-populates a generic "Hotels in [city]"
    fallback elsewhere in the product for routes with no hotel stop, so an
    empty hotel_banner_photo_url on the Itinerary object doesn't mean the
    visitor sees no hotel content.

It DOES check two geographic/pacing things, both deliberately NOT
auto-fixed or reordered anywhere — only flagged for Gerry's own judgment,
since neither has a clean "this is definitely wrong" rule:
  - (Nov 2026, task 14) whether a day's stops are unreasonably far apart
    for a single day (_MAX_SAME_DAY_KM/_day_distance_findings) — a day
    CAN legitimately span a big distance (a genuine excursion/transfer
    day), so this is a prompt to review, not a verdict.
  - (Dec 23 2026) whether a day has only 1 stop
    (_single_stop_day_findings) — a day can legitimately be a single
    full-day activity (a hike, a boat trip, a long museum visit), so
    again just a flag, not a rule that 1-stop days are wrong.
  - (Dec 23 2026) whether a stop sits far from the rest of the trip's own
    stops (_centroid_outlier_findings, _MAX_TRIP_CENTROID_KM) — pure
    Python, zero Google/Claude cost, a safety net for a manually-edited
    stop or a route generated before places.py's own geo-sanity check
    existed.

Dec 23 2026 (Gerry, "AI Check comparing route to video") added a second,
OPTIONAL layer that only runs when a route has a stored transcript (see
database.get_route_transcript / the transcript_text param below): one
more Haiku call (_haiku_video_compare_findings) that re-reads the
creator's own transcript — independently of whatever the original
generation call did or didn't notice — to (a) spot a specific place
clearly named in the transcript that never became a stop at all, and
(b) flag a day whose stop order doesn't make sense (e.g. a bar before a
daytime sight). A route with nothing stored (generated before this
existed) simply skips this layer — everything above still runs exactly
as before.

Split between two layers, on purpose:
  - Countable facts (coordinate RANGE validity, placeholder/missing
    photos) are checked in plain Python — free, exact, instant. No reason
    to spend a model call on arithmetic.
  - The one genuine judgment call (is this name a real, specific,
    bookable place, or a vague placeholder?) goes to Claude Haiku
    (claude-haiku-4-5-20251001) — cheap (~$0.001/check) and fast.

This deliberately does NOT ask Haiku to judge whether coordinates
plausibly belong to the destination's country/region. That check existed
in an earlier version and was removed: Haiku has no real geocoding
database, only its own approximate world knowledge, and for smaller or
less-famous places (a village in Malta, a specific cathedral) it produced
confident-sounding but wrong "coordinates don't match" flags — worse than
not checking at all, since a wrong flag costs the admin's trust and time
investigating a non-issue. Genuinely broken coordinates (out of the
-90..90 / -180..180 range, or missing entirely) are still caught, for
free, by the deterministic layer below.

Both layers report per-stop, and are merged into ONE issue line per
problematic stop (e.g. "generic name, missing photo") rather than one
line per sub-problem — keeps the admin panel readable instead of
repeating the same stop three times.

A Haiku failure (rate limit, bad JSON, network error, etc.) is non-fatal:
the deterministic checks still run and are returned, since a partial
quality check is far more useful to the admin than none at all.
"""

import json
import re

import anthropic
from models import Itinerary

_client = anthropic.Anthropic()   # reads ANTHROPIC_API_KEY from env

# Claude Haiku 4.5 standard rate, $ per million tokens (verified July 2026 —
# same figures as troll_filter.py; update both if pricing changes or the
# model string below is swapped for a different one).
_HAIKU_INPUT_PER_MTOK = 1.00
_HAIKU_OUTPUT_PER_MTOK = 5.00

# Known placeholder-photo domains — a stop photo pointing here is the same
# as having no real photo at all (see index.html's old Lorem Picsum demo
# fallbacks).
_PLACEHOLDER_PHOTO_MARKERS = ("picsum.photos",)

# Nov 2026, task 14 route-quality pass — Gerry's rule: stops more than
# this far apart shouldn't be scheduled on the same day unless the day is
# genuinely a travel/transfer day. Flagged for admin review only, never
# auto-fixed (see module docstring above) — confirmed live on a real
# route that a 60km same-day span can be a perfectly legitimate day trip
# (e.g. Tokyo's Hakone excursion day), so this is a prompt for Gerry's
# judgment, not a hard "this is broken" signal.
_MAX_SAME_DAY_KM = 60

# Dec 23 2026 (Gerry, "AI Check comparing route to video") — same
# threshold places.py's own generation-time geo-sanity check uses
# (_MAX_STOP_DISTANCE_STRICT_KM). A stop this far from the rest of the
# trip's own stops is a pure-Python safety net for "outside the city" —
# catches a manually-edited stop or a route generated before that
# geo-sanity check existed, with zero Google/Claude cost (no fresh Places
# lookup needed — just the coordinates already saved on each stop).
_MAX_TRIP_CENTROID_KM = 30.0


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    from math import radians, sin, cos, sqrt, atan2
    r = 6371.0
    dlat, dlon = radians(lat2 - lat1), radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return r * 2 * atan2(sqrt(a), sqrt(1 - a))


def _day_distance_findings(itinerary: Itinerary) -> dict:
    """
    Flags any day whose farthest-apart pair of stops exceeds
    _MAX_SAME_DAY_KM. Keyed by (day, 0) — a whole-day problem, not a
    single stop's, so stop_number 0 (never a real 1-based stop index)
    keeps it from colliding with per-stop findings in the same merged
    dict. Skips days with fewer than 2 stops that have coordinates at all
    (nothing to compare).
    """
    findings: dict = {}
    for day in itinerary.days:
        pts = [(s.lat, s.lng, s.name) for s in day.stops if s.lat is not None and s.lng is not None]
        if len(pts) < 2:
            continue
        max_dist, pair = 0.0, None
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                d = _haversine_km(pts[i][0], pts[i][1], pts[j][0], pts[j][1])
                if d > max_dist:
                    max_dist, pair = d, (pts[i][2], pts[j][2])
        if max_dist > _MAX_SAME_DAY_KM:
            findings[(day.day, 0)] = {
                "name": "(whole day)",
                "problems": [
                    f"{round(max_dist)} km between farthest stops in one day "
                    f"({pair[0]} ↔ {pair[1]}) — review unless this is a travel/transfer day"
                ],
                "deduction": 8,
            }
    return findings


def _single_stop_day_findings(itinerary: Itinerary) -> dict:
    """
    Dec 23 2026 (Gerry, item 1 of the three admin tasks) — flags any day
    with exactly one stop, same spirit as _day_distance_findings (a
    pacing/balance thing for Gerry's judgment, never auto-fixed or
    reordered). Keyed by (day, 0), same whole-day convention — never
    collides with _day_distance_findings in practice, since that one only
    ever fires for 2+ stops.
    """
    findings: dict = {}
    for day in itinerary.days:
        if len(day.stops) == 1:
            findings[(day.day, 0)] = {
                "name": "(whole day)",
                "problems": ["only 1 stop scheduled this day — review pacing/balance"],
                "deduction": 4,
            }
    return findings


def _centroid_outlier_findings(itinerary: Itinerary) -> dict:
    """
    Flags a stop far from the whole trip's own center of mass. Needs 3+
    stops with coordinates to compute a meaningful centroid — with fewer,
    "far from X" doesn't mean anything (a 2-stop trip's centroid IS one
    of the two stops). Keyed by (day, stop_number), same as
    _deterministic_stop_findings — can merge with an existing finding for
    the same stop (e.g. "missing photo" AND "far from the rest of the
    trip" both fire for one stop).
    """
    findings: dict = {}
    pts = []
    for day in itinerary.days:
        for i, s in enumerate(day.stops, start=1):
            if s.lat is not None and s.lng is not None:
                pts.append((day.day, i, s.lat, s.lng, s.name))
    if len(pts) < 3:
        return findings
    centroid_lat = sum(p[2] for p in pts) / len(pts)
    centroid_lng = sum(p[3] for p in pts) / len(pts)
    for day_num, stop_num, lat, lng, name in pts:
        dist = _haversine_km(centroid_lat, centroid_lng, lat, lng)
        if dist > _MAX_TRIP_CENTROID_KM:
            findings[(day_num, stop_num)] = {
                "name": name,
                "problems": [f"{round(dist)} km from the rest of the trip — check this isn't a different city"],
                "deduction": 10,
            }
    return findings


_BIG_VISIT_CATEGORIES = {"sight", "activity", "beach", "village"}  # mirrors ai_analyzer._BIG_VISIT_CATEGORIES
_MAX_BIG_VISITS_PER_DAY = 2  # mirrors ai_analyzer._MAX_BIG_VISITS_PER_DAY (round 2, Gerry: tightened from 3)
_MAX_STOPS_PER_DAY = 5  # mirrors ai_analyzer._MAX_STOPS_PER_DAY (round 2, new independent cap)

# Dec 30 2026 (Gerry: "cap-ът не трябва да маркира ден, когато създателят
# сам го определя като един ден във видеото — 'first day', 'next day',
# 'day 1'") — when the creator's own narration marks day boundaries
# explicitly, the itinerary's day grouping reflects THEIR intentional
# structure, not an artificial one this pacing heuristic should
# second-guess. There's no reliable way to tell which narrated "day"
# lines up with which itinerary.days index from plain transcript text, so
# a match anywhere skips the check for the WHOLE route rather than
# guessing which day(s) it covers — same spirit as every other finding in
# this file: a flag for Gerry's judgment, never a rule to auto-apply, so
# erring toward not flagging here is the safe direction.
_DAY_BOUNDARY_PATTERN = re.compile(
    r"\b(?:first|second|third|fourth|fifth|sixth|seventh|next|following|last)\s+day\b"
    r"|\bday\s*(?:one|two|three|four|five|six|seven|\d+)\b",
    re.IGNORECASE,
)


def _creator_defined_day_boundaries(transcript_text: str) -> bool:
    return bool(transcript_text) and bool(_DAY_BOUNDARY_PATTERN.search(transcript_text))


def _overloaded_day_findings(itinerary: Itinerary, transcript_text: str = "") -> dict:
    """
    Dec 23 2026 (Gerry route-quality pass, tightened round 2) — flags a
    day with MORE than _MAX_BIG_VISITS_PER_DAY big visits
    (sight/activity/beach/village) OR more than _MAX_STOPS_PER_DAY
    non-hotel stops, whichever applies (a day can be within one cap and
    still over the other — e.g. 2 big visits + 4 bars is fine on the
    big-visit cap alone but over the total-stop one). Hotel/overnight
    stops never count toward either cap (Dec 30 2026, Gerry: "hotels /
    overnight stays should not count as stops toward the cap" — a hotel
    isn't a "visit" that adds to a day's pacing, it's where the day ends).
    ai_analyzer.enforce_day_pacing_cap already splits this deterministically
    for every route generated from now on, so this should rarely fire for
    one of those — it's mainly a safety net for a route generated before
    Dec 23 2026, or one a manual admin edit (adding more stops to an
    already-full day) re-overloaded.

    `transcript_text` (Dec 30 2026, same request as the hotel exclusion
    above): skips this entire check when the creator's own narration
    marks day boundaries explicitly — see _creator_defined_day_boundaries.
    Optional and backward compatible: omit it (or pass "") to check every
    route's pacing regardless, same as this function's behavior before
    this param existed.
    """
    if _creator_defined_day_boundaries(transcript_text):
        return {}
    findings: dict = {}
    for day in itinerary.days:
        big_visits = sum(1 for s in day.stops if s.category in _BIG_VISIT_CATEGORIES)
        non_hotel_stops = sum(1 for s in day.stops if s.category != "hotel")
        problems = []
        if big_visits > _MAX_BIG_VISITS_PER_DAY:
            problems.append(f"{big_visits} big visits scheduled (cap {_MAX_BIG_VISITS_PER_DAY}) — consider splitting into two days")
        if non_hotel_stops > _MAX_STOPS_PER_DAY:
            problems.append(f"{non_hotel_stops} stops scheduled (cap {_MAX_STOPS_PER_DAY}, hotel/overnight stays excluded) — consider splitting into two days")
        if problems:
            findings[(day.day, 0)] = {
                "name": "(whole day)",
                "problems": problems,
                "deduction": 8 * len(problems),
            }
    return findings


_VIDEO_COMPARE_SYSTEM = """You are a travel-itinerary QA reviewer for GetWay, a TikTok-to-itinerary travel platform.

You'll get the creator's own narration transcript for a travel video, and the itinerary GetWay built from it (a flat list of stops: day, stop_number, name, category, on_screen_name).

Task 1 — MISSING PLACES: does the transcript clearly name a specific real place (a restaurant, bar, cafe, shop, attraction — not a generic category) that ISN'T already one of the stops below? Match loosely — "Mary Microforno" and "Mary's Micro Bar" are the same place, don't flag it as missing. Only flag a place specific enough that someone could search for it by name; never flag a vague mention ("grabbed a coffee somewhere", "a cute little shop"). For each missing place, also give place_type_hint (what KIND of place it is, in 1-3 words — "micro bar and bakery", "rooftop bar", "gelato shop" — whatever the transcript's own wording suggests) and area_hint (the neighbourhood/district/area it's in, ONLY if the transcript or on-screen text actually names one — otherwise leave it "") — these help a human searching Google Maps find the RIGHT branch of a place, not a same-named one elsewhere in the city.

Task 2 — DAY ORDER: GetWay deliberately schedules bar/rooftop/nightlife stops at the END of each day, after the sightseeing — that is the INTENDED, correct order, never a problem to flag. Only flag a day's order if the TRANSCRIPT itself describes the creator visiting things in a clearly different sequence than the stops are listed in (e.g. the creator narrates visiting a sight in the afternoon right before a specific named lunch stop, but the stops list has them the other way around) — a real contradiction with what the video actually shows, not a generic "bars shouldn't come first" guess. Most days have no issue here — leave it out rather than guess.

Reply with ONLY a JSON object, no preamble, no markdown fences:
{
  "missing_places": [{"name": "...", "reason": "one short sentence in English quoting or paraphrasing what the transcript said", "place_type_hint": "...", "area_hint": "..."}],
  "order_problems": [{"day": 1, "note": "one short sentence in English"}]
}

Both arrays can be empty — most itineraries will have nothing to flag."""


def _haiku_video_compare_findings(itinerary: Itinerary, transcript_text: str) -> tuple[list, list, float]:
    """
    The ONE new paid call this check adds (Dec 23 2026, Gerry's "AI Check
    comparing route to video"): re-reads the ORIGINAL creator transcript
    itself to independently spot a place the generation call noticed but
    didn't end up adding as a stop. Deliberately does NOT reuse/trust
    anything the generation call itself decided to drop — Gerry's
    explicit condition: a place that call never recognized as a place AT
    ALL wouldn't be on a "here's what I dropped" list either, so the same
    gap would just repeat. This is a fresh, independent read of the
    transcript, every time the check runs. Also flags a day whose stop
    order clearly contradicts what the transcript itself describes.

    Dec 24 2026 fix (Gerry: this flagged Baths of Caracalla as needing to
    move AFTER the day's bars — backwards from what she actually wanted):
    the prompt used to tell Haiku to flag "a bar before a daytime sight"
    as a generic category heuristic, with no idea that
    ai_analyzer.enforce_day_pacing_cap already deliberately moves
    bars/rooftops to the END of every day by policy (round 2, Dec 23
    2026) — so a correctly-reordered day (sight, sight, bar) was read as
    the WRONG order and flagged to be "fixed" back to the one thing it
    must never become. The prompt below now states that policy
    explicitly and only asks Haiku to flag an order that contradicts the
    TRANSCRIPT's own described sequence of events, not a generic
    category-based guess. This finding has no computed "Fix" action in
    the admin panel (see ai_quality_check's stop_findings/day_findings
    vs. this) — it's Haiku's free-text judgment with no structured
    before/after to safely auto-apply, so it's shown for Gerry's own
    review only, same as day_distance/single_stop_day findings.

    Returns ([], [], 0.0) on any failure, or when transcript_text is empty
    (nothing stored for this route — see the transcript_text DB
    migration; a route generated before Dec 23 2026 needs a "Generate
    again" to backfill it) — never blocks the rest of the check.
    """
    if not transcript_text or not transcript_text.strip():
        return [], [], 0.0

    stops_payload = []
    for day in itinerary.days:
        for i, stop in enumerate(day.stops, start=1):
            stops_payload.append({
                "day": day.day,
                "stop_number": i,
                "name": stop.name,
                "category": stop.category,
                "on_screen_name": getattr(stop, "on_screen_name", "") or "",
            })

    user_content = json.dumps({
        "destination": itinerary.destination,
        "transcript": transcript_text,
        "stops": stops_payload,
    }, ensure_ascii=False)

    try:
        response = _client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=1200,
            system=_VIDEO_COMPARE_SYSTEM,
            messages=[{"role": "user", "content": user_content}],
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
            raw = re.sub(r"^```(json)?|```$", "", raw, flags=re.MULTILINE).strip()
        result = json.loads(raw)

        missing_places = [
            {
                "name": m["name"],
                "reason": m.get("reason", ""),
                "place_type_hint": m.get("place_type_hint", "") or "",
                "area_hint": m.get("area_hint", "") or "",
            }
            for m in result.get("missing_places", [])
            if m.get("name")
        ]
        order_problems = [
            {"day": o["day"], "note": o["note"]}
            for o in result.get("order_problems", [])
            if o.get("day") and o.get("note")
        ]
        return missing_places, order_problems, cost_usd
    except Exception as e:
        print(f"[QualityCheck] Video-compare Haiku check failed (non-fatal): {e}")
        return [], [], 0.0


_QUALITY_SYSTEM = """You are a travel-itinerary QA reviewer for GetWay, a TikTok-to-itinerary travel platform.

You will receive a destination and a flat list of stops (day, stop_number, name, category). Judge ONE thing only:

GENERIC NAMES — does `name` identify one real, specific place, OR a real specific village/town/neighbourhood/district that is itself the intended stop (e.g. "explore this village")? Be conservative — when in doubt, do NOT flag it.

Reject only clear, vague placeholders that describe a TYPE of place instead of naming one: "Restaurant near the Colosseum", "Hotel in Rome", "Unknown location", "Local cafe", "A beach in the south", "Cafe in Montmartre", "Cosy dinner restaurant, St. Paul's Bay", "Place near city".

Do NOT flag:
- Real town/village/neighbourhood names, even paired with just the country/region — e.g. "Qrendi, Malta", "Żurrieq, Malta", "Trastevere, Rome" are real places and a legitimate whole-place stop, not placeholders.
- Real named businesses, attractions, or landmarks, even ones you personally don't recognise — e.g. "The Limestone Heritage, Valletta", "Ristorante Aroma", "Cala Llombards" all name one specific place.
- Anything that reads as a proper noun / capitalized specific name, as opposed to a generic noun phrase.

If you are not highly confident a name is a vague category description rather than an actual specific place, leave it out.

Reply with ONLY a JSON object, no preamble, no markdown fences:
{
  "generic_names": [{"day": 1, "stop_number": 1, "name": "...", "suggestion": "one short sentence in English on what to fix"}]
}

The array can be empty. day/stop_number must exactly match the input. All "suggestion" text must be written in English."""


def _is_placeholder_photo(url: str) -> bool:
    """True for an empty photo_url or a known placeholder-image domain."""
    if not url or not url.strip():
        return True
    low = url.lower()
    return any(marker in low for marker in _PLACEHOLDER_PHOTO_MARKERS)


def _deterministic_stop_findings(itinerary: Itinerary) -> dict:
    """
    Per-stop coordinate/photo problems — everything countable without a
    model call. Keyed by (day, stop_number).

    Returns {(day, stop_number): {"name": str, "problems": [str], "deduction": int}}
    """
    findings: dict = {}

    for day in itinerary.days:
        for i, stop in enumerate(day.stops, start=1):
            problems = []
            deduction = 0

            if stop.lat is None or stop.lng is None:
                problems.append("missing coordinates")
                deduction += 3
            elif not (-90 <= stop.lat <= 90) or not (-180 <= stop.lng <= 180):
                problems.append("invalid coordinates")
                deduction += 10

            if _is_placeholder_photo(stop.photo_url):
                problems.append("missing photo")
                deduction += 5

            # Dec 23 2026 (Gerry: "don't let a wrong place like 'Mary Rome
            # Apartment' slip in silently") — places.py flags a stop
            # whose Places match never plausibly matched its own name
            # (Google's raw-fallback kicked in) — see Stop.match_uncertain's
            # docstring. Weighted above "missing photo" but below "invalid
            # coordinates": a believable-but-possibly-wrong business is a
            # bigger real-world risk than a cosmetic gap.
            if getattr(stop, "match_uncertain", False):
                google_name = getattr(stop, "matched_google_name", "") or "an unconfirmed result"
                problems.append(f"uncertain match — check this place (Google returned '{google_name}')")
                deduction += 12

            if problems:
                findings[(day.day, i)] = {
                    "name": stop.name,
                    "problems": problems,
                    "deduction": deduction,
                }

    return findings


def _haiku_stop_findings(itinerary: Itinerary) -> tuple[dict, float]:
    """
    Claude Haiku's judgment on generic vs. real specific stop names — the
    one genuine judgment call in this file. Keyed by (day, stop_number),
    same shape as _deterministic_stop_findings, plus an optional
    "suggestion" key.

    Returns (findings, cost_usd). Never raises — on any failure (bad JSON,
    network, rate limit) returns ({}, 0.0) so the deterministic findings
    above still get returned on their own.
    """
    stops_payload = []
    for day in itinerary.days:
        for i, stop in enumerate(day.stops, start=1):
            stops_payload.append({
                "day": day.day,
                "stop_number": i,
                "name": stop.name,
                "category": stop.category,
            })

    user_content = json.dumps({
        "destination": itinerary.destination,
        "stops": stops_payload,
    }, ensure_ascii=False)

    findings: dict = {}
    cost_usd = 0.0

    try:
        response = _client.messages.create(
            model="claude-haiku-4-5-20251001",   # cheapest/fastest model — this is a QA pass, not the main analysis
            max_tokens=1200,
            system=_QUALITY_SYSTEM,
            messages=[{"role": "user", "content": user_content}],
        )
        usage = getattr(response, "usage", None)
        if usage:
            cost_usd = (
                usage.input_tokens * _HAIKU_INPUT_PER_MTOK
                + usage.output_tokens * _HAIKU_OUTPUT_PER_MTOK
            ) / 1_000_000

        raw = response.content[0].text.strip()
        # Defensive: strip stray markdown fences if the model adds them
        # despite being told not to.
        if raw.startswith("```"):
            raw = re.sub(r"^```(json)?|```$", "", raw, flags=re.MULTILINE).strip()
        result = json.loads(raw)

        for item in result.get("generic_names", []):
            key = (item.get("day"), item.get("stop_number"))
            entry = findings.setdefault(key, {"name": item.get("name", ""), "problems": [], "deduction": 0})
            entry["problems"].append("generic name")
            entry["deduction"] += 15
            if item.get("suggestion"):
                entry["suggestion"] = item["suggestion"]

    except Exception as e:
        # A failed QA pass must never block route generation — just log it
        # and fall back to the deterministic checks only.
        print(f"[QualityCheck] Haiku semantic check failed (non-fatal): {e}")

    return findings, cost_usd


def ai_quality_check(itinerary: Itinerary, transcript_text: str = "") -> dict:
    """
    Runs the full AI quality check on a generated itinerary and returns a
    JSON-serializable result:

        {
          "score": int,          # 0-100
          "status": str,         # "good" | "needs_attention" | "poor"
          "issues": [str, ...],
          "suggestions": [str, ...],
          "missing_places": [{"name": str, "reason": str, "place_type_hint": str, "area_hint": str}, ...],
          "stop_findings": [{"day": int, "stop_number": int, "name": str, "problems": [str], "fixable": bool}, ...],
          "day_findings": [{"day": int, "problems": [str], "fixable": bool}, ...],
          "cost_usd": float,
        }

    stop_findings/day_findings (Dec 24 2026, Gerry: show each finding
    inline under its own stop + a "Fix" button that previews the exact
    change before applying) are a STRUCTURED, redundant view of the same
    data already flattened into issues/suggestions above — issues/
    suggestions stay exactly as before for anything still reading those
    as plain strings. "fixable" means the admin panel can offer a
    deterministic preview-then-confirm action for this finding (re-search
    Places for a stop finding; split the day for an overloaded-day
    finding) — False means it's Gerry's own judgment call with nothing
    safe to auto-compute (day_distance, single_stop_day, Haiku's
    transcript-order findings).

    Status thresholds: good 80-100, needs_attention 50-79, poor under 50.

    Each problematic stop produces exactly ONE issue line combining every
    sub-problem found for it (e.g. "generic name, missing photo") — kept
    compact on purpose so the admin panel doesn't repeat the same stop
    three times over.

    `transcript_text` (Dec 23 2026, Gerry's "AI Check comparing route to
    video") is optional and backward compatible: pass the route's stored
    transcript (database.get_route_transcript) to also run
    _haiku_video_compare_findings — a second, independent Haiku call that
    re-reads the transcript to catch a place generation missed entirely,
    and flags a day whose stop order doesn't make sense. Omit it (or pass
    "") for a route with nothing stored yet — those two checks simply
    don't run, identical to this function's behavior before this param
    existed. `missing_places` is new in the returned dict either way
    (empty list when there's nothing to flag, or when transcript_text
    wasn't given) — unlike every other finding here, a missing place
    isn't a problem with an EXISTING stop, so it doesn't fold into
    `issues`; the admin panel's own "Fix" action (search + add, or
    dismiss) reads directly from this list.

    Never raises. This is a QA aid for the admin, not a gate — the itinerary
    is generated (or shown in the panel) exactly the same whether this
    check succeeds, partially succeeds, or fails outright.
    """
    try:
        det_findings = _deterministic_stop_findings(itinerary)
        day_distance_findings = _day_distance_findings(itinerary)
        single_stop_findings = _single_stop_day_findings(itinerary)
        overloaded_day_findings = _overloaded_day_findings(itinerary, transcript_text)
        centroid_findings = _centroid_outlier_findings(itinerary)
        haiku_findings, cost_usd = _haiku_stop_findings(itinerary)
        missing_places, order_problems, compare_cost_usd = _haiku_video_compare_findings(itinerary, transcript_text)
        cost_usd += compare_cost_usd

        # Merge every per-stop/per-day dict into one — stop_number 0 is
        # never a real stop, so whole-day findings (day_distance,
        # single_stop, overloaded) can't collide with per-stop ones.
        # Dec 24 2026 fix: the three day-level sources used to just
        # OVERWRITE each other at the same (day, 0) key instead of
        # combining — a day that was e.g. both overloaded AND spanned too
        # much distance silently lost whichever finding was merged in
        # first. Now additive, same as centroid/haiku already were below.
        merged: dict = {}
        for key, entry in det_findings.items():
            merged[key] = dict(entry)
        for day_source in (day_distance_findings, single_stop_findings, overloaded_day_findings):
            for key, entry in day_source.items():
                if key in merged:
                    merged[key]["problems"] += entry["problems"]
                    merged[key]["deduction"] += entry["deduction"]
                else:
                    merged[key] = dict(entry)
        for key, entry in centroid_findings.items():
            if key in merged:
                merged[key]["problems"] += entry["problems"]
                merged[key]["deduction"] += entry["deduction"]
            else:
                merged[key] = dict(entry)
        for key, entry in haiku_findings.items():
            if key in merged:
                merged[key]["problems"] += entry["problems"]
                merged[key]["deduction"] += entry["deduction"]
                if "suggestion" in entry:
                    merged[key]["suggestion"] = entry["suggestion"]
            else:
                merged[key] = entry

        # Dec 24 2026 (Gerry: "Fix" button per finding, Confirm before
        # applying anything) — only an overloaded-day finding has a safe,
        # deterministic corrective action: split the day, using the SAME
        # block/bars-to-the-end logic as ai_analyzer.enforce_day_pacing_cap,
        # computed client-side in admin.html (it already has everything
        # it needs in the editor's own DATA object — no extra backend call
        # or cost). day_distance/single_stop_day are explicitly "flag for
        # Gerry's judgment, never auto-fixed" per this module's own
        # docstring, so those never get a fix action even sharing a day
        # with an overloaded-day finding. Every PER-STOP finding (missing
        # coordinates/photo, uncertain match, generic name, centroid
        # outlier) gets the same fix action: re-search Google Places for
        # this stop and let Gerry confirm the right candidate — one
        # mechanism covers every stop-level problem category since all of
        # them boil down to "the matched place might not be right."
        fixable_day_keys = set(overloaded_day_findings.keys())

        issues: list[str] = []
        suggestions: list[str] = []
        stop_findings: list[dict] = []
        day_findings: list[dict] = []
        deduction = 0

        for (day, stop_num), entry in sorted(merged.items()):
            deduction += entry["deduction"]
            if stop_num == 0:
                issues.append(f"Day {day}: {', '.join(entry['problems'])}")
                suggestions.append(entry.get("suggestion") or f"Day {day}: {', '.join(entry['problems'])}")
                day_findings.append({
                    "day": day,
                    "problems": entry["problems"],
                    "fixable": (day, stop_num) in fixable_day_keys,
                })
            else:
                issues.append(f"Day {day}, Stop {stop_num}: '{entry['name']}' — {', '.join(entry['problems'])}")
                if entry.get("suggestion"):
                    suggestions.append(entry["suggestion"])
                else:
                    suggestions.append(f"Fix '{entry['name']}': {', '.join(entry['problems'])}")
                stop_findings.append({
                    "day": day,
                    "stop_number": stop_num,
                    "name": entry["name"],
                    "problems": entry["problems"],
                    "fixable": True,
                })

        # Order problems are day-level, like day_distance/single_stop —
        # just sourced from Haiku's free-text judgment instead of pure
        # math or a structured rule, so there's no safe before/after to
        # compute a "Fix" action from (see _haiku_video_compare_findings'
        # docstring) — shown for Gerry's own review only, same as
        # day_distance/single_stop_day.
        for op in order_problems:
            deduction += 6
            issues.append(f"Day {op['day']}: {op['note']}")
            suggestions.append(f"Review Day {op['day']}'s stop order: {op['note']}")
            day_findings.append({"day": op["day"], "problems": [op["note"]], "fixable": False})

        # Missing places aren't a problem with an existing stop — nothing
        # to point `issues` at yet — so they get their own top-level list
        # instead, still counted against the score.
        deduction += 12 * len(missing_places)

        score = max(0, min(100, 100 - deduction))

        if score >= 80:
            status = "good"
        elif score >= 50:
            status = "needs_attention"
        else:
            status = "poor"

        return {
            "score": score,
            "status": status,
            "issues": issues,
            "suggestions": suggestions,
            "missing_places": missing_places,
            "stop_findings": stop_findings,
            "day_findings": day_findings,
            "cost_usd": round(cost_usd, 6),
        }
    except Exception as e:
        print(f"[QualityCheck] Unexpected error: {e}")
        return {
            "score": 0,
            "status": "poor",
            "issues": [f"AI quality check failed to run: {e}"],
            "suggestions": ["Check the route manually — the automatic check crashed."],
            "missing_places": [],
            "stop_findings": [],
            "day_findings": [],
            "cost_usd": 0.0,
        }
