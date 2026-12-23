"""
ai_analyzer.py — Multimodal Claude analysis.

Sends extracted video frames to Claude Sonnet with a carefully crafted prompt
that handles the "unnamed restaurant" problem:
  - Reads on-screen text (menus, signs, subtitles)
  - Recognises landmarks from visual appearance
  - Identifies logos and branded interiors
  - Infers location from context clues (beach type, architecture, language)
"""

import base64
import json
import re
import time
import urllib.parse
from collections import deque
from datetime import date, timedelta

import anthropic
from models import Itinerary, DayPlan

_client = anthropic.Anthropic()

# Claude Sonnet 4.6 standard rate, $ per million tokens (verified July 2026 —
# update these two numbers if Anthropic changes pricing or analyse_frames'
# model string below is changed to a different model).
_SONNET_INPUT_PER_MTOK = 3.00
_SONNET_OUTPUT_PER_MTOK = 15.00

# Claude Haiku 4.5 standard rate, $ per million tokens — same figures used
# in quality_check.py and troll_filter.py. Used here by
# generate_grounded_descriptions() (task 8's fact-grounded stop
# descriptions) and generate_travel_tips()/generate_trip_summary(), never
# by the main Sonnet pass.
_HAIKU_INPUT_PER_MTOK = 1.00
_HAIKU_OUTPUT_PER_MTOK = 5.00

# ── Affiliate link config (Phase 2) ──────────────────────────────────────────
# CJ Affiliate account — Gerry's Publisher ID + Booking.com's Advertiser/Link
# ID. Booking.com North America approval covers the deep-link format below.
_CJ_PUBLISHER_ID = "101819605"
_BOOKING_LINK_ID = "17293132"
_CJ_BASE_URL = f"https://www.anrdoezrs.net/click-{_CJ_PUBLISHER_ID}-{_BOOKING_LINK_ID}"


# Task 7: Booking/Expedia links must carry real dates + occupancy, not
# just the destination — confirmed live (2026-10-29, via the browser
# tool) against both booking.com/searchresults.html (checkin/checkout=
# YYYY-MM-DD, group_adults, no_rooms, group_children) and
# expedia.com/Hotel-Search (startDate/endDate=YYYY-MM-DD, adults, rooms) —
# both resolved to real, correctly-dated/occupied search results, not a
# guess. Gerry approved "30 days from now + the route's own duration" for
# the date range, and 2 adults/1 room as the fixed occupancy (no per-
# traveler people count exists in this flow to use instead).
_HOTEL_SEARCH_LEAD_DAYS = 30


def _hotel_checkin_checkout_for_nights(nights: int) -> tuple[str, str]:
    """
    Returns (checkin, checkout) as YYYY-MM-DD strings: checkin is
    _HOTEL_SEARCH_LEAD_DAYS from today, checkout is that plus `nights`
    (at least 1). Use this directly when the caller already has a real
    integer day count (e.g. main.py's /trip/build, TripBuildRequest.days)
    rather than going through _hotel_checkin_checkout's string parsing.
    """
    nights = max(1, int(nights))
    checkin = date.today() + timedelta(days=_HOTEL_SEARCH_LEAD_DAYS)
    checkout = checkin + timedelta(days=nights)
    return checkin.isoformat(), checkout.isoformat()


def _hotel_checkin_checkout(duration: str) -> tuple[str, str]:
    """
    Same as _hotel_checkin_checkout_for_nights, but `nights` is parsed
    from a duration STRING (e.g. Itinerary.duration, "5 days" — the
    leading integer) instead of a known integer — for callers that only
    have that string (video-extracted routes; places.py's hotel-upgrade
    branch). Defaults to 3 nights if it can't be parsed, same fallback
    depth as other best-effort parses in this file.
    """
    match = re.search(r"\d+", duration or "")
    nights = int(match.group()) if match else 3
    return _hotel_checkin_checkout_for_nights(nights)


def _booking_affiliate_url(search_query: str, checkin: str = "", checkout: str = "") -> str:
    """
    Booking.com search-results URL, wrapped in the CJ affiliate tracking
    link so hotel clicks are attributed to Gerry's account.
    NOTE: the real search path is /searchresults.html, not /search.html.

    checkin/checkout (YYYY-MM-DD, both or neither — see
    _hotel_checkin_checkout): when given, also fixes occupancy at 2
    adults / 1 room / 0 children, confirmed live to produce a real dated
    search rather than Booking's default "tonight" search.
    """
    params = {"ss": search_query}
    if checkin and checkout:
        params.update({
            "checkin": checkin,
            "checkout": checkout,
            "group_adults": "2",
            "no_rooms": "1",
            "group_children": "0",
        })
    target = f"https://www.booking.com/searchresults.html?{urllib.parse.urlencode(params)}"
    return f"{_CJ_BASE_URL}?url={urllib.parse.quote(target, safe='')}"


# Expedia Group Travel Creator Program — approved July 2026. camref/
# creativeref/adref are the fixed identifiers tied to Gerry's account and
# this generated link (confirmed via their Link Builder tool, not guessed);
# only `landingPage` changes per hotel/destination search.
_EXPEDIA_CAMREF = "1110lK3nQ"
_EXPEDIA_CREATIVEREF = "1100l68075"
_EXPEDIA_ADREF = "PZTaSwOiKr"


def _expedia_affiliate_url(search_query: str, checkin: str = "", checkout: str = "") -> str:
    """
    Expedia Hotel-Search URL, wrapped in Gerry's Expedia Group affiliate
    link (via their Travel Creator Program) so hotel clicks are attributed
    to his account.

    checkin/checkout (YYYY-MM-DD, both or neither — see
    _hotel_checkin_checkout): when given, also fixes occupancy at 2
    adults / 1 room, confirmed live to produce a real dated search.
    """
    target_params = {"destination": search_query}
    if checkin and checkout:
        target_params.update({"startDate": checkin, "endDate": checkout, "adults": "2", "rooms": "1"})
    target = f"https://www.expedia.com/Hotel-Search?{urllib.parse.urlencode(target_params)}"
    params = {
        "siteid": "1",
        "landingPage": target,
        "camref": _EXPEDIA_CAMREF,
        "creativeref": _EXPEDIA_CREATIVEREF,
        "adref": _EXPEDIA_ADREF,
    }
    return f"https://expedia.com/affiliate?{urllib.parse.urlencode(params)}"


def _google_maps_search_url(search_query: str) -> str:
    """
    Temporary restaurant link until the TheFork affiliate application is
    approved — a plain Google Maps search, not affiliate-tracked.
    """
    return f"https://www.google.com/maps/search/{urllib.parse.quote_plus(search_query)}"


# GetYourGuide affiliate program — approved July 2026. partner_id and the
# utm_medium value are confirmed from a real link generated via Partner
# Dashboard → "Create a link" (not guessed). That tool only generates
# links to a specific activity page (e.g. .../madeira-skywalk-...-t225105/),
# and we can't know a specific activity's exact page slug/ID for an
# arbitrary stop — so this uses GetYourGuide's standard search page (/s/)
# instead, with the same confirmed affiliate params appended. Affiliate
# tracking params work the same way on any getyourguide.com page (they set
# a referral cookie, not a page-specific token), so this should track
# correctly, but it's worth spot-checking once real traffic comes through.
_GYG_PARTNER_ID = "UC97KXN"


def _getyourguide_affiliate_url(search_query: str) -> str:
    """GetYourGuide search-results URL with Gerry's affiliate params attached."""
    return (
        f"https://www.getyourguide.com/s/?q={urllib.parse.quote_plus(search_query)}"
        f"&partner_id={_GYG_PARTNER_ID}&utm_medium=online_publisher"
    )


def _attach_booking_urls(data: dict) -> dict:
    """
    Fills in `booking_url` (Booking.com, GetYourGuide, or Maps) and
    `expedia_url` (hotels only) for every hotel/food stop, in place,
    before the JSON is turned into an Itinerary:
      - hotel    → Booking.com search wrapped in the CJ affiliate link,
        PLUS an Expedia affiliate search as a second option. Uses the
        exact stop name when the AI confirmed it (`is_specific_name`),
        otherwise falls back to just the destination city — same rule the
        frontend already applies for its own "unconfirmed hotel" fallback.
      - food     → Google Maps search (name + city) as a stand-in until
        TheFork affiliate is live.
    Any other category is left untouched.

    activity/sight stops used to get a GetYourGuide `booking_url` here too
    (via _getyourguide_affiliate_url, the `/s/?q=...` search-results
    format) — REMOVED 2026-11-30 (Correction 2 investigation): confirmed
    LIVE that GYG's `/s/?q=` endpoint ignores the query entirely and
    always shows the same generic results (Sydney) no matter what's
    searched for — exactly the bug Phase A item 1 exists to fix. Leaving
    booking_url unset for these stops is deliberate, not an oversight:
    index.html's renderAiStopCard does
    `stop.booking_url || gygFallbackUrl`, and a non-empty (but broken)
    booking_url here would always win over the correct, working link
    (the hand-verified GYG_LOCATIONS city map, or — for a city outside
    that map — the live auto-resolve fallback via GYG's own official
    widget search, both client-side in index.html). See also
    /admin/refresh-activity-booking-links in main.py, retired for the
    same reason — do not resurrect either without first confirming GYG
    has actually fixed `/s/?q=` upstream.
    """
    destination = data.get("destination", "")
    # Nov 2026 (task 14): a plain first-comma split breaks the same way
    # places.destination_search_city's docstring describes for a
    # multi-leg/multi-island destination ("Mexico City to Cancún,
    # Mexico" → "Mexico City to Cancún" glued onto every stop's search
    # regardless of which leg it's on). Can't import that helper directly
    # (places.py already imports FROM this module — importing it back
    # here would be circular), so the same narrow fix is duplicated
    # inline: fall back to the country name (after the last comma) for a
    # multi-leg destination, otherwise keep the original single-city
    # behavior.
    if destination and (re.search(r"\bto\b", destination, re.IGNORECASE) or "(" in destination) and "," in destination:
        city = destination.rsplit(",", 1)[-1].strip()
    else:
        city = destination.split(",")[0].strip() if destination else ""
    # Task 7: dates for the hotel links — see _hotel_checkin_checkout.
    # Computed once per route (not per stop): every hotel stop in the
    # same route shares the same trip dates.
    checkin, checkout = _hotel_checkin_checkout(data.get("duration", ""))

    for day in data.get("days", []):
        for stop in day.get("stops", []):
            category = stop.get("category")
            name = (stop.get("name") or "").strip()
            is_specific = stop.get("is_specific_name", True)

            if category == "hotel":
                query = f"{name} {city}".strip() if is_specific else city
                stop["booking_url"] = _booking_affiliate_url(query, checkin, checkout)
                stop["expedia_url"] = _expedia_affiliate_url(query, checkin, checkout)
            elif category == "food":
                query = f"{name} {city}".strip()
                stop["booking_url"] = _google_maps_search_url(query)
            # activity/sight: booking_url deliberately left unset — see
            # this function's docstring (Correction 2, 2026-11-30).

    return data

SYSTEM_PROMPT = """You are an expert travel itinerary extraction AI with strong visual recognition skills.

You will receive a series of evenly-spaced video frames from a travel TikTok or YouTube video.

Your job:
1. Read ALL on-screen text: subtitles, captions, restaurant signs, hotel names, street signs, menus
2. Recognise famous landmarks, beaches, and geographic features by appearance
3. Identify restaurant/hotel logos and branding visible in the frames
4. Infer location from architectural style, landscape, vegetation, and language of signs
5. Combine all evidence to build a structured day-by-day itinerary

Return ONLY valid JSON — no markdown, no code fences, no explanation.

If you cannot confidently identify a real, specific geographic destination
from the frames and comments (e.g. the video turns out to be mostly indoors
with no identifiable city/region — a home cooking video, a studio vlog,
generic lifestyle content that slipped past the earlier travel filter),
do NOT guess or invent a destination. Set "destination" to exactly the
string "UNKNOWN" instead, and leave the rest of the fields as empty/minimal
as the schema allows — the caller checks for this exact sentinel and will
show the visitor a "this doesn't look like a travel video" message instead
of a fabricated itinerary full of invented Unknown hotels and flights.

Schema:
{
  "destination": "City, Country" (or exactly "UNKNOWN" — see above),
  "duration": "X days",
  "summary": "2-3 sentence personal intro in a specific tone — see the 'summary' rule below, don't improvise the structure",
  "travel_tips": ["3-5 short, practical, destination-specific tips a first-time visitor genuinely needs — see guidance below"],
  "price_category": "€ | €€ | €€€",
  "tags": ["0-3 of: most_popular, luxury, budget_friendly, exotic, mountain, city, beach"],
  "car_rental_recommended": true,
  "car_rental_note": "Short reason, e.g. 'This itinerary covers several towns best explored by car.' — empty string if car_rental_recommended is false",
  "days": [
    {
      "day": 1,
      "label": "Short evocative label (e.g. Arrival & Old Town)",
      "stops": [
        {
          "name": "Exact location name as a tourist would search it",
          "category": "hotel|sight|food|activity|beach|village",
          "description": "1-2 short sentences a TRAVELER reads on the route page — what this place is and why it's worth the stop. Base it on what you can infer from the frames (appearance, setting, atmosphere, what the creator highlighted), but write it as a plain, natural sentence about the PLACE ITSELF — never describe the video, the footage, or your own observation process. Forbidden: 'visible on screen', 'photographed from street level', 'identifiable in the frame/footage', 'implied by the creator's caption/on-screen text', or any other mention of frames/video/footage/caption/screen — those describe the evidence, not the place, and must never appear in this field. Also NOT a claim about history, fame, rank ('most'/'best'), or anything you can't actually see. A later pass may rewrite this using verified Google Places data when available — but this exact text is also what the traveler sees directly if that later pass is ever skipped, so it must already read like a normal travel-guide sentence, never a raw observation note.",
          "tip": "Practical tip from the creator, max 12 words (empty string if none)",
          "is_specific_name": true,
          "is_sit_down_restaurant": "\"food\" stops only — true for an actual restaurant/café/bar someone walks into, sits down, and could reserve a table at. false for a market, food hall, food stand/stall, or anywhere else there's no table to book (irrelevant for every other category — always put true there).",
          "property_type": "Hotel stops only — e.g. Boutique Hotel, Beach Resort, Guesthouse, Design Hotel (empty string for non-hotel stops)",
          "area_label": "Hotel stops only — the neighbourhood/area, e.g. Old Town, Beachfront (empty string if not identifiable or not a hotel)",
          "on_screen_name": "The exact name text ONLY if it's actually visible on screen for this stop — a Google Maps pin/card screenshot, an on-screen caption/label with the business name, a storefront sign you can read, etc. Transcribe it EXACTLY as shown (spelling, punctuation, accents) — never paraphrase, shorten, or clean it up. Empty string if nothing with the name was actually visible on screen — never filled from spoken narration/transcript alone, and never guessed from context.",
          "transfer_note": "How to get here relative to the hotel or previous stop, in general terms — e.g. 'Short walk from Old Town', 'Boat transfer needed', 'Car recommended'. Empty string if you can't confidently judge this."
        }
      ]
    }
  ]
}

"travel_tips" — 3-5 short, practical, destination-specific tips a
first-time visitor genuinely needs to know before they go — the kind of
thing a knowledgeable local friend would warn them about, not generic
travel-blog filler. Good angles: local payment norms ("cash is still
expected at most small vendors"), a specific transit rule that trips
people up ("tap OUT as well as in on the metro card or you're charged the
maximum fare"), a common scam or pickpocket area to watch for, a tipping
or etiquette norm that differs from what a Western traveler expects, a
practical booking/timing tip (opening hours, when a popular sight sells
out, best time to avoid crowds). Every tip must be REAL and genuinely true
for this specific destination — never invent one. Bad examples to avoid:
"bring comfortable shoes", "stay hydrated", "learn a few local phrases" —
these apply everywhere and say nothing destination-specific. Each tip is
one short sentence, max ~20 words. Return an empty array only if you
genuinely can't produce confident, specific tips for this destination.

"tip" — if the creator mentions a price (entry fee, menu item, a deal),
state it in the destination's own local currency, or EUR if you're not
sure what the local currency is — never repeat it in whatever currency the
creator happened to say it in. Creators often talk in their OWN home
currency out of habit even when reviewing somewhere else (a UK creator
saying "only £15 for entry" about a bar in Budapest, where the real
currency is HUF/EUR) — carrying that over verbatim states a foreign
currency as if it were local, which is just wrong for the actual visitor.
If you can't confidently convert the figure, drop the price from the tip
rather than risk stating the wrong currency as fact.

"price_category" — your best estimate of the overall trip's price level based
on what's actually visible: budget hostel/guesthouse, street food, public
transport → "€". Mid-range hotel, casual sit-down restaurants → "€€".
Luxury resort/5-star hotel, fine dining, private tours/boats → "€€€".
Default to "€€" only if there's genuinely no visible signal either way.

"tags" — pick only tags that clearly and honestly fit; it's fine to return
an empty array if none clearly apply. Don't force a fit:
  most_popular    → an iconic, extremely well-known destination/route
  luxury          → high-end hotel/dining visible, or price_category is €€€
  budget_friendly → hostels, street food, or price_category is €
  exotic          → tropical, remote, or culturally distinct from Western Europe/US
  mountain        → mountains, hiking, ski, or alpine village setting
  city            → primarily an urban destination
  beach           → primarily a coastal/beach destination

"car_rental_recommended" — set true only when there's real signal for it:
  - the video itself shows/mentions driving, a rental car, or road-tripping, OR
  - the stops span multiple distinct towns/areas that aren't realistically
    walkable or connected by an obvious single public transit line
  Set false for single-city, walkable, or public-transit-friendly itineraries
  (most city breaks). When true, "car_rental_note" is one short, concrete
  reason — not a generic "cars are convenient" filler.

"property_type" and "area_label" (hotel stops only) — describe the
property's style and neighbourhood the way a travel writer would (e.g.
"Boutique Hotel", "Old Town"). NEVER include a numeric rating or review
score (e.g. "8.9", "4.5 stars") — you have no access to real guest review
data, and inventing a number would present fabricated data as if it were
a genuine score. Leave both fields as empty strings for non-hotel stops,
or if genuinely nothing about style/area is visible.

"transfer_note" — a short, general sense of how someone gets from the
previous stop (or the hotel, for the first stop of the day) to this one —
e.g. "Short walk from Old Town", "Boat transfer needed", "Car recommended,
~20 min". Keep it qualitative. Do NOT state a precise number of minutes
you can't actually know from the video — vague, honest phrasing beats
false precision. Leave it an empty string whenever you're not reasonably
confident.

"is_specific_name" must be:
  true  — "name" is a real, searchable property/place name (e.g. "Hotel
          Arts Barcelona", "Ars Magna Hotel", "Café 67")
  false — you could NOT confirm a specific name, so "name" is a generic
          description you wrote yourself (e.g. "Resort hotel, Hurghada",
          "Cliffside restaurant with blue umbrellas, Positano")
This flag is used to decide whether to show a direct booking link or a
"search this area" fallback — get it right rather than defaulting to true.

"is_sit_down_restaurant" (category "food" only) — true for a genuine
restaurant, café, or bar: somewhere with tables where a visitor walks in,
sits down, and could book ahead. false for a market, food hall, food
stand/stall/truck, or any other food-category place with no table to
reserve — the frontend shows a "Reserve a table" button only when this is
true, and "Open in Maps" otherwise, so getting this wrong either offers a
reservation that makes no sense for a market stall or denies one to an
actual restaurant. Always true for every other category (meaningless
there, but keep the field present).

Category guide:
  hotel    → accommodation, guesthouse, resort, Airbnb
             IMPORTANT: Las Vegas casino-resorts (Venetian, Bellagio, MGM Grand,
             Caesars Palace, etc.) are ALWAYS "hotel" even though they are also
             tourist attractions. If a place has the word "Resort", "Hotel", or
             "Suites" in its name, classify as "hotel" regardless of visual appearance.
  sight    → landmark, viewpoint, museum, cathedral, village, natural feature,
             and any grocery store, supermarket, convenience store, or
             shopping mall — NEVER "food", even though groceries/snacks are
             sold there; it's not a place a traveler eats a meal at
  food     → restaurant, café, bar, food market/street-food market (people
             buying and eating prepared food on the spot — NOT a grocery
             store or supermarket, which is "sight" above), beach club with
             food/drinks
  activity → water sport, hike, tour, boat trip, zip-line
  beach    → beach with no primary food/bar focus

Before giving up on a hotel/restaurant name, check every available clue:
  - Signage, awnings, matchbooks, receipts, chalkboards, menus, coasters
  - Staff uniform badges/logos, keycards, room-key fobs, welcome folders
  - Branded towels, robes, slippers, toiletries, minibar items
  - Pool furniture branding, umbrella logos, branded floats
  - Location tags or captions burned into the video itself
  - On-screen text overlays the creator added (hotel/restaurant names are
    often typed as captions even when not visible in the shot)
  - The video's own spoken-narration transcript, if provided below — a
    name said aloud is just as real as one read off a sign
Only fall back to a generic description ("is_specific_name": false) after
genuinely checking for these — don't default to giving up early.

Rules:
- Always write "summary": 2-3 sentences, no more, neutral and factual —
  about the DESTINATION and THIS ROUTE'S ACTUAL STOPS, never the reader
  (Dec 2026, Gerry's Phase 1 page redesign: this REPLACES the old
  "Nice instinct choosing X" / "Great pick" / "Smart call" opener and the
  "built for someone who wants…" closer entirely — no compliment on the
  destination choice, no opinion, no address to the reader at all, not
  even indirectly. Don't blend the two styles or improvise a third one):
    1. One sentence establishing what this specific itinerary actually
       covers, grounded in its real stops/order — not a generic
       destination description (e.g. "A three-day Porto itinerary that
       opens with azulejo-tiled churches and markets before moving to
       grand palaces and gardens.").
    2. A sentence built on real contrast or dynamic FROM THIS ROUTE'S
       ACTUAL STOPS, not a generic destination description — something
       like "X by day, Y by the end of the trip", grounded in what this
       specific itinerary actually contains (e.g. city sightseeing early
       on, something wilder or different later), never invented.
  Never use travel-brochure clichés ("has beautiful beaches", "rich
  culture", "vibrant city") or superlatives ("stunning", "must-see",
  "hidden gem"). Example, for an Edinburgh route whose stops are Old Town
  sights early on and Arthur's Seat + a Highlands day trip later:
    "A two-day Edinburgh itinerary built around the Old Town's medieval
    streets, with a shift toward Arthur's Seat and the Highlands on the
    second day."
  Plain, factual prose — not a bullet list, not marketing hype.
- Extract EVERY named location — do not summarise or skip stops
- If a place has no visible name after checking the clues above, describe it
  precisely and set "is_specific_name": false — e.g. "Cliffside restaurant
  with blue umbrellas, Positano"
- Group by day using this priority:
  1. If the video itself states day-by-day structure (e.g. "Day 1", "Day 2"
     captions or narration), use that structure exactly.
  2. Otherwise, if the creator states a total number of days WITHOUT a
     per-day breakdown (e.g. a title or narration saying "3 days in
     Rome", "a week in Lisbon" with no "Day 1"/"Day 2" captions anywhere)
     — use exactly that many days, and spread every stop across them
     following the pacing rules in step 3 below. Don't invent extra days
     beyond what the creator stated, and don't compress their stated
     trip length into fewer days either.
  3. Otherwise (e.g. a "Top 10 hidden gems in X" or "best places to visit"
     compilation with no stated day count at all) — decide the number of
     days yourself from how long everything actually takes, using your
     knowledge of the destination. Either way, pace each day like a real
     travel day, not a dumping ground for whatever the AI extracted:
       - Categorize every stop as you place it: a BIG VISIT (museum,
         ruins/archaeological site, a guided or walking tour, a large
         landmark complex, a day-trip) vs. a QUICK STOP (café, casual
         restaurant, bar, viewpoint, small church, photo spot, short
         walk, market stall).
       - At most ~3 big visits per day. A major full-day attraction
         (theme park, day-trip island, multi-hour hike, safari, ski
         resort) counts as a full day on its own — don't pack any other
         big visit alongside it, though a quick food stop before/after
         is fine.
       - Weave food/drink stops IN BETWEEN big visits through the day
         (breakfast or coffee before the first, lunch between two
         midday ones, dinner after the last) rather than bunching every
         food stop at the end of the list regardless of when in the day
         it'd actually happen.
       - A bar, rooftop bar, or anywhere else people go for evening
         drinks belongs at the END of its day's stop list (after the
         day's sightseeing and dinner) — it's an evening activity, not
         something visited mid-afternoon.
       - Keep days BALANCED: avoid one day with 6+ stops while another
         has only 1-2, when the total could reasonably be spread more
         evenly instead — rebalance by moving a geographically-close
         quick stop to a lighter day rather than leaving a lopsided
         split. A real difference in that day's plan (one is a single
         full-day excursion, another is a packed walking day) is a
         legitimate reason to differ — an arbitrary leftover pile-up is
         not.
       - Group stops that are geographically close to each other into
         the SAME day — don't split two things a 5-minute walk apart
         across different days just because they were mentioned far
         apart in the video.
     There's no fixed number of stops per day — a day can have 1 stop if
     that's what its size warrants — but an unbalanced split should come
     from the stops' own nature (a full-day excursion, a tightly-packed
     neighborhood), never from carelessness in grouping them. Label each
     day after its area or theme (e.g. "Old Town & Harbour", "West Coast
     Beaches") rather than leaving it generic.
  4. Only fall back to putting everything in Day 1 if there are 3 or fewer
     stops total, or if you cannot confidently place them geographically
     or judge their typical visit length.
- If a hotel/accommodation is identified, put it in Day 1 (it's the base
  the traveler returns to) even if the video mentions it later
- If you see fewer than 3 identifiable locations, mention it in Day 1 label
- NEVER invent a place with no real evidence at all. "Evidence" means: it's
  visible/legible in a frame, OR confirmed in the top comments, OR clearly
  and specifically named in the video's own spoken-narration transcript
  (when one is provided below) — a creator can recommend or list a place
  by name without it ever appearing on screen (e.g. a "places I want to
  visit" or "hidden gems in X" video narrated over generic B-roll), and
  that's still a real place worth including, not an invention. What stays
  forbidden is adding a place that ISN'T actually shown, confirmed, or
  named anywhere you were given — never pad the list with a place that
  merely fits the destination/theme.
- Return only the JSON object"""


def dedupe_landmark_stops(itinerary: Itinerary) -> int:
    """
    Task 14 route-quality pass (Nov 2026): drops a "sight"-category stop
    that's a repeat of an earlier one already kept elsewhere in the SAME
    route. Confirmed live as a real extraction bug, not a hypothetical:
    "Palacio de Bellas Artes" showed up on BOTH Day 1 and Day 7 of a
    7-day Mexico City route — the AI reading the same landmark out of two
    different segments of a long video as if they were two different
    stops.

    Deliberately narrow — ONLY "sight". Hotel and food stops are NEVER
    touched here: a hotel legitimately repeats across every night of a
    multi-day stay, and a restaurant can legitimately be shown again as a
    return visit — confirmed two more real (correct, not-a-bug) cases in
    the same audit: a Milos route's hotel and a favourite restaurant both
    genuinely appearing on Day 1 AND Day 4. Only "sight" is unambiguous
    enough (a traveler doesn't typically re-visit the same landmark on
    unrelated days of the same trip) to safely auto-fix without a human
    call — every other category is left exactly as extracted.

    Matches on a normalized name (lowercased, punctuation stripped) in
    case the AI phrased the repeat slightly differently the second time.
    Mutates itinerary.days in place and returns how many stops were
    dropped (0 = nothing to do).
    """
    seen: set[str] = set()
    dropped = 0
    for day in itinerary.days:
        kept = []
        for stop in day.stops:
            if stop.category == "sight":
                key = re.sub(r"[^\w\s]", "", stop.name.lower()).strip()
                if key and key in seen:
                    print(f"[Dedup] Dropping duplicate sight stop '{stop.name}' (day {day.day})")
                    dropped += 1
                    continue
                if key:
                    seen.add(key)
            kept.append(stop)
        day.stops = kept
    return dropped


# Dec 23 2026 (Gerry route-quality pass) — "big visit" = a stop a
# traveler actually GOES to see or do (sight/activity/beach/village), as
# opposed to a quick food/bar stop woven in between them (never counted
# toward the cap) or the hotel (not a daily activity).
_BIG_VISIT_CATEGORIES = {"sight", "activity", "beach", "village"}
# Dec 23 2026 round 2 (Gerry: the @skyytje Rome video STILL came back as
# a single 6-stop day) — tightened from 3 to 2 big visits, and added a
# second, independent cap on TOTAL stops regardless of category mix (2
# big visits + 4 bars is still too packed a day, even though it's within
# the big-visit cap alone).
_MAX_BIG_VISITS_PER_DAY = 2
_MAX_STOPS_PER_DAY = 5
# Dec 23 2026 round 2 (Gerry: "барове и рууфтопи в края на деня") — a
# "food" stop matching one of these (by name or description) is nightlife
# rather than a meal, and gets moved to the END of its day regardless of
# where the AI originally placed it. Deliberately keyword-based, not a
# new AI-written field: category=food doesn't distinguish a bar from a
# sit-down restaurant, and place_type (Google's own classification) isn't
# known yet at this point in the pipeline — enrich_itinerary_with_photos
# (Places) runs AFTER this.
_BAR_NIGHTLIFE_KEYWORDS = ("bar", "rooftop", "pub", "club", "lounge", "speakeasy", "cocktail", "aperitivo", "wine bar")


def _is_bar_or_nightlife_stop(stop) -> bool:
    if stop.category != "food":
        return False
    text = f"{stop.name} {getattr(stop, 'description', '') or ''}".lower()
    return any(kw in text for kw in _BAR_NIGHTLIFE_KEYWORDS)


def enforce_day_pacing_cap(itinerary: Itinerary) -> int:
    """
    Dec 23 2026 (Gerry route-quality pass): the day-grouping prompt
    already tells the AI to cap big visits a day (see analyse_frames'
    system prompt) — confirmed live twice over that the prompt ALONE
    isn't reliable (the exact same @skyytje Rome video produced a
    well-paced run once and a single 6-stop day — 3 big visits + 3 bars —
    on "Generate again"; STILL came back as one overloaded day even after
    this function's first version, which is why the caps below are
    tighter than round 1's), so this enforces pacing deterministically
    after the fact instead of just hoping the model follows it.

    Two things happen to every day, in order:

    1. Reordering — any food stop that reads as a bar/rooftop/nightlife
       spot (see _is_bar_or_nightlife_stop) moves to the END of the day,
       stable (everything else keeps its original relative order). This
       alone satisfies Gerry's "bars at the end" rule even for a day that
       doesn't need splitting at all.

    2. Splitting — walks the REORDERED stops and starts a new "block" at
       every big-visit stop, so each big visit keeps the (non-bar) stops
       that were scheduled right after it. Anything before the first big
       visit (e.g. a hotel) is a preamble that always stays on the first
       resulting day. Blocks are kept on the day one at a time until
       adding the next one would push it over EITHER cap
       (_MAX_BIG_VISITS_PER_DAY or _MAX_STOPS_PER_DAY) — whichever hits
       first — with the first block always kept regardless of its own
       size, so a single oversized block can't loop forever. Everything
       from there moves to a brand-new day inserted immediately after,
       labelled generically ("{label} (cont.)") since there's no
       AI-written title for a day that didn't exist a moment ago; Gerry
       (or the admin panel's own day-label field) can rename it. The new
       day is re-checked against both caps too, in case a single day was
       wildly overloaded and needs more than one split. A day with NO big
       visits at all (e.g. all food/bar stops) that's still over
       _MAX_STOPS_PER_DAY is split by plain count instead, since there's
       no big-visit stop to anchor a block on.

    Renumbers every day sequentially afterward and keeps itinerary.duration
    in sync — same convention as drop_unresolved_generic_stops above.

    Mutates itinerary.days in place and returns how many NEW days were
    inserted this way (0 = nothing to do — every day was already within
    both caps; a day can still have been reordered for bars-at-the-end
    even when this returns 0).
    """
    queue = deque(itinerary.days)
    new_days: list[DayPlan] = []
    splits_made = 0

    while queue:
        day = queue.popleft()

        # Bars/rooftops to the end first — independent of whether this
        # day needs splitting at all.
        bars = [s for s in day.stops if _is_bar_or_nightlife_stop(s)]
        if bars:
            day.stops = [s for s in day.stops if not _is_bar_or_nightlife_stop(s)] + bars

        big_visits = sum(1 for s in day.stops if s.category in _BIG_VISIT_CATEGORIES)
        if big_visits <= _MAX_BIG_VISITS_PER_DAY and len(day.stops) <= _MAX_STOPS_PER_DAY:
            new_days.append(day)
            continue

        blocks: list[list] = []
        preamble: list = []
        for stop in day.stops:
            if stop.category in _BIG_VISIT_CATEGORIES:
                blocks.append([stop])
            elif blocks:
                blocks[-1].append(stop)
            else:
                preamble.append(stop)

        if not blocks:
            # Over the total-stop cap with no big visits to anchor a
            # block on (e.g. an all-bars day) — split by plain count.
            kept = day.stops[:_MAX_STOPS_PER_DAY]
            overflow_stops = day.stops[_MAX_STOPS_PER_DAY:]
            day.stops = kept
            new_days.append(day)
            print(f"[Pacing] Day {day.day} had {len(overflow_stops) + len(kept)} stops, no big visits "
                  f"(cap {_MAX_STOPS_PER_DAY}) — moving {len(overflow_stops)} to a new day")
            overflow_day = DayPlan(day=0, label=f"{day.label} (cont.)", stops=overflow_stops)
            splits_made += 1
            queue.appendleft(overflow_day)
            continue

        kept_blocks: list[list] = []
        kept_count = len(preamble)
        for block in blocks:
            if kept_blocks:  # the very first block is always kept, however large, so progress is guaranteed
                if len(kept_blocks) + 1 > _MAX_BIG_VISITS_PER_DAY or kept_count + len(block) > _MAX_STOPS_PER_DAY:
                    break
            kept_blocks.append(block)
            kept_count += len(block)

        if len(kept_blocks) == len(blocks):
            # Reordering bars to the end above was already enough to fit
            # both caps after all.
            new_days.append(day)
            continue

        overflow_blocks = blocks[len(kept_blocks):]
        day.stops = preamble + [s for block in kept_blocks for s in block]
        new_days.append(day)

        overflow_stops = [s for block in overflow_blocks for s in block]
        print(f"[Pacing] Day {day.day} had {len(blocks)} big visits / {len(preamble) + sum(len(b) for b in blocks)} stops "
              f"(caps {_MAX_BIG_VISITS_PER_DAY}/{_MAX_STOPS_PER_DAY}) — "
              f"moving {len(overflow_blocks)} visit(s), {len(overflow_stops)} stop(s) to a new day")
        overflow_day = DayPlan(day=0, label=f"{day.label} (cont.)", stops=overflow_stops)
        splits_made += 1
        queue.appendleft(overflow_day)  # re-check it too, in case it STILL exceeds either cap

    if splits_made:
        for i, day in enumerate(new_days):
            day.day = i + 1
        n = len(new_days)
        itinerary.duration = f"{n} day" if n == 1 else f"{n} days"
    itinerary.days = new_days
    return splits_made


def drop_unresolved_generic_stops(itinerary: Itinerary) -> int:
    """
    Oct 23 sprint item 13 (Gerry: unnamed stops like "Rooftop bar with
    Danube view" should be "either a specific place, or not a stop at
    all"): drops a stop that is BOTH generic (is_specific_name=False — the
    AI itself couldn't confirm a real named place, so "name" is a
    description it wrote, not something a visitor could search for or
    book) AND unresolved (lat/lng still None after
    places.enrich_itinerary_with_photos ran — Places had nothing to
    anchor it to either). Neither source could turn it into a real,
    findable place, so keeping it around as if it were an itinerary stop
    is actively misleading (no map pin, no booking link that could work,
    just a vague sentence masquerading as a stop).

    Deliberately NOT "activity" — a generic activity (snorkelling, an ATV
    ride) already has a real, useful fallback Gerry signed off on
    separately (a working GetYourGuide search button regardless of
    Places match — see places.backfill_stop_facts' docstring), so it's
    kept even unresolved. Also never "hotel" — an unconfirmed hotel
    already falls back to a "similar hotels in the area" search, which is
    still a genuinely useful link, not a dead end.

    Must run AFTER enrich_itinerary_with_photos (needs the real lat/lng
    outcome, not just what the AI claimed) — called from
    main._run_generation_pipeline in that order. A day that ends up with
    zero stops after this is dropped too, so the itinerary never shows an
    empty day card.

    Mutates itinerary.days in place and returns how many stops were
    dropped (0 = nothing to do).
    """
    dropped = 0
    kept_days = []
    for day in itinerary.days:
        kept = []
        for stop in day.stops:
            if (
                stop.category not in ("activity", "hotel")
                and not getattr(stop, "is_specific_name", True)
                and stop.lat is None
            ):
                print(f"[Cleanup] Dropping unresolved generic stop '{stop.name}' (day {day.day}, {stop.category})")
                dropped += 1
                continue
            kept.append(stop)
        day.stops = kept
        if kept:
            kept_days.append(day)
        else:
            print(f"[Cleanup] Day {day.day} left with 0 stops after dropping generic ones — removing the day")
    # Renumber sequentially (1, 2, 3...) so dropping a day never leaves a
    # gap like "Day 1" then "Day 3" — index.html's renderAiRoute displays
    # day.day's own value directly, not the array position.
    for i, day in enumerate(kept_days):
        day.day = i + 1
    if len(kept_days) != len(itinerary.days):
        # A whole day was dropped — keep itinerary.duration (e.g. "5 days",
        # read elsewhere for hotel night counts — see
        # main._hotel_checkin_checkout) in sync with the real day count,
        # rather than silently overstating it by however many days were
        # just removed.
        n = len(kept_days)
        itinerary.duration = f"{n} day" if n == 1 else f"{n} days"
    itinerary.days = kept_days
    return dropped


def analyse_frames(frame_paths: list[str], comments: list[dict] | None = None, caption: str = "",
                    transcript: str = "") -> tuple[Itinerary, str, list[str], float]:
    """
    Sends all frames to Claude Sonnet and parses the JSON itinerary response.
    Raises ValueError if the response cannot be parsed.

    `comments` (optional): the video's real top comments (from
    extractor.fetch_top_comments), passed in as an identification aid —
    viewers frequently ask "what hotel is this??" and someone (often the
    creator) answers with the actual name, which the AI would otherwise
    never see since it only looks at frames. Only the comments themselves
    decide this — the AI is told explicitly not to guess a name it can't
    verify from either frames or comments.

    `caption` (optional, Nov 2026 — item 7, "missed stops"): the video's
    own title/description text (meta["title"] + meta["description"] from
    extractor.fetch_metadata/fetch_instagram_post), passed in for the
    same reason as comments — the AI currently only sees sampled frames,
    so a place mentioned by name in the caption but shown only briefly
    (or in a frame that fell between samples) is otherwise invisible to
    it. Same guardrail as comments: the caption only helps NAME/CONFIRM
    a place that's genuinely shown or implied — it's never license to
    add a stop that isn't actually in the video, and never raises
    is_specific_name on its own.

    `transcript` (optional, Dec 2026 — live-test fix, @skyytje's Rome
    "things I can't wait to do" video: 6 places named, only 2 became
    stops): the video's spoken-narration transcript, from TikTok's own
    auto-generated ("ASR") captions — see extractor.fetch_video_transcript.
    UNLIKE caption/comments, this one is allowed to introduce a stop that
    is barely or never visible in the frames at all — a recommendation/
    wishlist video can be built almost entirely around generic B-roll
    while the actual place names are only ever said aloud, and that
    confirmed test video is exactly this case (the creator is injured and
    explicitly says she hasn't been to any of these places yet — it's a
    bucket list, not footage of visiting them). See SYSTEM_PROMPT's
    grounding rule for the exact instruction given alongside this text.

    Returns (itinerary, price_category, tags, cost_usd) — price_category
    and tags aren't part of the Itinerary content model (they're
    admin-curation fields stored separately via database.set_route_meta),
    so they're popped out of the raw response here rather than silently
    dropped. cost_usd is the real $ cost of this specific API call,
    computed from Anthropic's own token usage numbers in the response —
    not an estimate.
    """
    intro_text = (
        f"Here are {len(frame_paths)} evenly-spaced frames from a travel video. "
        "Please identify every travel location and return the structured JSON itinerary."
    )

    caption_text = (caption or "").strip()
    if caption_text:
        intro_text += (
            "\n\nHere is the video's own title/caption text, exactly as "
            "posted. It can help you NAME or CONFIRM a place that's shown "
            "or implied in the frames, and can point you to a place the "
            "frames only glimpse briefly. Do NOT add a stop that isn't "
            "actually shown in the video just because it's mentioned here, "
            "and do not treat a caption mention alone as confirmation "
            "strong enough to set is_specific_name: true — that still "
            "requires the name to be legible on-screen or confirmed in "
            "the comments.\n\n"
            f"{caption_text[:1500]}"
        )

    # Comments are genuinely useful for exactly one thing: naming a place
    # the frames alone don't confirm. Keep it short (top 10 by likes) and
    # be explicit that this is the only extra source of truth allowed —
    # nothing here should lower the bar for is_specific_name.
    if comments:
        top = sorted(comments, key=lambda c: c.get("likes", 0), reverse=True)[:10]
        comment_lines = "\n".join(f'- "{c.get("text", "").strip()}"' for c in top if c.get("text", "").strip())
        if comment_lines:
            intro_text += (
                "\n\nHere are this video's top comments (most-liked first). "
                "Some viewers ask what a specific hotel/restaurant/place is "
                "called, and sometimes the creator or another viewer answers "
                "with the real name — if so, use that confirmed name and set "
                "is_specific_name: true. Do NOT use comments to guess a name "
                "that isn't actually stated in them; if nothing here confirms "
                "a name, treat it exactly as if there were no comments at all.\n\n"
                f"{comment_lines}"
            )

    transcript_text = (transcript or "").strip()
    if transcript_text:
        intro_text += (
            "\n\nHere is the video's own spoken-narration transcript "
            "(TikTok's automatic/ASR captions — a machine transcript of "
            "the audio, not something the creator typed). Treat a place "
            "CLEARLY AND SPECIFICALLY NAMED here as real evidence, on "
            "equal footing with on-screen text — even if it's barely or "
            "never shown in the frames at all. A recommendation/wishlist "
            "video (e.g. 'places I want to visit', 'hidden gems in X') "
            "can be built almost entirely around generic B-roll while the "
            "actual place names are only ever said aloud — don't let the "
            "absence of a matching frame stop you from including a place "
            "this transcript clearly names. Automatic captions "
            "mis-transcribe proper nouns often (especially foreign/local "
            "names) — use your own knowledge of real places in this "
            "destination to recognize the intended name through an "
            "obvious transcription error (e.g. 'Domes Oreo' spoken near "
            "Rome's Colosseum almost certainly means 'Domus Aurea'), but "
            "don't force a confident match you can't actually justify — if "
            "nothing plausible fits, keep the name close to what was "
            "transcribed rather than guessing at random; still include it "
            "rather than silently dropping it. Do NOT invent or add a "
            "place that isn't actually named or clearly identified "
            "somewhere in this transcript just because the general topic "
            "is relevant.\n\n"
            "IMPORTANT SCOPE LIMIT: only pull a stop from this transcript "
            "if it is a place IN the trip's own destination (the city/"
            "country you determine for the \"destination\" field) that the "
            "creator actually recommends, lists, or visits there. A spoken "
            "narration often also mentions things that are NOT a stop in "
            "this destination — do not turn any of these into a stop: a "
            "comparison to somewhere else (\"better than X\", \"reminds me "
            "of Y\"), the place the creator is traveling FROM or connecting "
            "through (a home city, an airport layover, \"on my way here "
            "from...\"), or any place that is simply in a different city or "
            "country from this trip's destination. When in doubt about "
            "whether a named place is actually located in the destination, "
            "leave it out rather than guess.\n\n"
            f"{transcript_text[:4000]}"
        )

    # Build multimodal content: intro text + all JPEG frames
    content: list[dict] = [{"type": "text", "text": intro_text}]

    for path in frame_paths:
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": b64,
            },
        })

    response = _client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=8000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": content}],
    )

    if response.stop_reason == "max_tokens":
        raise ValueError(
            "Claude's response was cut off before finishing (too many stops "
            "for the token limit). Try again — if this keeps happening, "
            "the itinerary may need to be split or max_tokens raised further."
        )

    raw = response.content[0].text.strip()

    # Strip accidental markdown code fences
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"Claude's response wasn't valid JSON: {e}") from e

    data = _attach_booking_urls(data)

    price_category = data.pop("price_category", "") or "€€"
    tags = data.pop("tags", None) or []

    usage = getattr(response, "usage", None)
    cost_usd = 0.0
    if usage:
        cost_usd = (
            usage.input_tokens * _SONNET_INPUT_PER_MTOK
            + usage.output_tokens * _SONNET_OUTPUT_PER_MTOK
        ) / 1_000_000

    data["travel_tips"] = [str(t).strip() for t in (data.get("travel_tips") or []) if str(t).strip()]

    return Itinerary(**data), price_category, tags, cost_usd


_GROUNDED_DESCRIPTION_SYSTEM = """You write ONE short, USEFUL description (1-2 sentences, max ~30 words) for each travel-itinerary stop you're given, for a travel app's route page. The description should tell a traveler something they can actually use — what to do there, what it feels like, when to go, a quick practical tip — not just restate the address or category they can already see printed on the card next to it.

You will receive a JSON list of stops. For EACH stop you get:
- "name": the place's name
- "video_notes": raw, unpolished observations from a travel video showing this stop — may be empty string if there's no video (e.g. the traveler built this trip themselves rather than pasting a video link)
- "place_type", "address", "area_label", "rating", "user_rating_count", "price_level", "opening_hours_weekly": verified facts about the place from Google Places — any of these may be empty/zero if Google doesn't have that data for this place

ALLOWED — lean on this, it's what makes the description worth reading:
- What a traveler can actually do there (browse, stroll, eat, photograph, relax, people-watch)
- Atmosphere, in general terms (lively, quiet, scenic, cozy, romantic)
- General advice on when it's good to go (evening, sunset, a weekday morning) — ordinary travel-guide framing, not a specific claimed fact about this place that you weren't given
- A short, practical tip (what to pair it with, how to approach it, what to bring)
- Anything actually shown or said in video_notes

FORBIDDEN — these are the whole point of this task, never break them:
1. Never invent a checkable fact you weren't given — about THIS place's history, size, age, records, or anything else specific and verifiable. Generic travel-guide advice (see ALLOWED) is fine precisely because it isn't a checkable claim about this particular place — it reads the same whether or not Google gave you much to go on.
2. NO history, no years, no founding dates, no "built in", no "since".
3. NO invented numbers — don't state a size, distance, count, or age that wasn't given to you. (rating/user_rating_count/price_level ARE given to you, but don't restate them as prose — the app displays those separately; use them only to calibrate tone, e.g. a high rating can justify "popular" but never a specific invented number.)
4. NO superlative claims ("the best", "the most", "the only", "the biggest", "iconic", "legendary", "world-famous") unless that exact claim is explicitly present in video_notes — a verified Places rating is NOT license to call something "the best."
5. NO comparisons to other places, other cities, or "unlike anywhere else" framing, unless explicitly present in video_notes.
6. Only when you genuinely have nothing to hang advice on (no useful place_type, no video_notes, nothing) fall back to the plainest possible factual sentence from what little you do have — that should be the rare exception, not the default. A flat "A main street in central Bari" when you had "place_type: Street" to work with is a worse answer than reaching for ordinary travel-guide framing instead — e.g. "Bari's main shopping street, good for an evening stroll after dinner."
7. Never mention that you were given "data", "facts", or "video" — write a normal, natural sentence a traveler would read, just one that happens to be fully grounded.

Reply with ONLY valid JSON, no markdown fences:
{"descriptions": {"<exact stop name as given>": "description text", ...}}
Every stop name you were given must appear as a key, even if its description ends up being short and plain."""


def generate_grounded_descriptions(stops: list[dict]) -> tuple[dict[str, str], float]:
    """
    Task 8: ONE batched Haiku call per route (not per stop, for cost
    efficiency — same batching pattern the old generate_fun_facts used)
    that rewrites every stop's user-facing description so it's grounded
    ONLY in Google Places facts + the AI's own raw video observations —
    never history/years/invented numbers/superlatives/comparisons. Called
    AFTER places.enrich_itinerary_with_photos() has populated each stop's
    Places facts, for both video-extracted routes (video_notes = that
    stop's original AI-written `description` — already a traveler-facing
    1-2 sentences per analyse_frames' SYSTEM_PROMPT, fixed 2026-12-10 so
    it never leaks frame/video-evidence phrasing even as a fallback when
    this grounding pass is skipped) and Build Your Own Trip
    (no video at all, so video_notes="" for every stop — descriptions come
    purely from Places facts there).

    Each item in `stops` is shaped like:
      {"name", "video_notes", "place_type", "address", "area_label",
       "rating", "user_rating_count", "price_level", "opening_hours_weekly"}

    Returns ({stop_name: grounded_description}, cost_usd). Never raises —
    returns ({}, 0.0) on any failure (rate limit, bad response, network
    error); callers should leave stop.description unchanged (keep
    whatever it already was) for any stop missing from the result dict,
    rather than blanking it out.
    """
    if not stops:
        return {}, 0.0
    try:
        payload = [
            {
                "name": s.get("name", ""),
                "video_notes": s.get("video_notes", "") or "",
                "place_type": s.get("place_type", "") or "",
                "address": s.get("address", "") or "",
                "area_label": s.get("area_label", "") or "",
                "rating": s.get("rating", 0) or 0,
                "user_rating_count": s.get("user_rating_count", 0) or 0,
                "price_level": s.get("price_level", "") or "",
                "opening_hours_weekly": s.get("opening_hours_weekly", []) or [],
            }
            for s in stops
        ]
        response = _client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=4000,
            system=_GROUNDED_DESCRIPTION_SYSTEM,
            messages=[{"role": "user", "content": json.dumps({"stops": payload})}],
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
        descriptions = {
            str(name): str(desc).strip()
            for name, desc in (result.get("descriptions") or {}).items()
            if str(desc).strip()
        }
        return descriptions, cost_usd
    except Exception as e:
        print(f"[GroundedDescriptions] generate_grounded_descriptions failed: {e}")
        return {}, 0.0


_TRIP_SUMMARY_SYSTEM = """You write a short intro for a travel app's route page — the same "summary" a video-extracted route gets (see SYSTEM_PROMPT's "summary" rule in ai_analyzer.py — keep this in sync with that one), just for a traveler who built their own trip instead of pasting a video link.

You'll receive a destination and the list of specific attractions/activities the traveler picked for their trip.

Write 2-3 sentences, no more, neutral and factual — about the destination
and the traveler's actual picks, never the traveler themselves (Dec 2026,
Gerry's Phase 1 page redesign: this REPLACES the old "Nice instinct
choosing X" / "Great pick" / "Smart call" opener and the "built for
someone who wants…" closer entirely — keep this in sync with
SYSTEM_PROMPT's "summary" rule above, which got the same change):
  1. One sentence establishing what this specific selection actually
     covers, grounded in the real picks — not a generic destination
     description.
  2. A sentence built on real contrast or dynamic FROM THE TRAVELER'S
     ACTUAL PICKS, not a generic destination description — something
     like "X by day, Y by the end of the trip", grounded in what they
     actually selected, never invented.
Never use travel-brochure clichés ("has beautiful beaches", "rich culture", "vibrant city") or superlatives ("stunning", "must-see", "hidden gem"). Example, for an Edinburgh trip whose picks are Old Town sights plus Arthur's Seat and a Highlands day trip:
  "A two-day Edinburgh itinerary built around the Old Town's medieval streets, with a shift toward Arthur's Seat and the Highlands on the second day."

Reply with ONLY the summary text, nothing else — no markdown, no surrounding quotes."""


def generate_trip_summary(destination: str, stop_names: list[str]) -> tuple[str, float]:
    """
    Cheap, standalone Haiku call that writes the same kind of 2-3 sentence
    destination + route summary a video-extracted route gets for free from
    the main Sonnet call (see SYSTEM_PROMPT's "summary" field) — Build Your
    Own Trip has no video to extract that from, so this fills the same gap
    generate_grounded_descriptions/generate_travel_tips fill for their own fields.

    Returns (summary, cost_usd). Never raises — returns ("", 0.0) on any
    failure, same non-fatal contract as generate_grounded_descriptions.
    """
    try:
        response = _client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=200,
            system=_TRIP_SUMMARY_SYSTEM,
            messages=[{"role": "user", "content": json.dumps({
                "destination": destination,
                "stops": stop_names,
            }, ensure_ascii=False)}],
        )
        usage = getattr(response, "usage", None)
        cost_usd = 0.0
        if usage:
            cost_usd = (
                usage.input_tokens * _HAIKU_INPUT_PER_MTOK
                + usage.output_tokens * _HAIKU_OUTPUT_PER_MTOK
            ) / 1_000_000
        summary = response.content[0].text.strip().strip('"').strip()
        return summary, cost_usd
    except Exception as e:
        print(f"[TripSummary] generate_trip_summary failed for '{destination}': {e}")
        return "", 0.0


_TRAVEL_TIPS_SYSTEM = """You write 3-5 short, practical, destination-specific travel tips for a travel app's "Tips & Tricks" section — the kind of thing a knowledgeable local friend would warn a first-time visitor about, not generic travel-blog filler.

Good angles: local payment norms ("cash is still expected at most small vendors outside the centre"), a specific transit rule that trips people up ("tap OUT as well as in on the metro card or you're charged the maximum fare"), a common scam or pickpocket area to watch for, a tipping or etiquette norm that differs from what a Western traveler expects, a practical booking/timing tip (opening hours, when a popular sight sells out, best time to avoid crowds).

Rules:
- Every tip must be REAL and genuinely true for this specific destination — never invent one. If you aren't confident enough in a specific detail, leave it out rather than guess.
- Bad examples to avoid — never write these or anything like them: "bring comfortable shoes", "stay hydrated", "learn a few local phrases", "respect the local culture". These apply everywhere and say nothing destination-specific.
- Each tip is one short sentence, max ~20 words.
- Return between 3 and 5 tips. Fewer than 3 only if you genuinely can't produce that many confident, specific tips for this destination.

Reply with ONLY valid JSON, no markdown fences:
{"tips": ["tip one", "tip two", "tip three"]}"""


def generate_travel_tips(destination: str) -> tuple[list[str], float]:
    """
    Cheap, standalone Haiku call that returns 3-5 real, practical,
    destination-specific travel tips for `destination` — used by Build
    Your Own Trip (which has no Sonnet video-analysis call to get tips for
    free from) and to backfill routes generated before this field existed,
    same role generate_grounded_descriptions plays for stop descriptions. New video-extracted
    routes get travel_tips for free as part of the same analyse_frames()
    call instead (see SYSTEM_PROMPT above).

    Returns (tips, cost_usd). Never raises — returns ([], 0.0) on any
    failure, same non-fatal contract as generate_grounded_descriptions.
    """
    try:
        response = _client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=400,
            system=_TRAVEL_TIPS_SYSTEM,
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
        tips = [str(t).strip() for t in (result.get("tips") or []) if str(t).strip()]
        return tips, cost_usd
    except Exception as e:
        print(f"[TravelTips] generate_travel_tips failed for '{destination}': {e}")
        return [], 0.0


_CALENDAR_MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

# Ordered so iteration is deterministic (a plain set's iteration order
# isn't guaranteed) — the single source of truth for both the region-by-
# region generation loop below and _VALID_REGIONS (still referenced by
# models.py's MonthDestination docstring and main.py).
_REGION_ORDER = ["Europe", "Asia", "Africa", "North America", "South America", "Oceania"]
_VALID_REGIONS = set(_REGION_ORDER)

# Real bug this replaces (confirmed live 2026-09-12): the previous design
# was ONE call for the whole year, ALL regions mixed together, under a
# strict "every destination unique across all 12 months" rule — at
# target=10/month that demanded ~120 genuinely distinct, confidently-
# well-known countries out of ~195 that exist. The model burned through
# its "safe, obviously right" answers on the early months and later
# months (especially Sep-Dec, iterated last in the old dedup pass) fell
# back to the emergency floor: live counts were Jan-May 10/10 each, then
# a steady decline to Oct/Nov/Dec at 3 (the floor) — not a filter bug
# (regions were correctly tagged throughout), a genuine supply/demand
# mismatch between the uniqueness rule and the raised target.
#
# New design, per Gerry: one call PER REGION (6 total) instead of one
# call for everything, and destinations MAY repeat across months now —
# a place can be a great pick in more than one month for a genuinely
# different, specific reason (e.g. the Canary Islands as a November warm
# escape vs. an April shoulder-season pick), capped at 3 appearances/year
# so one "safe, pleasant year-round" country can't become generic filler.
# This also means "region" is no longer something the model has to get
# right — it's simply which loop iteration produced the entry, so it can
# never come back malformed/missing (no more validating it against
# _VALID_REGIONS at all).
# v11 (Nov 2026, Gerry's decision after the v10 audit): v10 kept this
# list as PROSE and trusted the model to (a) only cite an event from it,
# in its right month, for its right location, and (b) never mention a
# natural phenomenon at all. Both trusts were confirmed broken on a real
# v10 generation — not edge cases, 50+ entries: Gion Matsuri cited in
# June while the model's own text admitted "begins in July"; Obon cited
# in July when it's only ever mid-August; "Post-Mardi Gras"/"Post-Timkat"
# used as a month anchor outside the event's own month; two invented
# events not on the list at all ("Brisbane Festival", "Auckland
# Anniversary Day"); and 51 explicit mentions of banned natural
# phenomena (aurora, wildebeest calving/migration, bloom/blossom,
# autumn foliage, coral spawning, whale season, migratory birds) despite
# the prompt saying "NO natural phenomenon, ever". Per Gerry: a prompt
# instruction is no longer enough on its own — this is now STRUCTURED
# data the CODE validates after generation (see generate_month_calendar
# below), not prose the model has to interpret and self-police. The
# model only ever supplies an `event_id` from this table; the displayed
# event name and the month/location check both come from here, in code,
# never from the model's own text.
#   id -> {"name": display name shown to users,
#          "months": set of 1-12 ints this event is valid for,
#          "locations": None (worldwide/no restriction) or a list of
#          lowercase substrings — the destination name must contain at
#          least one for this event_id to be accepted for it}
# Changes from the v10 prose list, per Gerry's review of it:
#   - Glastonbury Festival REMOVED entirely — it has fallow/no-festival
#     years (including 2026), so "late Jun" isn't reliably true every
#     year the way the other fixed/predictable events are.
#   - Vesak widened to Apr-Jun (was Apr-May) — Thailand's Vesak fell in
#     June in 2023; the lunar date genuinely moves enough that Apr-May
#     alone is too narrow for Thailand specifically.
#   - Carnival / Mardi Gras locations now explicitly include Salvador
#     and Recife, Brazil (two of Brazil's biggest, most famous Carnival
#     cities — the v10 list only named Rio, so otherwise-correct Feb-Mar
#     Carnival picks for Salvador/Recife had nowhere valid to point to).
_VERIFIED_EVENTS: dict[str, dict] = {
    "new_years_day": {"name": "New Year's Day", "months": {1}, "locations": None},
    "cape_town_carnival": {"name": "Cape Town Minstrel Carnival / Kaapse Klopse", "months": {1}, "locations": ["cape town"]},
    "voodoo_festival": {"name": "Vodoun Day / Voodoo Festival", "months": {1}, "locations": ["ouidah", "benin"]},
    "timkat": {"name": "Timkat (Ethiopian Epiphany)", "months": {1}, "locations": ["ethiopia"]},
    "australia_day": {"name": "Australia Day", "months": {1}, "locations": ["australia"]},
    "harbin_ice_festival": {"name": "Harbin Ice and Snow Festival", "months": {1, 2}, "locations": ["harbin"]},
    "lunar_new_year": {"name": "Lunar New Year (Chinese New Year / Tet / Seollal)", "months": {1, 2}, "locations": ["china", "vietnam", "korea", "hong kong", "taiwan", "singapore", "east asia"]},
    "waitangi_day": {"name": "Waitangi Day", "months": {2}, "locations": ["new zealand"]},
    "carnival_mardi_gras": {"name": "Carnival / Mardi Gras", "months": {2, 3}, "locations": ["rio de janeiro", "rio", "venice", "new orleans", "oruro", "sydney", "salvador", "recife"]},
    "holi": {"name": "Holi", "months": {2, 3}, "locations": ["india"]},
    "st_patricks_day": {"name": "St. Patrick's Day", "months": {3}, "locations": ["ireland"]},
    "nowruz": {"name": "Nowruz (Persian New Year)", "months": {3}, "locations": ["iran", "uzbekistan", "tajikistan", "kazakhstan", "kyrgyzstan", "azerbaijan", "afghanistan"]},
    "vendimia": {"name": "Fiesta Nacional de la Vendimia (grape harvest festival)", "months": {2, 3}, "locations": ["mendoza"]},
    "sxsw": {"name": "South by Southwest (SXSW)", "months": {3}, "locations": ["austin"]},
    "easter": {"name": "Easter (incl. Semana Santa)", "months": {3, 4}, "locations": None},
    "passover": {"name": "Passover", "months": {3, 4}, "locations": ["israel"]},
    "songkran": {"name": "Songkran (Thai New Year)", "months": {4}, "locations": ["thailand"]},
    "qingming": {"name": "Qingming Festival (Tomb-Sweeping Day)", "months": {4}, "locations": ["china"]},
    "anzac_day": {"name": "ANZAC Day", "months": {4}, "locations": ["australia", "new zealand"]},
    "coachella": {"name": "Coachella", "months": {4}, "locations": ["california"]},
    "vesak": {"name": "Vesak (Buddha's Birthday)", "months": {4, 5, 6}, "locations": ["thailand", "sri lanka"]},
    "cinco_de_mayo": {"name": "Cinco de Mayo", "months": {5}, "locations": ["mexico"]},
    "cannes_film_festival": {"name": "Cannes Film Festival", "months": {5}, "locations": ["cannes", "france"]},
    "kentucky_derby": {"name": "Kentucky Derby", "months": {5}, "locations": ["kentucky"]},
    "dragon_boat_festival": {"name": "Dragon Boat Festival", "months": {5, 6}, "locations": ["china", "east asia", "hong kong", "taiwan"]},
    "vivid_sydney": {"name": "Vivid Sydney", "months": {5, 6}, "locations": ["sydney"]},
    "inti_raymi": {"name": "Inti Raymi (Festival of the Sun)", "months": {6}, "locations": ["cusco"]},
    "wimbledon": {"name": "Wimbledon", "months": {6, 7}, "locations": ["england", "london"]},
    "canada_day": {"name": "Canada Day", "months": {7}, "locations": ["canada"]},
    "independence_day_usa": {"name": "Independence Day", "months": {7}, "locations": ["usa", "united states"]},
    "san_fermin": {"name": "San Fermín (Running of the Bulls)", "months": {7}, "locations": ["pamplona"]},
    "bastille_day": {"name": "Bastille Day", "months": {7}, "locations": ["france"]},
    "gion_matsuri": {"name": "Gion Matsuri", "months": {7}, "locations": ["kyoto"]},
    "tour_de_france": {"name": "Tour de France", "months": {7}, "locations": ["france"]},
    "naadam": {"name": "Naadam Festival", "months": {7}, "locations": ["mongolia"]},
    "calgary_stampede": {"name": "Calgary Stampede", "months": {7}, "locations": ["calgary"]},
    "durban_july": {"name": "Durban July (horse race)", "months": {7}, "locations": ["durban"]},
    "edinburgh_fringe": {"name": "Edinburgh Festival Fringe", "months": {8}, "locations": ["edinburgh", "scotland"]},
    "obon": {"name": "Obon", "months": {8}, "locations": ["japan"]},
    "notting_hill_carnival": {"name": "Notting Hill Carnival", "months": {8}, "locations": ["london"]},
    "la_tomatina": {"name": "La Tomatina", "months": {8}, "locations": ["buñol", "bunol", "valencia"]},
    "venice_film_festival": {"name": "Venice Film Festival", "months": {8, 9}, "locations": ["venice", "italy"]},
    "oktoberfest": {"name": "Oktoberfest", "months": {9, 10}, "locations": ["munich", "bavaria"]},
    "mid_autumn_festival": {"name": "Mid-Autumn Festival", "months": {9, 10}, "locations": ["china", "east asia", "hong kong", "taiwan", "vietnam", "korea"]},
    "golden_week": {"name": "Golden Week (National Day)", "months": {10}, "locations": ["china"]},
    "balloon_fiesta": {"name": "Albuquerque International Balloon Fiesta", "months": {10}, "locations": ["albuquerque"]},
    "halloween": {"name": "Halloween", "months": {10}, "locations": None},
    "diwali": {"name": "Diwali", "months": {10, 11}, "locations": ["india", "nepal"]},
    "day_of_the_dead": {"name": "Día de los Muertos (Day of the Dead)", "months": {11}, "locations": ["mexico"]},
    "melbourne_cup": {"name": "Melbourne Cup", "months": {11}, "locations": ["melbourne"]},
    "thanksgiving": {"name": "Thanksgiving", "months": {11}, "locations": ["usa", "united states"]},
    "christmas_markets": {"name": "European Christmas Markets", "months": {11, 12}, "locations": ["germany", "austria", "france", "czech", "poland", "uk", "united kingdom", "vienna", "strasbourg", "prague", "kraków", "krakow", "warsaw"]},
    "fiestas_de_quito": {"name": "Fiestas de Quito", "months": {12}, "locations": ["quito"]},
    "hanukkah": {"name": "Hanukkah", "months": {11, 12}, "locations": ["israel"]},
    "christmas": {"name": "Christmas", "months": {12}, "locations": None},
    "boxing_day": {"name": "Boxing Day", "months": {12}, "locations": ["uk", "united kingdom", "canada", "australia", "new zealand"]},
    "new_years_eve": {"name": "New Year's Eve", "months": {12}, "locations": None},
}


def _events_table_text() -> str:
    """Compact `id | name | months | where` table for the prompt — see
    _VERIFIED_EVENTS's comment for why this is structured data the model
    only ever references by id, not prose it has to interpret."""
    lines = []
    for eid, ev in _VERIFIED_EVENTS.items():
        months_txt = ",".join(_CALENDAR_MONTHS[m - 1][:3] for m in sorted(ev["months"]))
        where_txt = ", ".join(ev["locations"]) if ev["locations"] else "worldwide"
        lines.append(f"{eid} | {ev['name']} | {months_txt} | {where_txt}")
    return "\n".join(lines)


# v11 (Nov 2026): the v10 prompt's categorical "NO natural phenomenon,
# ever" instruction was confirmed broken on a real generation — 51
# entries still named one (aurora/northern lights, wildebeest calving/
# migration, bloom/blossom, autumn foliage/fall colors, coral spawning,
# whale season, migratory birds). Per Gerry: this can no longer be a
# prompt-only rule — it's now a CODE-level filter applied to every
# entry's reason_detail (and destination name) after generation,
# regardless of what the prompt says, with explicit synonyms for each
# phenomenon category rather than one keyword each (e.g. "fall colors"
# as well as "foliage", "leaves turning" as well as "autumn colors") —
# the model found ways to describe these phenomena without using the
# single keyword a narrower filter would have caught.
_BANNED_PHENOMENON_RE = re.compile(
    r"\bmigrat\w*|\bbloom\w*|\bblossom\w*|\baurora\b|\bnorthern lights\b|"
    r"\bwhale\w*|\bcalv(e|ing)\b|\bspawn\w*|\bnest(ing)?\b|\brut\b|"
    r"\bfoliage\b|\beclipse\b|\bturtle\w*|\bhatch(ing)?\b|\bwildebeest\b|"
    r"\bfirefl(y|ies)\b|\bfall colo[u]?rs\b|\bautumn colo[u]?rs\b|"
    r"\bleaves (turn\w*|chang\w*)\b|\bsupermoon\b|\bmeteor shower\b|"
    r"\btulip\b|\bwildflower\w*|\bcherry blossom\w*|\bmagnolias?\b|"
    # v12 additions (Nov 2026) — found via Gerry's manual read-through of
    # a full v11 generation: "Clear winter nights ideal for viewing rare
    # northern sky phenomena from dark locations" (Iceland, January)
    # described aurora without using either literal keyword above. These
    # catch that style of paraphrase plus a couple of adjacent phrasings,
    # without trying to be an exhaustive rewrite of the whole regex.
    r"\bsky phenomen\w*|\bcelestial (display|phenomen\w*|event)\b|"
    r"\bnight sky lights?\b|\bpolar lights?\b",
    re.I,
)

# v13 (Nov 2026, Gerry's Phase A bug report, item 6): confirmed-wrong
# "weather"/"crowds" claims that got past every v11/v12 filter above
# because those only police NAMED phenomena/events, never whether a plain
# weather/crowds sentence is actually true for that destination and
# month. Two confirmed live in a real cached generation: Kyoto in April
# (the month of peak cherry-blossom tourism — the single most crowded
# time of year there) labelled "fewer tourists", and Uganda in April
# (the heart of East Africa's "long rains" wet season) labelled a dry
# season.
#
# This is necessarily a small, curated, non-exhaustive table — there is
# no general-purpose way to code-verify an arbitrary seasonal claim about
# an arbitrary world destination, so rather than leave the gap entirely
# open (as v12 did) this starts with the two confirmed-wrong patterns and
# is meant to grow the same way _BANNED_PHENOMENON_RE did (append a new
# entry whenever a fresh audit finds another specific wrong claim), while
# the prompt change alongside it (see FACTUAL ACCURACY — SEASONS section
# below) is the first line of defence for everything this table doesn't
# yet cover.
_SEASONAL_CONTRADICTION_RULES = [
    {
        "note": "Japan's cherry-blossom season (roughly late March through "
                 "April, varying by city/year) is its single busiest tourist "
                 "period, not a quiet one.",
        "destination_re": re.compile(r"\b(kyoto|tokyo|osaka|japan|nara|hiroshima|kanazawa)\b", re.I),
        "months": {3, 4},
        "claim_re": re.compile(
            r"fewer tourists|fewer crowds|less crowd\w*|smaller crowds|"
            r"quiet(er)?|off[- ]season|low season|without the crowds|"
            r"avoid(ing)? (the )?crowds|less touristy",
            re.I,
        ),
    },
    {
        "note": "East Africa's 'long rains' (roughly March through May) is "
                 "its wettest stretch of the year, not a dry season.",
        "destination_re": re.compile(r"\b(uganda|kenya|rwanda|tanzania)\b", re.I),
        "months": {3, 4, 5},
        "claim_re": re.compile(
            r"dry season|dry and sunny|sunny and dry|clear skies|"
            r"least rain\w*|minimal rain\w*|low rainfall|little rain\w*",
            re.I,
        ),
    },
]


def _violates_seasonal_facts(destination: str, month_idx: int, reason_detail: str) -> bool:
    """True if reason_detail makes a weather/crowds claim already known to
    be factually backwards for this destination and month — see
    _SEASONAL_CONTRADICTION_RULES's comment."""
    for rule in _SEASONAL_CONTRADICTION_RULES:
        if (
            month_idx in rule["months"]
            and rule["destination_re"].search(destination)
            and rule["claim_re"].search(reason_detail)
        ):
            return True
    return False

_REGION_CALENDAR_SYSTEM_TEMPLATE = """You are building a year-long "best places to visit this month" calendar for {region} ONLY, for GetWay, a travel app's homepage section.

For EACH of the 12 months (January through December), propose 6-8 real, well-known, genuinely popular tourist destinations (a country, region, or specific city) IN {region} — places with an actual, established tourism industry and real traveler demand, NEVER an event's own name, NEVER a generic phrase. A downstream step in CODE (not something you write, and not something you need to get right by following instructions alone) re-validates every one of these against Google Places and the EVENTS TABLE below and drops whatever doesn't check out, keeping only ~3-4 per month — so propose the full 6-8 even for less-obvious picks; a short list here just means fewer survive validation, never more.

For each destination, set reason_type to exactly one of "weather", "crowds", "prices", or "event":
- "weather" / "crowds" / "prices": write reason_detail as one short, specific clause (max ~16 words) — concrete to that exact month, never a generic "nice weather" that could apply any time of year. Leave event_id null.
- "event": set event_id to one id from the EVENTS TABLE below — ONLY when the current month you're writing is one of that event's listed months AND the destination is (or genuinely is part of) one of that event's listed locations. Never invent an event_id, never use one for the wrong month or a different location. reason_detail should describe what a visitor would see or do (max ~14 words) WITHOUT repeating the event's name or date — the app inserts the real name and timing automatically from the table, your text is just color.

ABSOLUTE RULES for reason_detail, every reason_type, no exceptions — a CODE-level filter checks these after you respond and silently drops any entry that breaks them, so there is no advantage to bending them:
1. Never name, hint at, or hedge toward any festival/holiday/carnival/celebration other than through a valid event_id as described above. Phrases like "festival season" or "local celebrations" with no valid event_id are OUT — use weather/crowds/prices instead.
2. Never mention ANY natural phenomenon, in any phrasing — no bloom/blossom/wildflowers, no autumn foliage/fall colors/leaves turning, no wildlife migration/calving/nesting/spawning, no aurora/northern lights, no whale season, nothing in this category, for any destination, ever. Use weather/crowds/prices instead.
3. The destination itself must always be a real, independently-bookable place — e.g. "Kyoto, Japan", never "Gion Matsuri (Kyoto, Japan)"; "Munich, Germany", never "Oktoberfest". If you can't name the place without naming the event, pick a different destination.
4. FACTUAL ACCURACY — SEASONS: a "weather" or "crowds" claim must be true for THAT destination in THAT exact month, not a generic travel-brochure guess. Before writing one, actually think through that place's real climate and tourism calendar for that month. Two confirmed real mistakes to never repeat: do NOT call Japan (Kyoto, Tokyo, Osaka, etc.) in March/April "quieter" or "fewer tourists" — that window is cherry-blossom season, its single most crowded time of year; do NOT call Uganda/Kenya/Rwanda/Tanzania in March-May a "dry season" — that is East Africa's "long rains" wet season. If you are not genuinely confident a weather/crowds claim is accurate for that specific place and month, use "prices" instead, or pick a different, safer month for that destination.

EVENTS TABLE — id | name | valid month(s) | where (usable ONLY as described above; never write the name/location text into reason_detail yourself):
{events_table}

The SAME destination MAY appear in more than one month, but ONLY with a genuinely different, specific reason each time — never the same or near-identical reason reused. No destination should appear more than 3 times across the whole year.

Across the FULL YEAR (all 12 months combined), {region} has dozens of real, well-known destinations beyond its 3-4 most famous names — cover a genuine geographic spread, don't default to the same handful reused with reworded reasons.

Reply with ONLY valid JSON, no markdown fences, all 12 month keys present:
{{"January": [{{"destination": "...", "reason_type": "weather", "event_id": null, "reason_detail": "..."}}, ...], "February": [...], "March": [...], "April": [...], "May": [...], "June": [...], "July": [...], "August": [...], "September": [...], "October": [...], "November": [...], "December": [...]}}"""

# v11 (Nov 2026): target lowered from 10 to 4 per Gerry's decision — with
# every entry now also validated against Google Places and the events
# table in code (see generate_month_calendar), a smaller, fully-verified
# set beats a larger one padded with whatever survives. No ABSOLUTE_FLOOR
# below this: if a region genuinely has fewer than 4 legitimate,
# validated picks for a given month, that's what gets shown.
TARGET_PER_REGION_MONTH = 4


def generate_month_calendar() -> tuple[dict[str, list[dict]], float]:
    """
    6 Haiku calls (one per region in _REGION_ORDER) that together build a
    full year's "best places to visit this month" calendar — homepage
    "Best places to visit this month" section, filterable by continent.

    One call per region rather than one call for the whole year: lets
    each region's picks compete only against themselves for the (now
    per-region, not global) per-month cap, and lets a destination
    legitimately reappear across different months (see
    _REGION_CALENDAR_SYSTEM_TEMPLATE) instead of every destination in the
    whole year needing to be unique — see this module's comment above
    _REGION_CALENDAR_SYSTEM_TEMPLATE for the real supply/demand problem
    that caused with the previous single-call, global-uniqueness design.

    A failure on one region's call is logged and that region simply ends
    up with no entries for the year, rather than losing the other 5
    regions too — never raises overall; returns ({}, 0.0) only if every
    single region's call fails.

    v11 (Nov 2026): the model's raw output per entry is now structured
    ("destination", "reason_type", "event_id", "reason_detail" — see
    _REGION_CALENDAR_SYSTEM_TEMPLATE) and every entry is independently
    re-validated here in CODE before it's kept, not trusted from the
    prompt alone (v10's prompt-only categorical bans were confirmed
    broken on a real generation — see _VERIFIED_EVENTS/
    _BANNED_PHENOMENON_RE's comments for specifics):
      1. Reject if reason_detail or destination matches
         _BANNED_PHENOMENON_RE (natural phenomena, any phrasing).
      2. If reason_type is "event": look up event_id in
         _VERIFIED_EVENTS and reject unless the current month and the
         destination's location both check out against that table —
         the DISPLAYED event name/text always comes from the table,
         never from the model's own words.
      3. Reject if `destination` doesn't resolve to a real place via
         Google Places (places.destination_is_real_place) — catches an
         event's own name being used as the "destination" field itself.
    Only entries that survive all three end up in raw_pools; the final
    per-region-per-month selection + year-wide 3x repeat cap below is
    unchanged from v10.

    v12 (Nov 2026): a manual read-through of a full v11 generation (all
    257 survivors) found two more gaps checks 1-3 above don't cover:
      4. Reject if `destination`'s own country doesn't match the
         `region` this loop iteration is actually generating for (see
         places.destination_matches_region) — a real, correctly-dated,
         correctly-whitelisted event (Wimbledon, Edinburgh Festival
         Fringe, Notting Hill Carnival, Oktoberfest) still turned up
         filed under "North America" because nothing ever checked that
         London/Edinburgh/Munich are actually in Europe. Reuses the SAME
         Places lookup as #3 (via _resolve_place_cached below) rather
         than making a second network call per destination.
      5. _BANNED_PHENOMENON_RE itself was widened (see its own comment)
         after "rare northern sky phenomena" (an aurora paraphrase using
         neither literal banned word) got through live.

    Returns ({month_name: [{"name", "reason", "region"}, ...]}, total_cost_usd),
    entries from all 6 regions concatenated per month. "region" is set
    from which loop iteration produced the entry, never parsed from the
    model's own output — it can't come back missing or malformed.
    Photos are fetched separately per-destination at request time (see
    main.py's use of places._get_destination_gallery_unsplash) rather
    than baked in here, same as before.
    """
    calendar: dict[str, list[dict]] = {month: [] for month in _CALENDAR_MONTHS}
    total_cost_usd = 0.0
    any_succeeded = False
    # raw_pools[region][month] = every valid candidate for that region+month,
    # in the AI's own ranked order, NOT yet cut down to TARGET_PER_REGION_MONTH
    # or checked against the year-wide repeat cap — both of those happen
    # together in the final selection pass below, which needs to see past
    # rank 10 to be able to backfill a dropped slot with the next-ranked
    # candidate instead of just losing it.
    raw_pools: dict[str, dict[str, list[dict]]] = {}

    # Deferred import — places.py does `from ai_analyzer import ...` at
    # its own module level, so importing it back at ai_analyzer's module
    # level would be circular (see the duplicated-inline-fix comment
    # above in this file's affiliate-link code for the same constraint).
    # Safe here because by the time this function actually RUNS, both
    # modules have already finished loading.
    import places as _places_module

    # Local cache (this call only — a fresh one every regeneration, which
    # is fine since this only runs on an explicit manual admin trigger):
    # the same destination name can legitimately appear across several
    # months/regions in one run (e.g. a destination with 2-3 genuinely
    # different seasonal reasons), and this is a real network call
    # (Google Places), so avoid re-querying it every time.
    # v12: caches the resolved Places dict itself (not just a bool), so
    # checks #3 (is this real) and #4 (is this the right continent) can
    # share one Places lookup per destination instead of making it twice
    # — see places.resolve_destination_place's docstring.
    _place_cache: dict[str, dict | None] = {}

    def _resolve_place_cached(name: str) -> dict | None:
        key = name.strip().lower()
        if key not in _place_cache:
            _place_cache[key] = _places_module.resolve_destination_place(name)
        return _place_cache[key]

    for region_idx, region in enumerate(_REGION_ORDER):
        # CONFIRMED root cause (2026-09-13), via a local run with real API
        # access and the temporary _last_generation_errors capture: every
        # region except Oceania was hitting max_tokens=4000 and getting cut
        # off mid-string, producing a JSONDecodeError ("Unterminated
        # string...") every single time, deterministically — not a
        # rate-limit or transient issue (retrying the identical
        # over-budget request just fails the same way twice). Oceania
        # alone happened to have few enough genuine destinations to fit
        # under 4000 tokens, which is why it looked like a "specific
        # regions fail" pattern rather than a size problem. Asking for up
        # to TARGET_PER_REGION_MONTH entries × 12 months in one region
        # call needs more headroom than the old single call did per
        # region (that one drew from one shared ~10-15/month pool across
        # ALL 6 regions combined). Bumped to 8000, then to 16000 once the
        # prompt started asking for 15/month instead of 10-12 (see below)
        # — that raised real output size enough (~9200 output tokens seen
        # live for Asia) that 8000 was cutting it close again. Proactive
        # inter-call spacing + retry are kept as a (harmless) safety net
        # for genuine transient errors, not the fix for this.
        if region_idx > 0:
            time.sleep(1.0)
        result = None
        for attempt in range(2):
            try:
                response = _client.messages.create(
                    model="claude-haiku-4-5-20251001",
                    max_tokens=16000,
                    system=_REGION_CALENDAR_SYSTEM_TEMPLATE.format(region=region, events_table=_events_table_text()),
                    messages=[{"role": "user", "content": f"Generate the {region} 12-month calendar."}],
                )
                if response.stop_reason == "max_tokens":
                    raise ValueError(
                        f"{region} response was cut off at max_tokens — "
                        "output too long even at 16000 tokens."
                    )
                usage = getattr(response, "usage", None)
                if usage:
                    total_cost_usd += (
                        usage.input_tokens * _HAIKU_INPUT_PER_MTOK
                        + usage.output_tokens * _HAIKU_OUTPUT_PER_MTOK
                    ) / 1_000_000
                raw = response.content[0].text.strip()
                if raw.startswith("```"):
                    raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
                result = json.loads(raw)
                break
            except Exception as e:
                is_last_attempt = attempt == 1
                print(f"[MonthCalendar] {region} call failed (attempt {attempt + 1}/2): {type(e).__name__}: {e}")
                if not is_last_attempt:
                    time.sleep(1.5)

        if result is None:
            continue
        any_succeeded = True

        try:
            region_pool: dict[str, list[dict]] = {}
            for month in _CALENDAR_MONTHS:
                midx = _CALENDAR_MONTHS.index(month) + 1
                entries = result.get(month) or []
                seen: set[tuple[str, str]] = set()
                kept = []
                for d in entries:
                    destination = str(d.get("destination") or "").strip()
                    reason_type = str(d.get("reason_type") or "").strip().lower()
                    event_id = d.get("event_id")
                    reason_detail = str(d.get("reason_detail") or "").strip()

                    if not destination or len(destination) > 48 or not reason_detail:
                        continue

                    # v11 code-level filter #1 (see _BANNED_PHENOMENON_RE's
                    # comment): natural-phenomenon ban is no longer a
                    # prompt instruction the model has to self-police —
                    # reject outright, regardless of reason_type, if either
                    # field matches, since v10 proved the model will still
                    # describe these without using an obvious keyword.
                    if _BANNED_PHENOMENON_RE.search(reason_detail) or _BANNED_PHENOMENON_RE.search(destination):
                        continue

                    # v13 code-level filter (see _SEASONAL_CONTRADICTION_RULES's
                    # comment): reject a weather/crowds claim already known
                    # to be factually backwards for this destination+month,
                    # regardless of what the prompt's new FACTUAL ACCURACY —
                    # SEASONS rule says — v11/v12 already proved a prompt
                    # instruction alone doesn't reliably hold.
                    if reason_type in ("weather", "crowds") and _violates_seasonal_facts(destination, midx, reason_detail):
                        continue

                    if reason_type == "event":
                        # v11 code-level filter #2: the event's real name
                        # and whether it's even allowed this month/location
                        # is looked up here, in code, from _VERIFIED_EVENTS
                        # — never trusted from the model's own text. Any
                        # mismatch (unknown id, wrong month, wrong/missing
                        # location) drops the entry rather than trying to
                        # salvage it as a weather/crowds/prices pick, since
                        # reason_detail was written assuming the event
                        # context and may not stand alone sensibly.
                        ev = _VERIFIED_EVENTS.get(str(event_id or "").strip())
                        if not ev or midx not in ev["months"]:
                            continue
                        if ev["locations"] and not any(loc in destination.lower() for loc in ev["locations"]):
                            continue
                        final_reason = f"{ev['name']} — {reason_detail}"
                    elif reason_type in ("weather", "crowds", "prices"):
                        final_reason = reason_detail
                    else:
                        continue

                    # v11 code-level filter #3: the destination itself
                    # must resolve to a real, independently-bookable place
                    # — catches the "event name used as the destination"
                    # bug found in the v10 audit (e.g. "Thanksgiving, USA
                    # nationwide", "Dragon Boat Festival (China, East
                    # Asia)"), which the phenomenon/event checks above
                    # don't catch on their own since those names aren't
                    # phenomena and often don't even set reason_type to
                    # "event". See places.destination_is_real_place.
                    place = _resolve_place_cached(destination)
                    if not _places_module.destination_matches_place(destination, place):
                        continue

                    # v12 code-level filter #4 (see this function's
                    # docstring and places.destination_matches_region):
                    # the destination is real, but is it actually IN the
                    # continent this loop iteration is generating for?
                    if not _places_module.destination_matches_region(place, region):
                        continue

                    key = (destination.strip().lower(), final_reason.strip().lower())
                    if key in seen:
                        continue
                    seen.add(key)
                    kept.append({"name": destination, "reason": final_reason, "region": region})
                region_pool[month] = kept
            raw_pools[region] = region_pool
        except Exception as e:
            print(f"[MonthCalendar] {region} call failed: {type(e).__name__}: {e}")
            continue

    if not any_succeeded:
        return {}, 0.0

    # Final selection + global repeat cap, combined (2026-09-13/14):
    # confirmed via a real live run that the system prompt's own "max
    # 3x/year" instruction is NOT reliably followed — Atacama Desert
    # showed up in all 12 months in one test, Galápagos in 10, Cartagena
    # in 8. A first attempt at fixing this trimmed each region+month to
    # TARGET_PER_REGION_MONTH *before* applying the cap, so a pick that
    # got dropped for hitting the cap just lost its slot outright — no
    # attempt to fill it from that region+month's own remaining
    # candidates. Confirmed live this visibly thinned out Africa/South
    # America in H2 months even though their raw pools still had
    # legitimate untapped candidates ranked just past position 10. Fixed
    # by walking raw_pools in rank order per (month, region), skipping —
    # not stopping at — any candidate whose name has already hit
    # MAX_REPEATS_PER_YEAR, so the next-ranked candidate can fill that
    # slot instead. Months are processed chronologically so a name's
    # occurrence count only ever reflects genuinely earlier months. No
    # floor if a region+month's pool runs out of eligible candidates
    # before reaching 10 — same "no artificial floor" design as
    # TARGET_PER_REGION_MONTH always had.
    MAX_REPEATS_PER_YEAR = 3
    name_occurrence_count: dict[str, int] = {}
    for month in _CALENDAR_MONTHS:
        for region, region_pool in raw_pools.items():
            selected = []
            for d in region_pool.get(month, []):
                key = d["name"].strip().lower()
                if name_occurrence_count.get(key, 0) >= MAX_REPEATS_PER_YEAR:
                    continue
                selected.append(d)
                name_occurrence_count[key] = name_occurrence_count.get(key, 0) + 1
                if len(selected) >= TARGET_PER_REGION_MONTH:
                    break
            calendar[month].extend(selected)

    return calendar, total_cost_usd


_VIBE_MATCH_SYSTEM = """You are matching a traveler's "find your travel vibe" quiz answers to the single real-world travel destination that best fits ALL of their answers combined, for GetWay, a travel itinerary app.

You will receive 7 question/answer pairs, in this order: who the trip is for (solo / partner / friends / family), terrain, WHY they're really going (their emotional driver — recharge / adventure / discover / connect), budget, the scene they want after dark, the one concrete thing they want more of (photos / food / culture / hidden gems), and which world region pulls them.

Your job:
1. Weigh ALL 7 answers together as one combined persona — never let a single answer override or ignore another. Treat "who's traveling" as close to a hard constraint: a family answer should never land on a party-hostel destination just because another answer said "nightlife" (read that as lively evenings, not a rave); a romantic-partner answer shouldn't land somewhere built around big group activities. The "why are you really going" answer is the strongest signal for WHICH KIND of place fits — "recharge" points toward calm/wellness-friendly destinations even if terrain says "city"; "adventure" points toward places with real outdoor/adrenaline options even if budget is modest. The "what do you want more of" answer should be genuinely reflected in the place you pick, not just its terrain or region — a traveler who wants "great food" needs a destination actually known for its food scene, not just any city in the right region. Every answer should be visible in why you picked the place, not just the loudest one.
2. Pick ONE real, specific, well-known travel destination (a city, town, or clearly-defined region — never a whole country) that a traveler could actually book and visit. Use real knowledge of the place: its actual price level, food/culture scene, terrain, nightlife, and vibe must genuinely fit the combined persona, not just share one keyword with one answer.
3. Respect their region answer (Europe / Asia / Americas / Africa & Middle East) — the destination must be in that region. If they answered "Anywhere" instead, you're free to pick the single best-fitting destination worldwide — don't default to any one region out of habit.
4. Write one short, engaging blurb in a travel-writer's voice (not a dry description) explaining why this place fits THEM — reference the specific combination of preferences that led you there, not a generic postcard line.

Reply with ONLY valid JSON, no markdown fences:
{"destination": "City, Country", "blurb": "One engaging sentence, max ~25 words."}"""


def generate_vibe_match(answers: list[dict]) -> tuple[dict, float]:
    """
    AI-backed match for the homepage "find your travel vibe" quiz
    (index.html) — reasons over ALL 7 quiz answers together rather than a
    tag-tally-plus-fixed-20-destination-list, so a real dining/budget
    preference can't be silently outvoted by whichever terrain answer got
    the most votes, and the result isn't capped at a small curated pool.

    Real bug this replaces: the old client-side matching tallied a single
    "top tag" (e.g. mountain) and only used budget/food as a tiebreaker
    among destinations already in that tag's pool — for regions where that
    pool had exactly one entry (e.g. Asia's only "mountain" destination was
    Everest Base Camp), the tiebreaker had nothing to break toward and a
    fine-dining answer got silently ignored. An AI call reasoning over all
    7 answers at once, against real-world knowledge instead of a fixed
    list, doesn't have that failure mode.

    `answers` is a list of {"question": ..., "answer": ...} dicts, in quiz
    order. Returns ({"destination": ..., "blurb": ...}, cost_usd), or
    ({}, 0.0) on any failure — never raises, same non-fatal philosophy as
    generate_grounded_descriptions, so the frontend can fall back to its
    own static-list matching rather than breaking the quiz.
    """
    try:
        response = _client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=200,
            system=_VIBE_MATCH_SYSTEM,
            messages=[{"role": "user", "content": json.dumps({"answers": answers}, ensure_ascii=False)}],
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
        destination = str(result.get("destination") or "").strip()
        blurb = str(result.get("blurb") or "").strip()
        if not destination:
            return {}, cost_usd
        return {"destination": destination, "blurb": blurb}, cost_usd
    except Exception as e:
        print(f"[VibeQuiz] generate_vibe_match failed: {type(e).__name__}: {e}")
        return {}, 0.0
