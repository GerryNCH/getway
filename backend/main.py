"""
main.py — FastAPI entry point.

The full 5-layer pipeline per request:
  1. Validate URL
  2. Extract stable video_id
  3. Database check → serve from cache if hit (free, instant)
  4. Fetch metadata (fast, no download)
  5. Troll filter via Claude Haiku (cheap: ~$0.0003)
  6. Download video + extract frames
  7. Claude Sonnet multimodal analysis (~$0.02-0.05)
  8. Save to database
  9. Return itinerary

Run locally:
  uvicorn main:app --reload --port 8000
"""

import json
import math
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import requests

# Load .env FIRST — before any module that reads ANTHROPIC_API_KEY
from dotenv import load_dotenv
load_dotenv()

import os

import uuid

from fastapi import FastAPI, HTTPException, File, UploadFile, Response, Request, Depends, Header, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from models import (
    ExtractRequest, ExtractResponse, Itinerary, DayPlan, Comment, ReviewCreate, Review,
    ReviewsResponse, RouteMeta, SiteSettings, TripCandidate, TripCandidatesRequest,
    TripCandidatesResponse, TripHotelRequest, TripHotelRecommendation, TripHotelResponse,
    TripBuildRequest, TripSaveRequest, TripSaveResponse, TripEditStateResponse,
    TripSearchRequest, TripSearchResponse,
    VibeQuizMatchRequest, VibeQuizMatchResponse, MonthDestinationsResponse,
    VisibilityIn, CoverPhotoIn, SourceVideoIn, AppendTranscriptIn,
    CreatorRequestCreate, CreatorRequestStatusIn,
)
import database
from notifications import send_creator_request_email
from extractor import (
    extract_video_id, fetch_metadata, download_video, extract_frames,
    is_slideshow, fetch_slideshow_post, download_slideshow_images,
    fetch_top_comments, is_instagram_url, fetch_instagram_post,
    download_instagram_video, download_instagram_carousel_images,
    resolve_canonical_url, is_supported_platform, is_profile_link,
    fetch_video_transcript, transcribe_audio_openai,
    OPENAI_API_KEY, OPENAI_TRANSCRIBE_MAX_DURATION_SEC,
)
from troll_filter import check_is_travel
from ai_analyzer import (
    analyse_frames, generate_vibe_match, generate_travel_tips,
    generate_trip_summary, generate_month_calendar, generate_grounded_descriptions,
    _booking_affiliate_url, _expedia_affiliate_url, _hotel_checkin_checkout_for_nights,
    dedupe_landmark_stops, drop_unresolved_generic_stops, enforce_day_pacing_cap, _getyourguide_affiliate_url,
    _violates_seasonal_facts, _CALENDAR_MONTHS,
)
from quality_check import ai_quality_check
# Module handle alongside the named imports below purely so
# /admin/places-diagnostic can read PLACES_API_KEY / SEARCH_URL off the
# live module rather than binding copies at import time.
import places as places_module
from places import (
    enrich_itinerary_with_photos, _unsplash_candidates, _attribution_from_candidate,
    _trigger_unsplash_download, _get_place_photo_and_location, search_attractions_broad,
    search_hotels_near, _get_destination_gallery_unsplash, search_activities_by_type,
    _ACTIVITY_TYPE_QUERY_TERMS, search_places_freetext, get_car_rental_photo_unsplash,
    backfill_stop_facts, apply_cached_stop_facts, destination_search_city,
    backfill_destination_country, resolve_gyg_location, _build_photo_url,
    resolve_destination_country, filter_places_by_destination_country,
    get_cover_photo_candidates, trigger_unsplash_download_url,
)
from trip_builder import (
    is_open as trip_place_is_open, filter_candidates_by_budget, curate_candidates,
    cluster_center, pick_hotel, hotel_to_recommendation_dict,
    assemble_days, recommend_car_rental, dedupe_places, group_into_days,
)

# ── App setup ─────────────────────────────────────────────────────────────────

app = FastAPI(title="GetWay Backend", version="0.2.0")

# Admin-uploaded images (hero/gallery/stop photos) are stored directly on
# Railway's persistent Volume — same one the database already lives on —
# instead of a third-party host like imgbb. This survives redeploys (same
# reason the DB was moved there) and means GetWay no longer depends on a
# free external image host that can silently swap a missing photo for its
# own "image not found" placeholder. See DATA_DIR in database.py for why
# this path is safe to write to.
IMAGES_DIR = database.DATA_DIR / "images"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

# Public base URL this backend is reachable at — used to build the photo
# URLs returned to the admin panel (e.g. "https://xxx.up.railway.app/uploads/abc.jpg").
# Set BACKEND_BASE_URL in Railway → Variables if this ever changes.
BACKEND_BASE_URL = os.getenv("BACKEND_BASE_URL", "https://getway-production.up.railway.app").rstrip("/")

# Serves everything in IMAGES_DIR at /uploads/<filename> — this is what
# turns an uploaded file into a working photo URL for the site.
app.mount("/uploads", StaticFiles(directory=str(IMAGES_DIR)), name="uploads")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://gogetway.com",
        "https://www.gogetway.com",
        "https://getway-theta.vercel.app",
        "http://localhost:3000",
        "http://127.0.0.1:5500",
        "*",            # tighten this before production launch
    ],
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["*"],
)

# ── Basic rate limiting for Build Your Own Trip's paid endpoints ───────────
# Phase G item: these endpoints are public, no login — anyone can otherwise
# trigger unlimited real Google Places / Anthropic spend against arbitrary
# destinations. In-memory sliding window, not a library or Redis — this is
# a single Railway instance with no horizontal scaling, so a plain dict
# guarded by a lock is enough; if that ever changes, this needs to move to
# something shared (Redis/DB-backed) instead of per-instance memory.
#
# Keyed by client IP from X-Forwarded-For, NOT request.client.host — Railway
# sits behind its own edge proxy, so request.client.host would be the
# proxy's address for every request, making IP-based limiting either a
# no-op (never matches) or a denial-of-service against every visitor at
# once (matches everyone). X-Forwarded-For's first entry is the original
# client per standard proxy convention.
_rate_limit_lock = threading.Lock()
_rate_limit_hits: dict[tuple[str, str], list[float]] = {}


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _rate_limit(bucket: str, max_requests: int, window_seconds: int):
    """
    Returns a FastAPI dependency enforcing `max_requests` per client IP per
    `window_seconds`, scoped to `bucket` (so /trip/build and /trip/hotel
    have independent limits, not a shared pool). Raises 429 over the limit.
    """
    def dependency(request: Request) -> None:
        ip = _client_ip(request)
        key = (bucket, ip)
        now = time.time()
        with _rate_limit_lock:
            hits = [t for t in _rate_limit_hits.get(key, []) if now - t < window_seconds]
            if len(hits) >= max_requests:
                raise HTTPException(
                    429,
                    f"Too many requests — please wait a bit before trying again "
                    f"(limit: {max_requests} per {window_seconds // 60} minutes).",
                )
            hits.append(now)
            _rate_limit_hits[key] = hits
    return dependency


# Every call here spends real Google Places (and often Anthropic) quota —
# limits sized around genuine single-session usage (a traveler trying a
# couple of budgets/activity combinations, building 1-2 previews) while
# blocking a script hammering arbitrary destinations. /trip/candidates and
# /trip/build are the expensive ones (multiple Places calls + an AI
# curation/summary pass each); /trip/hotel is cheaper but still real
# spend, so still limited, just more generously.
_trip_candidates_rate_limit = _rate_limit("trip_candidates", max_requests=20, window_seconds=600)
_trip_build_rate_limit = _rate_limit("trip_build", max_requests=15, window_seconds=600)
_trip_hotel_rate_limit = _rate_limit("trip_hotel", max_requests=30, window_seconds=600)
_trip_search_place_rate_limit = _rate_limit("trip_search_place", max_requests=30, window_seconds=600)
# Dec 29 2026 (Gerry's new gogetway.com/creators request form) — this one
# costs no Google/Anthropic quota, but each submission sends a real email
# and writes a DB row, so it still gets a spam guard rather than no limit
# at all. Gerry (Dec 29, before push): "Лимит: максимум 3 заявки на час
# от един IP" — tightened from this feature's first draft (5/hour).
_creator_request_rate_limit = _rate_limit("creator_request", max_requests=3, window_seconds=3600)


def _backfill_travel_tips_background():
    """
    Fills `travel_tips` (see models.Itinerary.travel_tips) for every
    already-approved route that doesn't have any yet, so the "Tips &
    Tricks" section starts showing up on existing routes without needing
    to re-run the full video analysis. Runs once at every startup in a
    background thread, cheap (one Haiku call per missing route), and a
    fast no-op once the catalog
    is fully backfilled. New routes never need this — they get travel_tips
    for free as part of the normal Sonnet analysis pass.
    """
    try:
        targets = database.list_approved_missing_travel_tips()
        if not targets:
            return
        print(f"[TravelTips] Backfilling {len(targets)} route(s) missing travel_tips...")
        filled = 0
        for row in targets:
            tips, _cost = generate_travel_tips(row["destination"])
            if tips:
                database.set_travel_tips(row["video_id"], tips)
                filled += 1
        print(f"[TravelTips] Backfill done — {filled}/{len(targets)} filled")
    except Exception as e:
        print(f"[TravelTips] Background backfill crashed (non-fatal): {e}")


@app.on_event("startup")
def startup():
    database.init_db()
    print("[Startup] GetWay backend ready")
    threading.Thread(target=_backfill_travel_tips_background, daemon=True).start()


def _is_unknown_destination(destination: str | None) -> bool:
    """
    True for the "couldn't identify a real destination" sentinel
    ai_analyzer.py's system prompt tells the model to output ("UNKNOWN"),
    and for the blank/equivalent values a pre-fix cached row can still have
    (NULL, empty string, or "Unknown" in any case/whitespace). Shared by
    every place that SERVES an already-cached itinerary — the /extract
    cache-hit path and GET /itinerary/{video_id} below — so a stale
    UNKNOWN row from before this check existed (e.g. the @majasrecipes
    pasta video, tt_7496606826109078839) gets the same clean rejection a
    fresh analysis would now get, instead of being served as a real route.
    """
    d = (destination or "").strip().upper()
    return d in ("", "UNKNOWN")


# ── Main extraction endpoint ──────────────────────────────────────────────────

def _run_generation_pipeline(
    url: str, video_id: str, max_frames: int
) -> tuple[Itinerary, dict, str, list, str]:
    """
    The full paid pipeline — shared by POST /extract (brand-new video_id)
    and POST /admin/regenerate/{video_id} ("Generate again", Task 15, Nov
    2026) so the two paths can never silently drift apart: fetch metadata
    → troll filter → download/frames → Claude multimodal analysis →
    dedupe → UNKNOWN-destination gate → Places enrichment → grounded
    descriptions → car rental photo.

    Returns (itinerary, meta, ai_price_category, ai_tags, transcript_text)
    rather than saving anything or running the AI quality check itself — the two
    callers save differently (database.save_itinerary for a brand-new
    route vs. database.save_regenerated_itinerary for an existing one,
    which preserves status/stats/curation fields that a regenerate must
    never touch) and must save BEFORE the quality check runs:
    database.save_quality_check is an UPDATE against an existing row and
    silently no-ops if that row isn't saved yet, so this function leaves
    both steps to its caller in the original order instead of risking a
    quality-check result that quietly never gets stored.

    Fix 1 (Dec 2026, Gerry's "server freezes for ~92s during Magic Box
    generation" report): this was `async def` with zero real `await`s
    inside it (every actual blocking call here — requests, subprocess,
    OpenCV, the synchronous Anthropic SDK — is plain sync code), so it ran
    directly on uvicorn's single asyncio event loop thread and froze EVERY
    other request (even unrelated plain `def` routes, since Starlette
    needs the event loop free to even dispatch those to its thread pool).
    Every other route in this file is already plain `def` (confirmed via
    grep) — this generation chain was the one inconsistency. Made a plain
    `def` instead: FastAPI/Starlette automatically runs a sync `def` route
    in a worker thread via run_in_threadpool, so the event loop stays free
    for /routes, /site-settings, /destinations/by-month, etc. the whole
    time generation is running. Safe because database._conn() already
    opens sqlite3 with check_same_thread=False, so concurrent access from
    multiple threads was already supported.
    """
    # ── Layer 3: fetch metadata (fast, no download) ───────────────────────────
    # Slideshow (/photo/) posts can't go through yt-dlp at all — it has no
    # /photo/ support (confirmed: not in its URL regex, and the feature
    # request was closed upstream as "wontfix"). For those, one Apify call
    # gets us both the caption (for the troll filter below) and the slide
    # image URLs, so we stash the full result to reuse after the filter.
    # Instagram Reels similarly can't go through yt-dlp reliably (Instagram
    # aggressively blocks datacenter IPs) — one Apify call gets us the
    # caption, the direct video URL, AND the top comments all at once, so
    # that's stashed too and reused below (skipping a second comments call).
    slideshow_data = None
    instagram_data = None
    if is_slideshow(url):
        try:
            slideshow_data = fetch_slideshow_post(url)
            meta = {
                "title": slideshow_data["title"],
                "description": slideshow_data["description"],
                "uploader": slideshow_data.get("uploader", ""),
            }
            print(f"[Meta] (slideshow) Title: {meta['title'][:60]}")
        except RuntimeError as e:
            raise HTTPException(422, f"Could not fetch slideshow info: {e}")
    elif is_instagram_url(url):
        try:
            instagram_data = fetch_instagram_post(url)
            meta = {
                "title": instagram_data["title"],
                "description": instagram_data["description"],
                "uploader": instagram_data["uploader"],
            }
            print(f"[Meta] (Instagram) Title: {meta['title'][:60]}")
        except RuntimeError as e:
            raise HTTPException(422, f"Could not fetch Instagram post info: {e}")
    else:
        try:
            meta = fetch_metadata(url)
            print(f"[Meta] Title: {meta['title'][:60]}")
        except RuntimeError as e:
            raise HTTPException(422, f"Could not fetch video info: {e}")

    # ── Layer 4: troll filter — Claude Haiku (~$0.0003) ───────────────────────
    is_travel, reason, troll_cost_usd = check_is_travel(
        video_id,
        meta["title"],
        meta["description"],
    )
    print(f"[TrollFilter] is_travel={is_travel}  reason={reason}")

    if not is_travel:
        raise HTTPException(
            422,
            f"This video doesn't appear to be travel content ({reason}). "
            "Please paste a link to a travel vlog or destination video."
        )

    # ── Layers 5–7: download → frames → multimodal AI ────────────────────────
    with tempfile.TemporaryDirectory() as tmp:

        if is_slideshow(url):
            # Images URLs were already fetched above — just download them.
            try:
                frames = download_slideshow_images(slideshow_data["image_urls"], tmp)
                print(f"[Slideshow] Downloaded {len(frames)} slide images")
            except RuntimeError as e:
                raise HTTPException(422, f"Slideshow download failed: {e}")
        elif is_instagram_url(url):
            if instagram_data.get("is_carousel"):
                # Photo-carousel ("Sidecar") post, Nov 2026 fix (item 3) —
                # mirrors the slideshow branch above: no video to download
                # or extract frames from, the carousel images themselves
                # ARE the frames.
                try:
                    frames = download_instagram_carousel_images(
                        instagram_data["image_urls"], tmp
                    )
                    print(f"[Instagram] Downloaded {len(frames)} carousel images")
                except RuntimeError as e:
                    raise HTTPException(422, f"Instagram carousel download failed: {e}")
            else:
                # Video URL was already resolved above by the same Apify call.
                try:
                    video_path = download_instagram_video(instagram_data["video_url"], tmp)
                    print(f"[Instagram] Downloaded video → {video_path}")
                except RuntimeError as e:
                    raise HTTPException(422, f"Instagram video download failed: {e}")

                try:
                    frames = extract_frames(video_path, tmp, max_frames)
                    print(f"[Frames] Extracted {len(frames)} frames")
                except RuntimeError as e:
                    raise HTTPException(500, f"Frame extraction failed: {e}")
        else:
            # Regular video post — download then extract evenly-spaced frames
            try:
                video_path = download_video(url, tmp)
                print(f"[Download] {video_path}")
            except RuntimeError as e:
                raise HTTPException(422, f"Video download failed: {e}")

            try:
                frames = extract_frames(video_path, tmp, max_frames)
                print(f"[Frames] Extracted {len(frames)} frames")
            except RuntimeError as e:
                raise HTTPException(500, f"Frame extraction failed: {e}")

        # ── Layer 7a: fetch real comments early (non-fatal) ───────────────────
        # Fetched BEFORE the AI analysis (not after) so they can be used as
        # an identification aid — see analyse_frames' docstring. Instagram's
        # comments were already fetched in the same Apify call above, so
        # reuse those instead of an unnecessary second network call.
        raw_comments: list[dict] = []
        if instagram_data is not None:
            raw_comments = instagram_data.get("comments", [])
            print(f"[Comments] Using {len(raw_comments)} Instagram comments (already fetched)")
        else:
            try:
                raw_comments = fetch_top_comments(url, max_comments=15)
                print(f"[Comments] Fetched {len(raw_comments)} real TikTok comments")
            except Exception as e:
                print(f"[Comments] Fetch failed (non-fatal): {e}")

        # Claude multimodal analysis
        # Item 7 (Nov 2026): pass the video's own title/description along
        # as a free, zero-extra-cost identification aid — see
        # analyse_frames' `caption` docstring. Free because meta was
        # already fetched above (Layer 3) for the troll filter; this is
        # just reusing it.
        caption_text = f"{meta.get('title', '')}\n{meta.get('description', '')}".strip()
        # Dec 2026 fix (Gerry, live test): TikTok's own auto-generated
        # ("ASR") captions are the actual spoken-narration transcript —
        # catches a place the creator only ever SAYS out loud (never
        # shown on-screen, never typed in the caption). meta["subtitles"]
        # only exists on the regular-TikTok path (fetch_metadata) — .get()
        # safely yields nothing for the slideshow/Instagram paths above,
        # which don't have an equivalent caption track to offer yet.
        try:
            transcript_text = fetch_video_transcript(meta.get("subtitles") or {})
            if transcript_text:
                print(f"[Transcript] Got {len(transcript_text)} chars of narration (ASR captions)")
        except Exception as e:
            print(f"[Transcript] Unexpected failure (non-fatal, falls back to frames-only): {e}")
            transcript_text = ""

        # Dec 21 2026 fix (Gerry): step 1 above (--impersonate chrome in
        # fetch_metadata) did NOT fix it — confirmed live via
        # /admin/debug-transcript that TikTok still withholds its own ASR
        # captions for some videos even with that fix. Step 2: transcribe
        # the video's own audio ourselves with OpenAI, but ONLY when
        # TikTok's own captions came back empty (this is a fallback, not a
        # second opinion — never run both). "subtitles" in meta is only
        # true on the regular-TikTok path (where video_path, from
        # download_video above, also always exists) — slideshow/Instagram
        # posts never reach this. transcribe_audio_openai itself enforces
        # Gerry's other conditions (under 5 minutes, never breaks
        # generation if OPENAI_API_KEY is missing or the call errors); the
        # cost of a call that actually produced a transcript is recorded
        # here, once, for the admin dashboard.
        openai_transcribe_cost_usd = 0.0
        if not transcript_text and "subtitles" in meta:
            transcript_text, openai_transcribe_cost_usd = transcribe_audio_openai(
                video_path, meta.get("duration", 0)
            )
            if transcript_text:
                print(f"[Transcript] Got {len(transcript_text)} chars via OpenAI gpt-transcribe (${openai_transcribe_cost_usd:.4f})")
                database.increment_openai_transcription_usage(meta.get("duration", 0), openai_transcribe_cost_usd)

        try:
            itinerary, ai_price_category, ai_tags, ai_cost_usd = analyse_frames(
                frames, comments=raw_comments, caption=caption_text, transcript=transcript_text
            )
            itinerary.generation_cost_usd = troll_cost_usd + ai_cost_usd + openai_transcribe_cost_usd
            print(f"[Cost] ${itinerary.generation_cost_usd:.4f} "
                  f"(troll ${troll_cost_usd:.4f} + analysis ${ai_cost_usd:.4f}"
                  f"{f' + transcribe ${openai_transcribe_cost_usd:.4f}' if openai_transcribe_cost_usd else ''})")
            print(f"[AI] Destination: {itinerary.destination} — "
                  f"{sum(len(d.stops) for d in itinerary.days)} stops across "
                  f"{len(itinerary.days)} days")
        except Exception as e:
            raise HTTPException(500, f"AI analysis failed: {e}")

        # Task 14 route-quality pass: drop a "sight" stop the AI pulled
        # twice from two different segments of the same video (confirmed
        # live — see dedupe_landmark_stops' docstring). Runs before the
        # Places enrichment below so a dropped duplicate never wastes a
        # Places call on itself either. Non-fatal and narrow by design —
        # never touches hotel/food, which can legitimately repeat.
        try:
            dropped = dedupe_landmark_stops(itinerary)
            if dropped:
                print(f"[Dedup] Removed {dropped} duplicate sight stop(s)")
        except Exception as e:
            print(f"[Dedup] Failed (non-fatal): {e}")

        # Dec 23 2026 (Gerry route-quality pass) — the day-grouping
        # prompt's "~3 big visits a day" rule isn't reliable on its own
        # (same video produced a well-paced run and a 6-stop single-day
        # run back to back) — enforce it in code instead of just hoping.
        # Runs before Places enrichment so a freshly-split day gets its
        # own anchor/re-clustering, not one shared with stops that just
        # moved off it.
        try:
            splits_made = enforce_day_pacing_cap(itinerary)
            if splits_made:
                print(f"[Pacing] Split {splits_made} overloaded day(s) to respect the ~3-big-visit cap")
        except Exception as e:
            print(f"[Pacing] enforce_day_pacing_cap failed (non-fatal): {e}")

        # ── Layer 7a: reject "can't identify a destination" results ─────────────
        # ai_analyzer's system prompt tells the model to output the literal
        # sentinel "UNKNOWN" for destination when it can't confidently identify
        # a real place (e.g. a home-cooking or studio vlog that slipped past the
        # cheap troll filter). Catch that here, before any caching/enrichment/
        # saving happens, and give the visitor a clean, friendly rejection
        # instead of a fabricated itinerary full of invented "Unknown" hotels
        # and flights.
        if not itinerary.destination or itinerary.destination.strip().upper() == "UNKNOWN":
            raise HTTPException(
                422,
                "This video doesn't look like a travel video. Please try another."
            )

        # ── Layer 7b: enrich with Google Places photos ────────────────────────
        try:
            enrich_itinerary_with_photos(itinerary)
        except Exception as e:
            print(f"[Places] Enrichment failed (non-fatal): {e}")

        # Oct 23 sprint item 13 route-quality pass: drop any stop that's
        # both generic (AI couldn't confirm a real name) AND unresolved
        # (Places just above found nothing to anchor it to either) — see
        # drop_unresolved_generic_stops' docstring. Must run after the
        # enrichment call above (needs the real lat/lng outcome) and
        # before the grounded-description pass below (no point spending
        # that call on a stop about to be dropped anyway).
        try:
            dropped_generic = drop_unresolved_generic_stops(itinerary)
            if dropped_generic:
                print(f"[Cleanup] Removed {dropped_generic} unresolved generic stop(s)")
        except Exception as e:
            print(f"[Cleanup] drop_unresolved_generic_stops failed (non-fatal): {e}")

        # ── Layer 7c: task 8 — rewrite descriptions grounded ONLY in Places
        # facts + the AI's own raw video observations ──────────────────────
        # Must run AFTER enrichment above (needs each stop's place_type/
        # address/area_label, which enrich_itinerary_with_photos just
        # populated — rating/price_level/opening_hours_weekly are also read
        # below but will be 0/""/[] for every video-route stop since Oct
        # 2026's cost review: places._search_places now asks Google for
        # only the Pro-tier fields for video routes, not rating/priceLevel/
        # openingHours, which are Enterprise-tier and have a 5x smaller
        # free monthly quota — see places._FACT_FIELDS_MASK_SUFFIX_PRO.
        # generate_grounded_descriptions' own system prompt already tells
        # the model 0/empty means "Google has no data", not "zero stars",
        # so this degrades safely rather than fabricating a rating) and
        # also uses each stop's CURRENT `description` as video_notes —
        # enrich_itinerary_with_photos
        # never touches that field, so at this point it's still exactly
        # what analyse_frames' Sonnet call wrote from the video frames (see
        # SYSTEM_PROMPT's "description" field — the raw, unpolished
        # material this pass is allowed to draw from). Non-fatal: on any
        # failure every stop just keeps its original video-derived
        # description rather than being left half-updated.
        try:
            stop_inputs = [
                {
                    "name": stop.name,
                    "video_notes": stop.description,
                    "place_type": stop.place_type,
                    "address": stop.address,
                    "area_label": stop.area_label,
                    "rating": stop.rating,
                    "user_rating_count": stop.user_rating_count,
                    "price_level": stop.price_level,
                    "opening_hours_weekly": stop.opening_hours_weekly,
                }
                for day in itinerary.days for stop in day.stops
            ]
            grounded, grounding_cost_usd = generate_grounded_descriptions(stop_inputs)
            for day in itinerary.days:
                for stop in day.stops:
                    if stop.name in grounded:
                        stop.description = grounded[stop.name]
            itinerary.generation_cost_usd += grounding_cost_usd
            print(f"[Places] Grounded descriptions: {len(grounded)}/{len(stop_inputs)} stop(s) (${grounding_cost_usd:.4f})")
        except Exception as e:
            print(f"[Places] Grounded description generation failed (non-fatal): {e}")

        # Themed "Rent a car in {city}" banner photo — only worth fetching
        # when the AI actually recommended a car for this trip. Non-fatal:
        # an empty car_rental_photo_url just means the frontend's existing
        # icon+gradient placeholder is shown instead, same as before this
        # existed.
        if itinerary.car_rental_recommended:
            try:
                photo_url, attribution = get_car_rental_photo_unsplash(itinerary.destination)
                itinerary.car_rental_photo_url = photo_url
                itinerary.car_rental_attribution = attribution
            except Exception as e:
                print(f"[Places] Car rental photo fetch failed (non-fatal): {e}")

        itinerary.comments = [Comment(**c) for c in raw_comments]

    return itinerary, meta, ai_price_category, ai_tags, transcript_text


def _extract_stops_from_second_video(url: str, max_frames: int) -> tuple[list[dict], str, str, float]:
    """
    Dec 24 2026 round 10 (Gerry: "Маршрут от няколко видеа — поставям
    линк към друго видео на същия създател, системата извлича местата от
    него (както при генериране)") — the admin panel's new "Add stops
    from another video" button: runs the SAME multimodal-analysis chain
    as _run_generation_pipeline (metadata → troll filter → download/
    frames → transcript → Claude Sonnet analysis → dedupe → UNKNOWN gate
    → Places photo enrichment → drop-unresolved-generic cleanup →
    grounded descriptions), but for a video that is NOT becoming its own
    route — its stops are only ever going to be merged into an EXISTING
    route the admin picks from a checklist. So two steps of the full
    pipeline are deliberately skipped: enforce_day_pacing_cap (it
    reshuffles/splits the SOURCE video's own day grouping, which is
    thrown away here anyway — only the flat stop list survives) and the
    car-rental banner photo (a whole-route field, meaningless for a
    handful of merged-in stops).

    This duplicates rather than reuses _run_generation_pipeline's body.
    That's deliberate, not an oversight: the two have different success
    shapes (this one returns a flat stop list + transcript text, never a
    database write) and different skip-lists, and this codebase already
    has multiple call sites that replicate pieces of the pipeline this
    way (see e.g. admin_backfill_places_facts's own direct
    generate_grounded_descriptions call) rather than threading extra
    mode flags through one shared function — safer than risking a
    regression in the paid pipeline that every real route generation
    depends on, for the sake of a smaller diff here.

    Returns (stops_as_dicts, destination, transcript_text, cost_usd).
    Raises HTTPException on any hard failure (not travel content, no
    destination identifiable, download/frame-extraction failure, etc.) —
    same error shapes as _run_generation_pipeline, so the admin sees the
    same kind of message POST /extract would have shown.
    """
    video_id = extract_video_id(url)

    if is_slideshow(url):
        try:
            slideshow_data = fetch_slideshow_post(url)
            meta = {"title": slideshow_data["title"], "description": slideshow_data["description"]}
        except RuntimeError as e:
            raise HTTPException(422, f"Could not fetch slideshow info: {e}")
    elif is_instagram_url(url):
        try:
            instagram_data = fetch_instagram_post(url)
            meta = {"title": instagram_data["title"], "description": instagram_data["description"]}
        except RuntimeError as e:
            raise HTTPException(422, f"Could not fetch Instagram post info: {e}")
    else:
        instagram_data = None
        try:
            meta = fetch_metadata(url)
        except RuntimeError as e:
            raise HTTPException(422, f"Could not fetch video info: {e}")

    is_travel, reason, troll_cost_usd = check_is_travel(video_id, meta["title"], meta["description"])
    if not is_travel:
        raise HTTPException(422, f"This video doesn't appear to be travel content ({reason}).")

    with tempfile.TemporaryDirectory() as tmp:
        if is_slideshow(url):
            try:
                frames = download_slideshow_images(slideshow_data["image_urls"], tmp)
            except RuntimeError as e:
                raise HTTPException(422, f"Slideshow download failed: {e}")
        elif is_instagram_url(url):
            if instagram_data.get("is_carousel"):
                try:
                    frames = download_instagram_carousel_images(instagram_data["image_urls"], tmp)
                except RuntimeError as e:
                    raise HTTPException(422, f"Instagram carousel download failed: {e}")
            else:
                try:
                    video_path = download_instagram_video(instagram_data["video_url"], tmp)
                except RuntimeError as e:
                    raise HTTPException(422, f"Instagram video download failed: {e}")
                try:
                    frames = extract_frames(video_path, tmp, max_frames)
                except RuntimeError as e:
                    raise HTTPException(500, f"Frame extraction failed: {e}")
        else:
            try:
                video_path = download_video(url, tmp)
            except RuntimeError as e:
                raise HTTPException(422, f"Video download failed: {e}")
            try:
                frames = extract_frames(video_path, tmp, max_frames)
            except RuntimeError as e:
                raise HTTPException(500, f"Frame extraction failed: {e}")

        raw_comments: list[dict] = []
        if instagram_data is not None:
            raw_comments = instagram_data.get("comments", [])
        else:
            try:
                raw_comments = fetch_top_comments(url, max_comments=15)
            except Exception as e:
                print(f"[Comments] Fetch failed (non-fatal): {e}")

        caption_text = f"{meta.get('title', '')}\n{meta.get('description', '')}".strip()
        try:
            transcript_text = fetch_video_transcript(meta.get("subtitles") or {})
        except Exception as e:
            print(f"[Transcript] Unexpected failure (non-fatal): {e}")
            transcript_text = ""

        openai_transcribe_cost_usd = 0.0
        if not transcript_text and "subtitles" in meta:
            transcript_text, openai_transcribe_cost_usd = transcribe_audio_openai(video_path, meta.get("duration", 0))
            if transcript_text:
                database.increment_openai_transcription_usage(meta.get("duration", 0), openai_transcribe_cost_usd)

        try:
            itinerary, _price_category, _tags, ai_cost_usd = analyse_frames(
                frames, comments=raw_comments, caption=caption_text, transcript=transcript_text
            )
        except Exception as e:
            raise HTTPException(500, f"AI analysis failed: {e}")

        total_cost_usd = troll_cost_usd + ai_cost_usd + openai_transcribe_cost_usd

        if not itinerary.destination or itinerary.destination.strip().upper() == "UNKNOWN":
            raise HTTPException(422, "This video doesn't look like a travel video. Please try another.")

        try:
            dedupe_landmark_stops(itinerary)
        except Exception as e:
            print(f"[Dedup] Failed (non-fatal): {e}")

        try:
            enrich_itinerary_with_photos(itinerary)
        except Exception as e:
            print(f"[Places] Enrichment failed (non-fatal): {e}")

        try:
            drop_unresolved_generic_stops(itinerary)
        except Exception as e:
            print(f"[Cleanup] drop_unresolved_generic_stops failed (non-fatal): {e}")

        try:
            stop_inputs = [
                {
                    "name": stop.name, "video_notes": stop.description, "place_type": stop.place_type,
                    "address": stop.address, "area_label": stop.area_label, "rating": stop.rating,
                    "user_rating_count": stop.user_rating_count, "price_level": stop.price_level,
                    "opening_hours_weekly": stop.opening_hours_weekly,
                }
                for day in itinerary.days for stop in day.stops
            ]
            grounded, grounding_cost_usd = generate_grounded_descriptions(stop_inputs)
            for day in itinerary.days:
                for stop in day.stops:
                    if stop.name in grounded:
                        stop.description = grounded[stop.name]
            total_cost_usd += grounding_cost_usd
        except Exception as e:
            print(f"[Places] Grounded description generation failed (non-fatal): {e}")

        all_stops = [stop.model_dump() for day in itinerary.days for stop in day.stops]
        return all_stops, itinerary.destination, transcript_text, total_cost_usd


# ── Task 15 follow-up (Gerry's Nov 2026 feedback) ───────────────────────────
# In-process guard against two near-simultaneous stale cache hits for the
# same video_id both kicking off a paid background regeneration — this app
# runs as a single uvicorn worker (see Dockerfile), so a plain module-level
# set is enough; no cross-process lock needed.
_auto_regenerating_video_ids: set[str] = set()


def _finish_regeneration(video_id: str, itinerary: Itinerary, pipeline_version: str, quality_check: dict | None, transcript_text: str = "") -> str | None:
    """
    Shared decision point for every path that just finished re-running the
    full generation pipeline on an EXISTING route's original video — the
    admin panel's "Generate again" button (admin_regenerate below) and the
    auto-regenerate-on-stale-cache-hit background task
    (_auto_regenerate_stale_route below).

    An approved route is live and public, so Gerry must review a content
    change before visitors see it (Gerry, Nov 2026, point 3): the fresh
    result is stored as a pending regeneration
    (database.save_pending_regeneration) instead of being applied, and
    Gerry approves or discards it later from the admin panel's old-vs-new
    comparison view.

    A pending/rejected route has no live audience yet, so there's nothing
    to protect — the fresh result is applied immediately
    (database.save_regenerated_itinerary), exactly as "Generate again"
    behaved before this rule existed.

    Returns "pending", "applied", or None if video_id doesn't exist.
    """
    status = database.get_route_status(video_id)
    if status is None:
        return None
    # Dec 23 2026 — save the freshly-fetched transcript either way (same
    # source video regardless of branch below); harmless if a "pending"
    # regeneration is later discarded, since it's the same video's own
    # narration, not itinerary content that needs Gerry's review.
    database.save_route_transcript(video_id, transcript_text)
    if status == "approved":
        database.save_pending_regeneration(video_id, itinerary, pipeline_version=pipeline_version, quality_check=quality_check)
        return "pending"
    database.save_regenerated_itinerary(video_id, itinerary, pipeline_version=pipeline_version)
    if quality_check:
        database.save_quality_check(video_id, quality_check)
    return "applied"


def _auto_regenerate_stale_route(video_id: str, url: str, max_frames: int):
    """
    Task 15 cache-versioning (Gerry's Nov 2026 feedback, point 2 — narrowed
    2026-11-24): runs via FastAPI's BackgroundTasks AFTER a stale-pipeline-
    version cache HIT has already been returned to whoever requested it —
    so it never slows down or risks their request — then re-runs the full
    paid pipeline on the same source video and applies it immediately via
    _finish_regeneration.

    Only ever called for a pending/rejected route (the /extract cache-hit
    call site filters out approved routes before queuing this) — nobody's
    looking at that content yet, so applying it immediately is safe. An
    approved route never reaches this function; it only regenerates when
    Gerry clicks "Generate again" herself (admin_regenerate below), which
    goes through the same _finish_regeneration but still routes an approved
    result to a pending review instead of applying it.

    Guarded by _auto_regenerating_video_ids so two near-simultaneous stale
    hits for the same video_id can't both trigger a paid regeneration.
    """
    if video_id in _auto_regenerating_video_ids:
        return
    _auto_regenerating_video_ids.add(video_id)
    try:
        print(f"[AutoRegenerate] {video_id} — stale pipeline_version, regenerating in background")
        itinerary, meta, ai_price_category, ai_tags, transcript_text = _run_generation_pipeline(
            url, video_id, max_frames
        )
        qc_result = None
        try:
            qc_result = ai_quality_check(itinerary, transcript_text=transcript_text)
        except Exception as e:
            print(f"[AutoRegenerate] {video_id} quality check failed (non-fatal): {e}")

        mode = _finish_regeneration(video_id, itinerary, PIPELINE_VERSION, qc_result, transcript_text=transcript_text)
        if mode is None:
            print(f"[AutoRegenerate] {video_id} vanished before background regeneration finished — dropping result")
        elif mode == "pending":
            print(f"[AutoRegenerate] {video_id} done — APPROVED route, saved as PENDING review (not yet live)")
        else:
            print(f"[AutoRegenerate] {video_id} done — applied immediately (no live audience to protect)")
    except Exception as e:
        print(f"[AutoRegenerate] {video_id} failed (non-fatal, cached content keeps serving): {e}")
    finally:
        _auto_regenerating_video_ids.discard(video_id)


@app.post("/extract", response_model=ExtractResponse)
def extract(req: ExtractRequest, background_tasks: BackgroundTasks):
    url = req.url.strip()
    if not url.startswith("http"):
        raise HTTPException(400, "Invalid URL — must start with http or https")

    # Resolve TikTok short share links (vm.tiktok.com/..., tiktok.com/t/...)
    # to their canonical form BEFORE computing video_id — otherwise the
    # same video shared/copied twice can get two different short links
    # (TikTok embeds a per-share tracking code), missing the cache and
    # triggering a second paid generation for content already on file.
    url = resolve_canonical_url(url)

    # ── Layer 0: supported-platform gate ───────────────────────────────────────
    # Checked before touching the cache or spending anything — a YouTube (or
    # any other non-TikTok/Instagram) link gets one clean, friendly rejection
    # instead of an eventual confusing yt-dlp failure further down.
    if not is_supported_platform(url):
        raise HTTPException(
            422,
            "We support TikTok and Instagram videos right now. "
            "Please paste a link from one of those."
        )

    # ── Layer 0b: profile-link gate (item 4, Nov 2026) ─────────────────────────
    # A link to a profile (not one specific video/post) used to fall
    # through to fetch_metadata/yt-dlp and fail with a confusing generic
    # error. index.html's client-side isProfileLink() already catches the
    # common case before this is ever reached — this is defense-in-depth
    # for a direct API call.
    if is_profile_link(url):
        raise HTTPException(
            422,
            "Paste a link to a video, not a profile."
        )

    # ── Layer 1: stable video ID ──────────────────────────────────────────────
    video_id = extract_video_id(url)
    print(f"\n[Request] {video_id}  {url}")

    # ── Layer 2: database cache check (FREE) ──────────────────────────────────
    cached = database.get_itinerary(video_id)
    if cached:
        if _is_unknown_destination(cached.destination):
            # A stale row from before the UNKNOWN-rejection fix existed —
            # don't serve it as a route. Same clean message a fresh
            # analysis gives now; the row itself gets purged by the
            # one-time /admin/clear-unknown-routes cleanup, not here.
            print(f"[Cache HIT] {video_id} is a stale UNKNOWN-destination row — rejecting")
            raise HTTPException(
                422,
                "This video doesn't look like a travel video. Please try another."
            )
        print(f"[Cache HIT] Serving {video_id} from database — $0 spent")

        # Task 15 cache-versioning (Gerry's Nov 2026 feedback, point 2 — then
        # narrowed 2026-11-24): a stale-pipeline route catches up to the
        # current pipeline automatically ONLY if it's pending/rejected —
        # nobody's looking at that content yet, so there's no harm in it
        # changing underneath a re-request. An APPROVED (live) route is
        # deliberately excluded here: Gerry already ran a one-time backfill
        # over every approved route, and does not want more pending-review
        # cards accumulating in the admin panel from background auto-
        # triggers — for an approved route, regeneration only ever happens
        # when she clicks "Generate again" herself (admin_regenerate below).
        # Skipped if one is already in flight, so repeated requests for the
        # same stale video_id don't pile up duplicate paid regenerations.
        if (
            cached.pipeline_version != PIPELINE_VERSION
            and video_id not in _auto_regenerating_video_ids
            and database.get_route_status(video_id) != "approved"
        ):
            print(f"[Cache HIT] {video_id} has stale pipeline_version "
                  f"({cached.pipeline_version or '(none)'} != {PIPELINE_VERSION}) — "
                  f"queuing a background regeneration")
            background_tasks.add_task(_auto_regenerate_stale_route, video_id, url, req.max_frames)

        return ExtractResponse(
            itinerary=cached,
            source="cache",
            video_id=video_id,
            cached=True,
        )
    print(f"[Cache MISS] {video_id} not in database — proceeding to AI pipeline")

    itinerary, meta, ai_price_category, ai_tags, transcript_text = _run_generation_pipeline(
        url, video_id, req.max_frames
    )

    # ── Layer 8: save to database ─────────────────────────────────────────────
    database.save_itinerary(video_id, url, itinerary, pipeline_version=PIPELINE_VERSION)
    # Dec 23 2026 — same transcript already fetched above, just kept this
    # time (see the transcript_text DB migration's docstring) so a later
    # AI Check can independently compare it against the saved stops.
    database.save_route_transcript(video_id, transcript_text)

    # ── Layer 9: AI Quality Check — Claude Haiku (~$0.001, non-fatal) ─────────
    # Runs automatically on every freshly generated route so a score is
    # already sitting on the card in the admin panel's Pending tab, with no
    # need to click "🤖 AI Check" manually. This only flags issues — it
    # never approves/rejects/publishes anything; that's always Gerry's call.
    try:
        qc_result = ai_quality_check(itinerary, transcript_text=transcript_text)
        database.save_quality_check(video_id, qc_result)
        print(f"[QualityCheck] {video_id} → score={qc_result['score']} status={qc_result['status']}")
    except Exception as e:
        print(f"[QualityCheck] Failed (non-fatal): {e}")

    # Homepage-grid curation fields: price/tags come from the AI's own
    # estimate above; creator_handle comes from yt-dlp's "uploader" field
    # (regular videos only — the Apify slideshow path doesn't return a
    # confirmed author field, so it's left blank for admins to fill in).
    creator_handle = meta.get("uploader", "")
    if creator_handle and not creator_handle.startswith("@"):
        creator_handle = f"@{creator_handle}"
    database.set_route_meta(video_id, ai_price_category, ai_tags, creator_handle)
    itinerary.creator_handle = creator_handle
    itinerary.price_category = ai_price_category
    itinerary.source_url = url

    return ExtractResponse(
        itinerary=itinerary,
        source="ai_generated",
        video_id=video_id,
        cached=False,
    )


# ── Reviews ────────────────────────────────────────────────────────────────

@app.post("/reviews", response_model=Review)
def create_review(review: ReviewCreate):
    """Saves a review left by a traveler for a specific route (video_id)."""
    name = review.name.strip()
    title = review.title.strip()
    text = review.text.strip()
    video_id = review.video_id.strip()

    if not video_id:
        raise HTTPException(400, "Missing video_id")
    if not name or not title or not text:
        raise HTTPException(400, "Name, title, and review text are required")
    if not (1 <= review.rating <= 5):
        raise HTTPException(400, "Rating must be between 1 and 5")
    if len(text) > 2000:
        raise HTTPException(400, "Review text is too long (max 2000 characters)")

    saved = database.save_review(video_id, name[:100], title[:150], review.rating, text)
    return Review(**saved)


@app.get("/reviews/{video_id}", response_model=ReviewsResponse)
def list_reviews(video_id: str):
    """Returns all reviews for a route, plus the average rating and count."""
    rows = database.get_reviews(video_id)
    reviews = [Review(**r) for r in rows]
    count = len(reviews)
    average = round(sum(r.rating for r in reviews) / count, 1) if count else 0.0
    return ReviewsResponse(reviews=reviews, average_rating=average, count=count)


# ── Creator map requests (Dec 29 2026, gogetway.com/creators) ───────────────

@app.post("/creator-requests", dependencies=[Depends(_creator_request_rate_limit)])
def submit_creator_request(req: CreatorRequestCreate):
    """
    The new gogetway.com/creators page's request form. Deliberately makes
    NO AI or Google Places call of any kind — "Без автоматично генериране.
    Това е форма за заявка, а картата я правя аз" (Gerry): this just
    queues the request (database.save_creator_request) and emails her
    (notifications.send_creator_request_email, non-fatal — see that
    function's docstring) so she can build the map by hand from the
    admin panel's new "Creator requests" tab.
    """
    # Honeypot (Gerry, Dec 29, before push: "Скрито поле (honeypot), което
    # ако е попълнено, заявката се отхвърля тихо") — a real visitor never
    # sees creators.html's hidden "website" field, so anything in it means
    # an automated bot filled every input it could find. "Тихо" means
    # exactly that: look identical to a real success (same {"status":
    # "ok"}, no 400/403) so the bot's own feedback loop never learns this
    # field is being checked — but skip the database write AND the email
    # entirely, same as if nothing had been submitted at all.
    if req.website.strip():
        return {"status": "ok"}

    name = req.name.strip()
    handle = req.handle.strip()
    email = req.email.strip()
    video_urls = [u.strip() for u in req.video_urls if u.strip()][:3]
    comment = req.comment.strip()[:500]  # same 500-char cap as the form's own maxlength

    if not name or not handle or not email:
        raise HTTPException(400, "Name, TikTok/Instagram handle, and email are required")
    if "@" not in email or " " in email:
        raise HTTPException(400, "Please enter a valid email address")
    if not video_urls:
        raise HTTPException(400, "Please include at least one video link")
    if not req.agreed_ownership:
        raise HTTPException(400, "You must confirm you own these videos before submitting")

    saved = database.save_creator_request(name[:100], handle[:100], email[:200], video_urls, comment)
    try:
        send_creator_request_email(saved)
    except Exception as e:
        print(f"[CreatorRequest] Email notification failed (non-fatal, request is still saved): {e}")
    return {"status": "ok"}


# The two admin endpoints for this feature (list + status update) live
# further down, next to admin_list_pending/admin_list_approved — they
# need Depends(verify_admin_secret), which isn't defined until later in
# this file, so they can't be declared up here. See
# admin_list_creator_requests / admin_set_creator_request_status below.


# ── Build Your Own Trip (Phase A: candidate search) ───────────────────────────

_TRIP_BUDGET_TIERS = {"cheap", "mid", "luxury"}
_TRIP_CACHE_TTL_DAYS = 30


def _normalize_activity_types(raw: list[str]) -> list[str]:
    """
    Strips/lowercases each slug, drops anything not in
    places._ACTIVITY_TYPE_QUERY_TERMS, and dedupes — order-preserving.
    Empty input (the default, old behavior) returns [].
    """
    normalized: list[str] = []
    for t in raw or []:
        slug = (t or "").strip().lower()
        if slug and slug in _ACTIVITY_TYPE_QUERY_TERMS and slug not in normalized:
            normalized.append(slug)
    return normalized


@app.post("/trip/candidates", response_model=TripCandidatesResponse, dependencies=[Depends(_trip_candidates_rate_limit)])
def get_trip_candidates(req: TripCandidatesRequest):
    """
    "Build Your Own Trip" secondary feature — Phase A (backend only, no
    frontend yet). Returns a curated, budget-appropriate list of candidate
    attractions for a destination: a broad Places search
    (places.search_attractions_broad), optionally combined with one Text
    Search per requested activity type (places.search_activities_by_type —
    e.g. "nightlife", "history"), deduplicated (trip_builder.dedupe_places)
    so the AI curation pass never sees the same place twice. Filtered for
    open/budget-fit (trip_builder.is_open / filter_candidates_by_budget), then run through
    an AI curation pass (trip_builder.curate_candidates) that drops
    junk/duplicates and rewrites descriptions in site tone. Cached by
    (city, budget, activity_types) — see
    database.get_trip_candidates_cache/save_trip_candidates_cache.

    activity_types is optional; empty (the default) is the original
    attractions-only behavior, unchanged.
    """
    city = req.destination.strip()
    budget = req.budget.strip().lower()
    if not city:
        raise HTTPException(400, "Missing destination")
    if budget not in _TRIP_BUDGET_TIERS:
        raise HTTPException(400, f"budget must be one of: {', '.join(sorted(_TRIP_BUDGET_TIERS))}")
    activity_types = _normalize_activity_types(req.activity_types)

    cached = database.get_trip_candidates_cache(city, budget, activity_types)
    if cached is not None:
        print(f"[TripBuilder] Cache HIT for {city} / {budget} / activity_types={activity_types or 'none'} ({len(cached)} candidates)")
        return TripCandidatesResponse(
            destination=city, budget=budget,
            candidates=[TripCandidate(**c) for c in cached],
            cached=True,
        )

    print(f"[TripBuilder] Cache MISS for {city} / {budget} / activity_types={activity_types or 'none'} — searching Places")
    # Timing breakdown confirmed live (Phase G latency investigation):
    # Places search is fast (~0.6-1s consistently across several tested
    # destinations) — the AI curation call below is the real cost, 15-24s
    # for a typical 20-27 candidate list. That's inherent Haiku generation
    # time for a full-batch JSON rewrite (one description + category +
    # is_free + estimated_price + is_full_day per candidate), not a
    # server/worker config issue — no Gunicorn/Uvicorn timeout involved,
    # plain single-worker uvicorn with no request timeout configured
    # anywhere in this stack. curate_candidates' description length was
    # tightened (max ~15 words, was unconstrained) as a real but modest
    # latency win — a bigger reduction would need either fewer output
    # fields per candidate or a streaming/progressive-display rework.
    # Root cause of Gerry's "attractions take 4 minutes" report (confirmed
    # live, 2026-12-05): "Mix of Everything" selects every activity type, so
    # this used to run 1 broad search + up to 8 per-activity-type Text
    # Search calls SEQUENTIALLY (each ~0.6-1s, but real-world latency spikes
    # pushed the total well past that), then handed ALL of it — unbounded,
    # sometimes 60-140 raw candidates — to a single AI curation call, whose
    # cost scales with input size. Fix is two independent changes: (1) run
    # the per-activity-type searches in parallel (ThreadPoolExecutor) since
    # they're independent network calls with no shared state, and (2) cap
    # what goes into the one curation call to the top _CURATION_PAYLOAD_CAP
    # candidates by prominence (rating-weighted by review count, so a
    # handful of 5-star/1-review places can't crowd out well-reviewed ones)
    # — the curation pass was never meant to rank a 100+ item list, just
    # polish an already-reasonable one.
    _t_places_start = time.time()
    raw_places = search_attractions_broad(city)
    for p in raw_places:
        p["_section"] = "attraction"
        p["_activity_type"] = ""
    if activity_types:
        with ThreadPoolExecutor(max_workers=len(activity_types)) as pool:
            results = pool.map(lambda t: search_activities_by_type(city, t), activity_types)
        for activity_type, activity_places in zip(activity_types, results):
            for p in activity_places:
                p["_section"] = "activity"
                p["_activity_type"] = activity_type
            raw_places += activity_places
    _t_places_done = time.time()
    # Order-preserving/first-occurrence-wins — a place found by both the
    # attraction search (appended first) and an activity search correctly
    # keeps its "attraction" tag.
    raw_places = dedupe_places(raw_places)
    # Real bug this fixes (Gerry, Dec 2026, live test): a "China" search
    # returned "Wo Hop · Chinese Restaurant · Manhattan" — Google's Text
    # Search textQuery alone isn't geographically restrictive. One extra
    # Places lookup (resolve_destination_country — already used elsewhere
    # for visa-by-country, reused here) resolves `city` to its real
    # country, then every raw result outside that country is dropped
    # before anything else sees them. Skips filtering entirely if the
    # destination itself can't be resolved, rather than risk wiping out a
    # genuine destination's candidates over a geocoding gap.
    destination_country_code = resolve_destination_country(city).get("code", "")
    raw_places = filter_places_by_destination_country(raw_places, destination_country_code)
    # filter_candidates_by_budget (not a flat fits_budget filter) buckets by
    # (_section, _activity_type) so a "food" search's budget fit is judged
    # only against other food results, and falls back to that bucket's
    # cheapest-priced places rather than dropping it to zero — see its own
    # docstring for the Rome "zero restaurants" bug this fixes.
    open_places = [p for p in raw_places if trip_place_is_open(p)]
    fitted = filter_candidates_by_budget(open_places, budget)
    _CURATION_PAYLOAD_CAP = 60
    if len(fitted) > _CURATION_PAYLOAD_CAP:
        fitted.sort(key=lambda p: p.get("rating", 0) * math.log(p.get("userRatingCount", 0) + 1), reverse=True)
        print(f"[TripBuilder] {city}/{budget}: {len(fitted)} fit budget, capping to top "
              f"{_CURATION_PAYLOAD_CAP} by prominence before AI curation")
        fitted = fitted[:_CURATION_PAYLOAD_CAP]
    curated, cost_usd = curate_candidates(city, fitted)
    _t_curation_done = time.time()
    print(f"[TripBuilder] {city}/{budget}: {len(raw_places)} raw (deduped across "
          f"{1 + len(activity_types)} search(es)) -> {len(fitted)} fit budget -> "
          f"{len(curated)} after AI curation (${cost_usd:.4f}) — "
          f"places={round((_t_places_done - _t_places_start) * 1000)}ms curation={round((_t_curation_done - _t_places_done) * 1000)}ms")

    if curated:
        database.save_trip_candidates_cache(city, budget, curated, activity_types=activity_types, ttl_days=_TRIP_CACHE_TTL_DAYS)
    else:
        # Never cache an empty result — an empty `curated` list is far more
        # likely to be a transient failure upstream (AI curation call
        # error, Places hiccup) than a genuine "this city has zero
        # attractions". Caching it would lock every future visitor out of
        # real results for up to _TRIP_CACHE_TTL_DAYS (30 days) for this
        # exact (city, budget, activity_types) combination — confirmed live
        # for Edinburgh (2026-10-08). Simply not caching means a real
        # empty-destination case just gets re-searched fresh every time,
        # which is a safe, cheap fallback compared to serving a wrong
        # cached "nothing" to a popular city for a month.
        print(f"[TripBuilder] {city}/{budget}: 0 candidates after curation — NOT caching "
              f"(likely a transient failure, not a genuine empty destination)")
    return TripCandidatesResponse(
        destination=city, budget=budget,
        candidates=[TripCandidate(**c) for c in curated],
        cached=False,
    )


@app.post("/vibe-quiz/match", response_model=VibeQuizMatchResponse)
def get_vibe_quiz_match(req: VibeQuizMatchRequest):
    """
    Thin wrapper around ai_analyzer.generate_vibe_match — the homepage
    "find your travel vibe" quiz's destination match, reasoned over all 7
    answers by Claude instead of index.html's old fixed ~20-destination
    list. No caching: each traveler's 7 answers are effectively unique, so
    there's nothing worth caching. Never raises, per generate_vibe_match's
    own non-fatal contract — an empty destination tells the frontend to
    fall back to its own static-list matching rather than breaking the quiz.
    """
    if not req.answers:
        raise HTTPException(400, "Missing answers")
    match, _cost = generate_vibe_match([a.model_dump() for a in req.answers])
    return VibeQuizMatchResponse(destination=match.get("destination", ""), blurb=match.get("blurb", ""))


_VALID_MONTHS = {
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
}

# Serializes generate_month_calendar() regeneration. Originally added
# because concurrent cold-cache GET /destinations/by-month requests each
# raced their own full 6-region regeneration, contending for Anthropic
# capacity and letting a partial result silently overwrite a complete
# one (a live month ended up missing entire regions). That auto-
# regeneration path is gone as of v10 (see get_month_destinations'
# comment) — regeneration now only happens via the admin-only
# /admin/regenerate-month-calendar — but this lock is kept so that two
# overlapping manual triggers still can't race each other the same way.
_month_calendar_regen_lock = threading.Lock()


@app.get("/destinations/by-month", response_model=MonthDestinationsResponse)
def get_month_destinations(month: str):
    """
    Homepage "Best places to visit this month" section — every real
    destination genuinely well-suited to `month`, up to ~10 PER continent
    (not ~10 total — see ai_analyzer.TARGET_PER_REGION_MONTH), each with a
    real seasonal reason, a region (for the homepage's own continent
    filter — narrows this potentially-60-ish-item list back down to a
    manageable one), and a real photo. The text (name + reason + region)
    comes from ai_analyzer.generate_month_calendar, one call per
    continent so a destination's picks only ever compete against others
    in the SAME region for that region's own per-month cap, and a
    destination may legitimately appear in more than one month (see that
    function's docstring for why the previous single-call, whole-year-
    unique design didn't hold up under a raised target) — cached hard,
    long-term (database.get/save_month_destinations_cache).

    v10 (Nov 2026): this endpoint no longer auto-regenerates on a cache
    miss. It used to — a miss for ANY month regenerated and re-cached
    every month (across all 6 regions) at once — but that auto-
    regeneration was the whole reason factual errors (a misnamed
    festival, a natural phenomenon placed in the wrong hemisphere's
    season) could silently reappear any time the 180-day TTL expired,
    with nobody re-checking the new output. Gerry's decision: this data
    is now verified once by hand and then frozen — see
    _month_calendar_regen_lock's comment below and
    /admin/regenerate-month-calendar, the only remaining way to
    regenerate it. A cache miss here just means it hasn't been generated
    yet (or was explicitly cleared) — it returns an empty list for that
    month rather than reintroducing uncontrolled regeneration.

    Photos are fetched separately, per destination, at request time via
    places._get_destination_gallery_unsplash(count=1) — itself cached, so
    this is a near-instant hit after the first visitor for any given
    destination, and self-heals if Unsplash was rate-limited on a prior
    attempt (that function's own short negative-result TTL), independent
    of the long-lived text cache above.
    """
    month = month.strip().lower()
    if month not in _VALID_MONTHS:
        raise HTTPException(400, f"month must be one of: {', '.join(sorted(_VALID_MONTHS))}")
    month = month.capitalize()

    cached = database.get_month_destinations_cache(month)
    if cached is None:
        cached = []

    enriched = []
    for d in cached:
        photo_url = ""
        try:
            gallery = _get_destination_gallery_unsplash(d["name"], count=1)
            photo_url = gallery[0]["url"] if gallery else ""
        except Exception:
            pass
        enriched.append({"name": d["name"], "reason": d["reason"], "region": d.get("region", ""), "photo_url": photo_url})

    return MonthDestinationsResponse(month=month, destinations=enriched)


@app.post("/trip/search-place", response_model=TripSearchResponse, dependencies=[Depends(_trip_search_place_rate_limit)])
def search_trip_place(req: TripSearchRequest):
    """
    Manual search-and-add: a free-text Places search for something the
    curated attraction/activity-type candidate lists didn't surface (e.g.
    the traveler knows a destination has diving but no diving operator
    made it into the AI-curated list). No caching (one-off, user-driven),
    and deliberately NOT budget-filtered — the traveler explicitly asked
    for this specific thing, so trip_builder.fits_budget doesn't apply
    here the way it does for /trip/candidates.
    """
    city = req.destination.strip()
    query = req.query.strip()
    if not city:
        raise HTTPException(400, "Missing destination")
    if not query:
        raise HTTPException(400, "Missing search query")
    raw_places = search_places_freetext(city, query)
    for p in raw_places:
        p["_section"] = "search"
    raw_places = dedupe_places(raw_places)
    open_places = [p for p in raw_places if trip_place_is_open(p)]
    curated, cost_usd = curate_candidates(city, open_places)
    print(f"[TripBuilder] Free-text search '{query}' in {city}: {len(raw_places)} raw -> "
          f"{len(open_places)} open -> {len(curated)} after AI curation (${cost_usd:.4f})")
    return TripSearchResponse(
        destination=city, query=query,
        candidates=[TripCandidate(**c) for c in curated],
    )


def _with_fresh_hotel_dates(hotel_dict: dict | None, city: str, nights: int) -> dict | None:
    """
    Task 7: rewrites a hotel dict's booking_url/expedia_url with dated
    Booking/Expedia links (see ai_analyzer._hotel_checkin_checkout_for_nights)
    computed RIGHT NOW, every call — deliberately applied AFTER any cache
    read (database.get_trip_hotel_cache has up to a 30-day TTL — see
    _TRIP_CACHE_TTL_DAYS below), never baked into the cached dict itself.
    Baking "30 days from today" into a value that can be served back up
    to 30 days later would mean the checkin date silently lands in the
    past for a near-expiry cache hit — same staleness trap Gerry flagged
    for "open now"/today's hours (task 8), just for dates instead of
    hours. hotel_to_recommendation_dict's own booking_url/expedia_url
    (date-less) are only ever an intermediate value overwritten here.
    """
    if not hotel_dict:
        return hotel_dict
    checkin, checkout = _hotel_checkin_checkout_for_nights(nights)
    query = f"{hotel_dict.get('name', '')} {city}".strip()
    hotel_dict = {**hotel_dict}
    hotel_dict["booking_url"] = _booking_affiliate_url(query, checkin, checkout)
    hotel_dict["expedia_url"] = _expedia_affiliate_url(query, checkin, checkout)
    return hotel_dict


@app.post("/trip/hotel", response_model=TripHotelResponse, dependencies=[Depends(_trip_hotel_rate_limit)])
def get_trip_hotel(req: TripHotelRequest):
    """
    "Build Your Own Trip" Phase B — recommends a single hotel matching the
    chosen budget tier, geographically anchored to whichever attractions
    the traveler selected from /trip/candidates. LOCKED LOGIC: the hotel is
    always open and 4.0+ rated regardless of budget (see
    trip_builder.pick_hotel) — "cheap" only changes the room-rate tier, not
    location quality. Cached by (city, budget, rough selection centroid) —
    see database.get_trip_hotel_cache/save_trip_hotel_cache.
    """
    city = req.destination.strip()
    budget = req.budget.strip().lower()
    if not city:
        raise HTTPException(400, "Missing destination")
    if budget not in _TRIP_BUDGET_TIERS:
        raise HTTPException(400, f"budget must be one of: {', '.join(sorted(_TRIP_BUDGET_TIERS))}")
    if not req.selected_attractions:
        raise HTTPException(400, "selected_attractions is required to anchor the hotel search")

    center = cluster_center([(a.lat, a.lng) for a in req.selected_attractions])
    if center is None:
        raise HTTPException(400, "selected_attractions had no usable coordinates")
    lat, lng = center

    # No trip length is known at this standalone preview endpoint
    # (TripHotelRequest carries no `days`) — 3 nights is the same default
    # ai_analyzer._hotel_checkin_checkout falls back to when it can't
    # parse a duration string either.
    _PREVIEW_HOTEL_NIGHTS = 3

    cached = database.get_trip_hotel_cache(city, budget, lat, lng)
    if cached is not None:
        print(f"[TripBuilder] Hotel cache HIT for {city} / {budget} near ({lat:.2f}, {lng:.2f})")
        return TripHotelResponse(
            destination=city, budget=budget,
            hotel=TripHotelRecommendation(**_with_fresh_hotel_dates(cached, city, _PREVIEW_HOTEL_NIGHTS)) if cached else None,
            cached=True,
        )

    print(f"[TripBuilder] Hotel cache MISS for {city} / {budget} near ({lat:.2f}, {lng:.2f}) — searching Places")
    raw_hotels = search_hotels_near(lat, lng, city)
    chosen = pick_hotel(raw_hotels, budget, anchor=(lat, lng))
    hotel_dict = hotel_to_recommendation_dict(chosen, city) if chosen else None
    print(f"[TripBuilder] {city}/{budget}: {len(raw_hotels)} raw hotels -> "
          f"{'picked ' + hotel_dict['name'] if hotel_dict else 'none qualified (4.0+ rating, within range)'}")

    database.save_trip_hotel_cache(city, budget, lat, lng, hotel_dict, ttl_days=_TRIP_CACHE_TTL_DAYS)
    hotel_dict = _with_fresh_hotel_dates(hotel_dict, city, _PREVIEW_HOTEL_NIGHTS)
    return TripHotelResponse(
        destination=city, budget=budget,
        hotel=TripHotelRecommendation(**hotel_dict) if hotel_dict else None,
        cached=False,
    )


_BUDGET_PRICE_CATEGORY = {"cheap": "€", "mid": "€€", "luxury": "€€€"}


@app.post("/trip/build", response_model=ExtractResponse, dependencies=[Depends(_trip_build_rate_limit)])
def build_trip(req: TripBuildRequest):
    """
    "Build Your Own Trip" Phase C — assembles a full Itinerary from the
    traveler's selected attractions, in the SAME Stop/DayPlan/Itinerary
    shape the video-generated routes already use (trip_builder.assemble_days),
    including a Phase B hotel recommendation and a car rental recommendation
    from real-world destination knowledge (trip_builder.recommend_car_rental
    — NOT a distance heuristic). Nothing is saved to the database here —
    this only builds and returns the object for a frontend preview; saving
    is a later phase.

    source="custom_builder" in the response — deliberately distinct from
    "ai_generated"/"cache" so nothing downstream that branches on source
    confuses a self-built trip with a video-extracted route.
    """
    city = req.destination.strip()
    budget = req.budget.strip().lower()
    if not city:
        raise HTTPException(400, "Missing destination")
    if budget not in _TRIP_BUDGET_TIERS:
        raise HTTPException(400, f"budget must be one of: {', '.join(sorted(_TRIP_BUDGET_TIERS))}")
    if req.days < 1:
        raise HTTPException(400, "days must be at least 1")
    if not req.selected_attractions:
        raise HTTPException(400, "selected_attractions must not be empty")

    selected_dicts = [a.model_dump() for a in req.selected_attractions]

    # Fix (Dec 2026, Gerry's Google Places cost report): the "Pick your
    # attractions" screen (/trip/candidates) no longer downloads a Google
    # photo for every candidate it shows — it only captures each one's
    # photo_ref (places.best_photo_name) for free. NOW, once we know which
    # attractions the traveler actually kept, is the first point a real
    # Google photo download is worth paying for — and only for THESE.
    # stop_cache first (shared with the video-generation pipeline — a
    # fresh download here also becomes instantly reusable there, and vice
    # versa), then resolve from Places only on a cache miss.
    stop_cache_city = destination_search_city(city) or city
    for a in selected_dicts:
        photo_ref = a.pop("photo_ref", "")
        if a.get("photo_url"):
            continue  # already has one (e.g. re-selected after an earlier build)
        cached_stop = database.get_cached_stop(stop_cache_city, a.get("name", ""))
        if cached_stop and cached_stop.get("photo_url"):
            a["photo_url"] = cached_stop["photo_url"]
            continue
        if photo_ref:
            resolved_url = _build_photo_url(photo_ref)
            if resolved_url:
                a["photo_url"] = resolved_url
                # upsert_stop_cache no-ops on an empty photo_url by design,
                # so a failed resolution (resolved_url == "") is simply
                # never cached here — the next build for this same stop
                # tries Places fresh again instead of being stuck replaying
                # today's failure (see places._cache_photo_to_volume).
                database.upsert_stop_cache(stop_cache_city, a.get("name", ""), resolved_url)

    # Hotel: anchored to DAY 1's specific cluster, not the whole trip's
    # centroid. Real bug this fixes: assemble_days always places the hotel
    # in Day 1 (matching the same convention ai_analyzer.py's video-
    # extraction prompt uses), but for a geographically spread destination
    # (e.g. a country-wide Norway trip), the whole-selection centroid can
    # land nowhere near whichever cluster the day-splitting (see
    # trip_builder.group_into_days) actually puts first — confirmed live:
    # a hotel anchored to the whole-trip centroid ended up 158km/379min
    # from Day 1's only other stop. group_into_days is itself deterministic
    # given the same (attractions, num_days), so calling it here to find
    # Day 1's members, then letting assemble_days() call it again below to
    # build the actual days, always agrees with what gets rendered.
    day1_preview = group_into_days(selected_dicts, req.days)
    day1_attractions = day1_preview[0] if day1_preview else selected_dicts
    center = cluster_center([(a.get("lat"), a.get("lng")) for a in day1_attractions])
    hotel_dict = None
    if center is not None:
        lat, lng = center
        cached_hotel = database.get_trip_hotel_cache(city, budget, lat, lng)
        if cached_hotel is not None:
            hotel_dict = cached_hotel or None
        else:
            raw_hotels = search_hotels_near(lat, lng, city)
            chosen = pick_hotel(raw_hotels, budget, anchor=(lat, lng))
            hotel_dict = hotel_to_recommendation_dict(chosen, city) if chosen else None
            database.save_trip_hotel_cache(city, budget, lat, lng, hotel_dict, ttl_days=_TRIP_CACHE_TTL_DAYS)
    # Task 7: fresh dated Booking/Expedia links, using the traveler's real
    # chosen trip length — see _with_fresh_hotel_dates (applied after the
    # cache read/write above so the baked-in cached value stays date-less).
    hotel_dict = _with_fresh_hotel_dates(hotel_dict, city, req.days)

    # Dec 2026 (Gerry's Rome live-test fix): "food" was one of the
    # traveler's chosen interests at the picker step, but selection there
    # is opt-in, so a route can still end up with zero food stops if the
    # traveler never personally ticked a restaurant. Guarantee at least
    # one per day instead — reusing the SAME cached candidate list from
    # /trip/candidates (zero new Google cost in the common case; this is
    # just a database read, not a search) rather than running a fresh
    # search here. Silently skipped if that cache has already expired by
    # the time the traveler reaches this step (rare — same visit, minutes
    # apart) or "food" wasn't one of their chosen interests at all.
    food_candidates = []
    if "food" in (req.activity_types or []):
        cached_candidates = database.get_trip_candidates_cache(city, budget, req.activity_types) or []
        food_candidates = [c for c in cached_candidates if c.get("category") == "food"]

    days = assemble_days(selected_dicts, req.days, hotel_dict, food_candidates=food_candidates)

    car_recommended, car_note, car_cost_usd = recommend_car_rental(city)
    print(f"[TripBuilder] Car rental for {city}: recommended={car_recommended} (${car_cost_usd:.4f})")

    car_photo_url, car_attribution = "", None
    if car_recommended:
        try:
            car_photo_url, car_attribution = get_car_rental_photo_unsplash(city)
        except Exception as e:
            print(f"[Places] Car rental photo fetch failed (non-fatal): {e}")

    # Build Your Own Trip has no Sonnet video-analysis call to get
    # travel_tips for free from (unlike video-extracted routes — see
    # ai_analyzer.SYSTEM_PROMPT) — same reason recommend_car_rental above
    # is its own dedicated call here rather than reusing a video analysis.
    travel_tips, tips_cost_usd = generate_travel_tips(city)
    print(f"[TripBuilder] Travel tips for {city}: {len(travel_tips)} tip(s) (${tips_cost_usd:.4f})")

    # Same gap as travel_tips/car rental above — Build Your Own Trip has no
    # video to pull a "summary" intro from, so this fills the same field a
    # video-extracted route gets for free from ai_analyzer.SYSTEM_PROMPT.
    stop_names = [a.name for a in req.selected_attractions]
    summary, summary_cost_usd = generate_trip_summary(city, stop_names)
    print(f"[TripBuilder] Summary for {city}: {bool(summary)} (${summary_cost_usd:.4f})")

    itinerary = Itinerary(
        destination=city,
        duration=f"{req.days} day{'s' if req.days != 1 else ''}",
        days=[DayPlan(**d) for d in days],
        summary=summary,
        price_category=_BUDGET_PRICE_CATEGORY.get(budget, ""),
        car_rental_recommended=car_recommended,
        car_rental_note=car_note,
        car_rental_photo_url=car_photo_url,
        car_rental_attribution=car_attribution,
        travel_tips=travel_tips,
    )

    # Task 8: rewrite every stop's description so it's grounded ONLY in its
    # Google Places facts — Build Your Own Trip has no video at all, so
    # video_notes="" for every stop (unlike the video-extraction pipeline,
    # where video_notes is the AI's own frame-derived text). Non-fatal: on
    # any failure generate_grounded_descriptions returns {} and every stop
    # just keeps whatever description _candidate_dict_to_stop/
    # _hotel_dict_to_stop already gave it (the bare Places name, or "" for
    # the hotel) rather than being left in a half-updated state.
    try:
        stop_inputs = [
            {
                "name": stop.name,
                "video_notes": "",
                "place_type": stop.place_type,
                "address": stop.address,
                "area_label": stop.area_label,
                "rating": stop.rating,
                "user_rating_count": stop.user_rating_count,
                "price_level": stop.price_level,
                "opening_hours_weekly": stop.opening_hours_weekly,
            }
            for day in itinerary.days for stop in day.stops
        ]
        grounded, grounding_cost_usd = generate_grounded_descriptions(stop_inputs)
        for day in itinerary.days:
            for stop in day.stops:
                if stop.name in grounded:
                    stop.description = grounded[stop.name]
        print(f"[TripBuilder] Grounded descriptions for {city}: {len(grounded)}/{len(stop_inputs)} stop(s) (${grounding_cost_usd:.4f})")
    except Exception as e:
        print(f"[TripBuilder] Grounded description generation failed (non-fatal): {e}")

    # Hero/gallery: reuse the existing destination Unsplash logic exactly
    # as-is (places._get_destination_gallery_unsplash — the same function
    # enrich_itinerary_with_photos() itself calls for this). Deliberately
    # NOT calling enrich_itinerary_with_photos() wholesale here: that
    # function also re-fetches a fresh Places photo for every STOP, which
    # would waste API calls re-confirming photos the Phase A/B searches
    # already gave us and risks swapping in a different (not necessarily
    # better) match than the one the traveler saw and picked.
    #
    # count=5, not 1: the route page's new "getting to know [destination]"
    # intro section shows a swipeable photo gallery, not just a single
    # hero shot. Safe to raise now (this used to be kept at 1 to conserve
    # Unsplash's free-tier quota) because _get_destination_gallery_unsplash
    # is now cached by (destination, count) — see
    # database.get/save_destination_gallery_cache — so this only costs
    # real Unsplash queries on the FIRST request for a given destination.
    try:
        gallery = _get_destination_gallery_unsplash(city, count=5)
        itinerary.gallery_photo_urls = [g["url"] for g in gallery]
        itinerary.gallery_attributions = [g["attribution"] for g in gallery]
        best = max(gallery, key=lambda g: g["likes"]) if gallery else None
        itinerary.hero_photo_url = best["url"] if best else ""
        itinerary.hero_attribution = best["attribution"] if best else None
    except Exception as e:
        print(f"[TripBuilder] Hero/gallery photo fetch failed (non-fatal): {e}")

    return ExtractResponse(
        itinerary=itinerary,
        source="custom_builder",
        video_id="",
        cached=False,
    )


@app.post("/trip/save", response_model=TripSaveResponse)
def save_trip(req: TripSaveRequest):
    """
    Persists a built custom trip (the output of /trip/build) so it's
    reachable via a shareable slug (GET /trip/{slug}). Pass `slug` to
    update an existing saved trip in place instead of creating a new one —
    the edit flow: GET /trip/{slug}/edit-state to reopen the builder
    pre-filled, POST /trip/build again with the traveler's changes, then
    POST here with that SAME slug.

    No auth/ownership check — matches the rest of the site, which has no
    user accounts at all; anyone with the slug can view or re-save it.
    """
    budget = req.budget.strip().lower()
    if budget not in _TRIP_BUDGET_TIERS:
        raise HTTPException(400, f"budget must be one of: {', '.join(sorted(_TRIP_BUDGET_TIERS))}")
    if not req.selected_attractions:
        raise HTTPException(400, "selected_attractions must not be empty")

    slug = database.save_custom_trip(
        destination=req.destination.strip(),
        days=req.days,
        people=req.people,
        budget=budget,
        selected_attractions=[a.model_dump() for a in req.selected_attractions],
        itinerary=req.itinerary,
        slug=req.slug,
    )
    return TripSaveResponse(slug=slug)


@app.get("/trip/{slug}", response_model=ExtractResponse)
def get_saved_trip(slug: str):
    """
    Returns a saved custom trip in the SAME ExtractResponse shape as
    video-generated routes (see GET /itinerary/{video_id}) — so the
    frontend's route-rendering code doesn't need a separate path for
    builder-made trips. video_id is set to the slug so any generic code
    that just needs SOME route identifier keeps working unmodified.
    """
    saved = database.get_custom_trip(slug)
    if not saved:
        raise HTTPException(404, "Trip not found for this slug")
    return ExtractResponse(
        itinerary=Itinerary(**saved["itinerary"]),
        source="custom_builder",
        video_id=slug,
        cached=True,
    )


@app.get("/trip/{slug}/edit-state", response_model=TripEditStateResponse)
def get_trip_edit_state(slug: str):
    """
    Returns the ORIGINAL builder inputs for a saved trip — destination,
    days, people, budget, and the exact selected_attractions — everything
    needed to reopen the builder pre-filled. The saved GET /trip/{slug}
    page itself stays a locked, non-editable snapshot; this is what a
    future "Edit this trip" button calls before showing the builder form
    again (see POST /trip/save's `slug` param for the resulting resave).
    """
    saved = database.get_custom_trip(slug)
    if not saved:
        raise HTTPException(404, "Trip not found for this slug")
    return TripEditStateResponse(
        slug=slug,
        destination=saved["destination"],
        days=saved["days"],
        people=saved["people"],
        budget=saved["budget"],
        selected_attractions=[TripCandidate(**a) for a in saved["selected_attractions"]],
    )


# ── Admin endpoints (basic — full panel comes later) ─────────────────────────

ADMIN_SECRET = os.getenv("ADMIN_SECRET", "getway2026")

# Task 15 (Nov 2026, "Generate again") — bump this string whenever the
# extraction pipeline (_run_generation_pipeline below) changes in a way
# that would meaningfully improve already-saved routes — a new Places
# rule, a better prompt, a bug fix like Task 13/14's. Stamped onto every
# route at save time (database.save_itinerary / save_regenerated_itinerary)
# so the admin panel can show "generated with an older pipeline" and Gerry
# can decide which routes are worth regenerating. Not tied to a commit
# hash on purpose — most commits don't change this pipeline at all, and a
# hash would make every deploy look "out of date" even when nothing here
# actually changed.
PIPELINE_VERSION = "2026.12-oct23-sprint-b"


def verify_admin_secret(x_admin_secret: str = Header(None, alias="X-Admin-Secret")) -> None:
    """
    FastAPI dependency used on every /admin/* endpoint via
    `Depends(verify_admin_secret)`, in place of a `?secret=` query
    parameter. Query params get written into Railway's request logs (and
    any proxy/browser history along the way) in plain text — a header
    doesn't. Same check `_check_admin_secret()` used to do inline, just
    reading from the header instead. Raises the same 403 either way.
    """
    if x_admin_secret != ADMIN_SECRET:
        raise HTTPException(403, "Invalid admin secret")


@app.post("/admin/regenerate/{video_id}", dependencies=[Depends(verify_admin_secret)])
def admin_regenerate(video_id: str, max_frames: int = 8):
    """
    "Generate again" (Task 15, Nov 2026) — admin panel button. Re-runs the
    full paid pipeline on an existing route's ORIGINAL source video: fixes a
    route whose stops/photos/descriptions came out wrong or stale (a prompt
    or Places-rule improvement since it was first generated, a TikTok video
    that's since been edited/re-uploaded by its creator, etc).

    Gerry, Nov 2026 (point 3): on an APPROVED (live) route, the fresh result
    is never applied directly — it's saved as a pending regeneration for
    Gerry to review old-vs-new in the admin panel (see
    admin_approve_regeneration / admin_discard_regeneration below) before it
    ever reaches a visitor. On a pending/rejected route, with no live
    audience to protect, it's applied immediately, same as before this rule
    existed. Either way, status, price_category, tags, creator_handle,
    view_count, and affiliate_click_count are preserved — see
    database.save_regenerated_itinerary for why reusing the plain
    save_itinerary path here would be dangerous. To swap in a completely
    different video, paste the new link through the normal extraction flow
    instead — this only re-examines the SAME video.

    Admin-only on purpose: this costs the same as a normal extraction
    (troll filter + Claude multimodal analysis + Places lookups), so it
    must never be reachable by a visitor or a script, only triggered
    deliberately from the admin panel.
    """
    existing = database.get_itinerary(video_id)
    if not existing:
        raise HTTPException(404, "Route not found")
    if not existing.source_url:
        raise HTTPException(400, "No source URL on file for this route — can't regenerate")
    url = existing.source_url
    print(f"[Regenerate] {video_id} ({existing.destination}) — admin-triggered, bypassing cache")

    itinerary, meta, ai_price_category, ai_tags, transcript_text = _run_generation_pipeline(
        url, video_id, max_frames
    )

    qc_result = None
    try:
        qc_result = ai_quality_check(itinerary, transcript_text=transcript_text)
    except Exception as e:
        print(f"[QualityCheck] Failed (non-fatal): {e}")

    mode = _finish_regeneration(video_id, itinerary, PIPELINE_VERSION, qc_result, transcript_text=transcript_text)
    if mode is None:
        raise HTTPException(404, "Route not found")
    if mode == "applied" and qc_result:
        print(f"[QualityCheck] {video_id} → score={qc_result['score']} status={qc_result['status']}")

    stop_count = sum(len(d.stops) for d in itinerary.days)
    if mode == "pending":
        print(f"[Regenerate] {video_id} done — {stop_count} stops, ${itinerary.generation_cost_usd:.4f} — "
              f"APPROVED route, saved as PENDING review (not yet live)")
        return {
            "status": "pending_review",
            "video_id": video_id,
            "destination": itinerary.destination,
            "stop_count": stop_count,
            "generation_cost_usd": itinerary.generation_cost_usd,
            "pipeline_version": PIPELINE_VERSION,
        }

    print(f"[Regenerate] {video_id} done — {stop_count} stops, ${itinerary.generation_cost_usd:.4f}")
    return {
        "status": "ok",
        "video_id": video_id,
        "destination": itinerary.destination,
        "stop_count": stop_count,
        "generation_cost_usd": itinerary.generation_cost_usd,
        "pipeline_version": PIPELINE_VERSION,
    }


@app.post("/admin/regenerate/{video_id}/approve", dependencies=[Depends(verify_admin_secret)])
async def admin_approve_regeneration(video_id: str):
    """
    Applies a pending regeneration (database.save_pending_regeneration) to
    an approved route — the admin panel's "Use new version" choice in the
    old-vs-new comparison view. Carries the pending result's own AI Quality
    Check score over to the live route, so the score shown afterward always
    matches what's actually live.
    """
    pending = database.get_pending_regeneration(video_id)
    if not pending:
        raise HTTPException(404, "No pending regeneration for this route")
    if not database.approve_pending_regeneration(video_id):
        raise HTTPException(404, "Route not found")
    return {"status": "ok", "video_id": video_id}


@app.post("/admin/regenerate/{video_id}/discard", dependencies=[Depends(verify_admin_secret)])
async def admin_discard_regeneration(video_id: str):
    """
    Throws away a pending regeneration without touching the live route —
    the admin panel's "Keep current" choice in the old-vs-new comparison
    view.
    """
    if not database.discard_pending_regeneration(video_id):
        raise HTTPException(404, "Route not found")
    return {"status": "ok", "video_id": video_id}


@app.post("/admin/clear-cache", dependencies=[Depends(verify_admin_secret)])
def clear_cache():
    """
    Deletes all cached itineraries so old TikTok links regenerate fresh.
    Protected by ADMIN_SECRET (sent as the X-Admin-Secret header) — set
    this in Railway's environment variables to something private; it falls
    back to a default if unset.
    """
    count = database.clear_all_itineraries()
    return {"status": "ok", "cleared": count}


@app.post("/admin/clear-unknown-routes", dependencies=[Depends(verify_admin_secret)])
def clear_unknown_routes():
    """
    One-time cleanup: deletes only the stale rows saved before main.py
    started rejecting "couldn't identify a destination" results instead of
    caching them (destination == "UNKNOWN", or blank). Unlike
    /admin/clear-cache above, this leaves every real route untouched — run
    it once after deploying the UNKNOWN-rejection fix to purge old broken
    links like the @majasrecipes pasta video (tt_7496606826109078839)
    without wiping good cached routes.
    """
    count = database.delete_unknown_itineraries()
    return {"status": "ok", "deleted": count}


@app.get("/admin/places-diagnostic", dependencies=[Depends(verify_admin_secret)])
def places_diagnostic(query: str = ""):
    """
    Reports why Google Places Text Search is failing, which every Places
    code path otherwise hides: each one returns a bare [] both when the
    key is missing (no HTTP call at all) and when Google rejects the call,
    so from the outside a key that was never set looks identical to one
    that is set but disabled, unbilled, or IP/referer-restricted. Those
    need completely different fixes, and the only place the difference is
    currently visible is Google's own error body.

    Makes one real minimal Text Search and returns the raw status/body so
    the cause is unambiguous. Never returns the key itself — only whether
    one is present and its length, plus a defensive scrub of the response
    body in case Google ever echoes it back in an error message.

    query (Dec 2026, Gerry's "China shows no attractions" report): lets
    this test the SAME textQuery a real failure used (e.g. "top
    attractions and things to do in China") instead of always falling
    back to the stock Edinburgh probe — needed to tell apart "the key/
    billing/quota is broken for everything" from "the key is fine, this
    one destination's query just genuinely gets zero results from Google"
    (a country-wide query is a real, separate possibility — Text Search
    is tuned for a specific place, not an entire country, with no
    locationBias/locationRestriction to narrow it). Still exactly one
    Places call either way.
    """
    key = places_module.PLACES_API_KEY
    text_query = query.strip() or "top attractions and things to do in Edinburgh"
    result: dict = {
        "key_present": bool(key),
        "key_length": len(key),
        "search_url": places_module.SEARCH_URL,
        "text_query": text_query,
    }
    if not key:
        result["verdict"] = (
            "GOOGLE_PLACES_API_KEY is unset or empty in this environment — no HTTP "
            "request is being made at all. Set it in Railway -> Variables."
        )
        return result

    try:
        resp = requests.post(
            places_module.SEARCH_URL,
            json={"textQuery": text_query, "maxResultCount": 1},
            headers={
                "Content-Type": "application/json",
                "X-Goog-Api-Key": key,
                "X-Goog-FieldMask": "places.displayName",
            },
            timeout=8,
        )
        body = resp.text[:600].replace(key, "<redacted>")
        result["http_status"] = resp.status_code
        result["response_body"] = body
        if resp.status_code == 200:
            result["places_returned"] = len(resp.json().get("places", []))
            result["verdict"] = (
                "Places is answering normally — the key works and the failure is elsewhere."
                if result["places_returned"]
                else "HTTP 200 but zero places returned for this exact query — check the query/destination, not the key."
            )
        else:
            result["verdict"] = (
                f"Google rejected the call with HTTP {resp.status_code}. The response body above "
                "names the cause (API not enabled, billing disabled, key invalid, or key "
                "restricted to referers/IPs that exclude this server)."
            )
    except requests.exceptions.RequestException as e:
        result["verdict"] = f"Could not reach Google at all: {type(e).__name__}: {e}"
    return result


@app.get("/admin/debug-transcript", dependencies=[Depends(verify_admin_secret)])
def admin_debug_transcript(url: str):
    """
    Diagnostic (Dec 20-21 2026, Gerry: @skyytje's video still produced
    only 2 stops after the transcript fix went live) — isolates every
    step a transcript can come from, from everything else in the
    pipeline: no Claude call, no Google Places call, nothing written to
    the database EXCEPT the same admin-dashboard usage counter a real
    route generation would write (see below) — so a real result here
    costs and counts exactly what the real pipeline would.

    Step 1 (free): yt-dlp's own --dump-json call (now with --impersonate
    chrome) must return a "subtitles" entry, then one plain GET of that
    caption track's own file.

    Step 2 (real cost, OpenAI — only reached if step 1 found nothing,
    same "fallback, not a second opinion" rule as the real pipeline):
    downloads the video (same download_video() the real pipeline uses)
    and sends it to transcribe_audio_openai. This step costs real money
    (~$0.0045/minute of video) whenever it actually runs and produces a
    transcript — it is NOT free like step 1, unlike this endpoint's
    original Dec 20 version. Skipped entirely (no download, no OpenAI
    call) if step 1 already found a transcript.
    """
    result: dict = {"url": url}
    try:
        meta = fetch_metadata(url)
    except Exception as e:
        result["metadata_error"] = f"{type(e).__name__}: {e}"
        result["verdict"] = "yt-dlp itself failed on this URL from this server — see metadata_error above."
        return result

    subtitles = meta.get("subtitles") or {}
    result["subtitle_languages"] = list(subtitles.keys())
    result["has_subtitles"] = bool(subtitles)
    result["duration_sec"] = meta.get("duration", 0)

    transcript = ""
    if subtitles:
        try:
            transcript = fetch_video_transcript(subtitles)
        except Exception as e:
            result["transcript_fetch_error"] = f"{type(e).__name__}: {e}"
            result["verdict"] = "Subtitles were listed but fetching them raised an exception — see transcript_fetch_error above."
            return result
        result["transcript_length"] = len(transcript)
        result["transcript_preview"] = transcript[:200]
        result["transcript_source"] = "tiktok_asr" if transcript else None

    if transcript:
        result["verdict"] = (
            "Transcript fetched and parsed successfully from TikTok's own "
            "ASR captions. If the itinerary still shows too few stops, the "
            "problem is downstream of this fetch — in the prompt or "
            "Claude's reading of it, not in getting the transcript itself."
        )
        return result

    # Step 2: OpenAI fallback. Real cost from here on if it succeeds.
    if not OPENAI_API_KEY:
        result["openai_configured"] = False
        result["verdict"] = (
            "No TikTok subtitles, and OPENAI_API_KEY isn't set yet in "
            "Railway — the fallback can't be tested until it is."
        )
        return result
    result["openai_configured"] = True

    if meta.get("duration", 0) > OPENAI_TRANSCRIBE_MAX_DURATION_SEC:
        result["verdict"] = (
            f"No TikTok subtitles, and this video is over "
            f"{OPENAI_TRANSCRIBE_MAX_DURATION_SEC // 60} minutes — Gerry's "
            "condition skips the OpenAI fallback for longer videos, same "
            "as the real pipeline would."
        )
        return result

    with tempfile.TemporaryDirectory() as tmp:
        try:
            video_path = download_video(url, tmp)
        except Exception as e:
            result["video_download_error"] = f"{type(e).__name__}: {e}"
            result["verdict"] = "No TikTok subtitles, and the video download itself failed — see video_download_error above."
            return result

        openai_text, openai_cost_usd = transcribe_audio_openai(video_path, meta.get("duration", 0))

    result["openai_transcript_length"] = len(openai_text)
    result["openai_transcript_preview"] = openai_text[:200]
    result["openai_cost_usd"] = openai_cost_usd

    if openai_text:
        database.increment_openai_transcription_usage(meta.get("duration", 0), openai_cost_usd)
        result["verdict"] = (
            f"No TikTok subtitles, but OpenAI's gpt-transcribe produced a "
            f"transcript (${openai_cost_usd:.4f}, now recorded in "
            "/admin/openai-transcription-usage). If the itinerary still "
            "shows too few stops, the problem is downstream, in the "
            "prompt or Claude's reading of it."
        )
    else:
        result["verdict"] = (
            "No TikTok subtitles, and the OpenAI call also produced "
            "nothing — check openai_transcript_length above; a 0 with no "
            "error logged usually means OpenAI returned an empty "
            "transcript (e.g. a silent/music-only video)."
        )
    return result


@app.get("/admin/gallery-attributions-null-check", dependencies=[Depends(verify_admin_secret)])
def gallery_attributions_null_check():
    """
    Diagnostic (Nov 2026): lists every route, across all statuses, whose
    gallery_attributions has at least one null entry — the legitimate
    "no Unsplash attribution for this Google-fallback photo" case that
    used to crash database.get_itinerary() before models.py's
    Itinerary.gallery_attributions was widened to allow it (see that
    field's comment, and database.find_routes_with_null_gallery_attributions).
    Read-only — doesn't fix or touch anything, just reports which routes
    were affected so they can be spot-checked now that the fix is live.
    """
    affected = database.find_routes_with_null_gallery_attributions()
    return {"affected_count": len(affected), "routes": affected}


@app.post("/admin/regenerate-month-calendar", dependencies=[Depends(verify_admin_secret)])
def admin_regenerate_month_calendar():
    """
    Manual-only trigger for the "Best places this month" calendar (Nov
    2026, v10 — Gerry's decision after v8 and v9 each still let factual
    errors through by trusting the model's own judgment about which
    events/phenomena are real and correctly timed: see
    ai_analyzer._VERIFIED_EVENTS_LIST and _REGION_CALENDAR_SYSTEM_TEMPLATE).
    This endpoint is now the ONLY way the calendar ever regenerates —
    get_month_destinations() below no longer auto-regenerates on a cache
    miss, and save_month_destinations_cache's TTL is effectively
    permanent (see database.py), so nothing recreates this data on its
    own anymore. Call this only when Gerry explicitly asks for a refresh
    (e.g. the verified-events whitelist changed), then manually
    re-verify all 12 months/every entry before trusting it live — this
    endpoint returns the full generated calendar precisely so that
    verification can be done from its response.
    """
    with _month_calendar_regen_lock:
        calendar, cost = generate_month_calendar()
        counts = {}
        for m, destinations in calendar.items():
            database.save_month_destinations_cache(m, destinations)
            counts[m] = len(destinations)
    return {"status": "regenerated", "cost_usd": cost, "counts": counts, "calendar": calendar}


@app.post("/admin/patch-v11-month-cache", dependencies=[Depends(verify_admin_secret)])
def admin_patch_v11_month_cache():
    """
    ONE-TIME manual correction (Nov 2026) for the 5 entries Gerry's
    required manual read-through of the full, already-live v11
    generation found that no automated check (ai_analyzer._BANNED_
    PHENOMENON_RE / _VERIFIED_EVENTS / places.destination_is_real_place)
    caught — see the "Best Places This Month" project doc for the full
    v11 report. Per Gerry's explicit decision, these are hand-patched
    directly into the cache that's already live rather than regenerated
    from scratch (ai_analyzer/places gained the matching code-level
    checks for any FUTURE regeneration — see places.destination_matches_
    region and the widened _BANNED_PHENOMENON_RE — but this endpoint does
    not call generate_month_calendar and makes no AI/Places calls itself):

      1. January, "Iceland" — reason paraphrased aurora/northern lights
         ("...viewing rare northern sky phenomena...") without the
         literal banned words. Removed outright (no substitute offered).
      2. June, "London, England" (Wimbledon, North America) — a real,
         correctly-dated, whitelisted event, but filed under the wrong
         continent; already correctly listed under Europe for June as
         "England". Removed from North America.
      3. August, "Edinburgh, Scotland" (Edinburgh Festival Fringe, North
         America) — same wrong-continent bug; already correctly listed
         under Europe for August as "Scotland". Removed from North
         America.
      4. August, "London, England" (Notting Hill Carnival, North
         America) — same wrong-continent bug, no Europe duplicate to
         fall back on. Removed outright.
      5. September, "Munich, Bavaria" (Oktoberfest, North America) —
         same wrong-continent bug. Removed from North America.

    Also edits (doesn't remove) one entry per Gerry: July, "Iceland" —
    Iceland doesn't get a true midnight sun the way Norway (above the
    Arctic Circle) does, just near-24-hour summer daylight, so "Midnight
    sun enables..." becomes "Nearly 24 hours of daylight enables...".
    Norway's June "Midnight sun" entry is left exactly as-is — Gerry
    confirmed it's accurate there and should stay.

    Idempotent — safe to call more than once: removals are no-ops once
    the entry's already gone, and the July text edit is a no-op once
    already applied (matched by exact old text, not just destination
    name, so it can't double-edit or clobber a future different reason
    for the same destination).
    """
    results: dict[str, dict] = {}

    def _remove(month: str, predicate) -> None:
        destinations = database.get_month_destinations_cache(month) or []
        before = len(destinations)
        kept = [d for d in destinations if not predicate(d)]
        removed = before - len(kept)
        if removed:
            database.save_month_destinations_cache(month, kept)
        results[month] = {"removed": removed, "remaining": len(kept)}

    _remove(
        "january",
        lambda d: d.get("name") == "Iceland" and "northern sky phenomena" in (d.get("reason") or ""),
    )
    _remove(
        "june",
        lambda d: d.get("name") == "London, England"
        and d.get("region") == "North America"
        and (d.get("reason") or "").startswith("Wimbledon"),
    )
    _remove(
        "august",
        lambda d: d.get("name") in ("Edinburgh, Scotland", "London, England")
        and d.get("region") == "North America",
    )
    _remove(
        "september",
        lambda d: d.get("name") == "Munich, Bavaria"
        and d.get("region") == "North America"
        and (d.get("reason") or "").startswith("Oktoberfest"),
    )

    july = database.get_month_destinations_cache("july") or []
    old_phrase = "Midnight sun enables round-the-clock exploration of Ring Road and glacier regions."
    new_phrase = "Nearly 24 hours of daylight enables round-the-clock exploration of Ring Road and glacier regions."
    edited = 0
    for d in july:
        if d.get("name") == "Iceland" and d.get("reason") == old_phrase:
            d["reason"] = new_phrase
            edited += 1
    if edited:
        database.save_month_destinations_cache("july", july)
    results["july"] = {"edited": edited, "total": len(july)}

    return {"status": "patched", "results": results}


@app.post("/admin/patch-v13-seasonal-accuracy", dependencies=[Depends(verify_admin_secret)])
def admin_patch_v13_seasonal_accuracy():
    """
    ONE-TIME manual correction (Nov 2026), same surgical pattern as
    /admin/patch-v11-month-cache above — NOT a regeneration and NOT a
    cache wipe. Per Gerry (2026-11-29): the hand-verified v11
    month_destinations_cache data stays locked permanently; a v13
    migration that would have cleared the whole cache again was written
    and then explicitly reverted (see database.py's note at that spot).
    The confirmed-wrong entries from her Phase A bug report, plus one
    found by this endpoint's own read-only scan on its first live run
    (2026-12-01), are hand-edited in place instead:

      1. April, "Kyoto, Japan" — "Post-peak season period with fewer
         tourists than spring holidays" is backwards: April is Kyoto's
         cherry-blossom season, its single busiest tourist stretch of the
         year. Edited to a plain, accurate weather framing with no crowd
         claim and no mention of the blossom itself (site-wide natural-
         phenomenon rule — see ai_analyzer._BANNED_PHENOMENON_RE).
      2. April, "Kampala, Uganda" — "Dry season creates optimal
         conditions..." is backwards: April sits in East Africa's "long
         rains" wet season. Edited to describe the actual rainy-season
         trade-off (quieter parks, lower permit demand, muddier trails)
         instead of a false dry-season claim.
      3. May, "Serengeti, Tanzania" — "Dry season peak with clear skies
         perfect for wildlife viewing and safari drives" is backwards:
         Tanzania's dry season runs roughly June–October; May is the
         tail end of the "long rains" wet season (confirmed against
         SafariBookings' own Serengeti climate page, 2026-12-01). Edited
         to describe the actual trade-off (lush, green, quiet, cheaper,
         but muddier roads), same pattern as the Kampala fix above.

    Also runs ai_analyzer._violates_seasonal_facts (the same v13
    code-level check added to generate_month_calendar for any FUTURE
    regeneration) as a READ-ONLY scan across every entry in all 12
    cached months — reported back, never auto-removed or edited, so
    Gerry can decide by hand whether each flagged entry is a real error
    or a false positive. Idempotent: every edit is matched by exact old
    text (same as v11's patch endpoint), so a second call is a no-op for
    edits already applied, and the scan has no side effects at all.
    """
    results: dict[str, dict] = {}

    def _edit(month: str, name: str, old_reason: str, new_reason: str) -> None:
        destinations = database.get_month_destinations_cache(month) or []
        edited = 0
        for d in destinations:
            if d.get("name") == name and d.get("reason") == old_reason:
                d["reason"] = new_reason
                edited += 1
        if edited:
            database.save_month_destinations_cache(month, destinations)
        results[f"{month}:{name}"] = {"edited": edited, "total": len(destinations)}

    _edit(
        "April",
        "Kyoto, Japan",
        "Post-peak season period with fewer tourists than spring holidays; still pleasant weather.",
        "Mild spring temperatures make it comfortable to explore Kyoto's temples and gardens on foot before summer humidity sets in.",
    )
    _edit(
        "April",
        "Kampala, Uganda",
        "Dry season creates optimal conditions for gorilla trekking and national park safaris.",
        "The long rains bring lush, green national parks and quieter trails, with lower demand for gorilla trekking permits — though paths can be muddier.",
    )
    _edit(
        "May",
        "Serengeti, Tanzania",
        "Dry season peak with clear skies perfect for wildlife viewing and safari drives.",
        "The long rains are tapering off, leaving the Serengeti lush and green with noticeably fewer visitors and lower prices, though some roads can still be muddy.",
    )

    # Read-only scan: every cached entry, every month, checked against the
    # same seasonal-contradiction rules — reported, never modified.
    scan_hits = []
    for month in _CALENDAR_MONTHS:
        month_idx = _CALENDAR_MONTHS.index(month) + 1
        for d in (database.get_month_destinations_cache(month) or []):
            name = d.get("name") or ""
            reason = d.get("reason") or ""
            if _violates_seasonal_facts(name, month_idx, reason):
                scan_hits.append({"month": month, "name": name, "reason": reason})

    return {"status": "patched", "edits": results, "scan_hits": scan_hits, "scan_hit_count": len(scan_hits)}


@app.get("/resolve/gyg-location")
def resolve_gyg_location_endpoint(city: str):
    """
    Public, unauthenticated — Correction 2 (2026-11-30). Called from
    index.html's enhanceGygButtonsLive() only for a city that ISN'T in
    the static GYG_LOCATIONS map there. Resolves `city` against
    GetYourGuide's own official widget search (places.
    resolve_gyg_location — see that function's module comment for the
    full method and its fuzzy-fallback guard) and returns the city's
    canonical GYG URL, or null if nothing confidently matched — the
    frontend just leaves that city's button hidden in that case, same
    "hide rather than show the wrong city" rule as the static map.
    Cached in the database after the first lookup for any given city, so
    this basically never actually calls out to GYG more than once per
    city across the whole site.
    """
    return {"url": resolve_gyg_location(city)}


@app.post("/track/view/{video_id}")
def track_view(video_id: str):
    """
    Public, unauthenticated — bumps a route's view counter by 1. Called
    once when the AI route page loads. Silently no-ops (still returns ok)
    if the video_id doesn't exist, since a failed tracking ping should
    never surface an error to the visitor.
    """
    database.increment_view_count(video_id)
    return {"status": "ok"}


@app.post("/track/affiliate-click/{video_id}")
def track_affiliate_click(video_id: str, partner: str = "unknown"):
    """
    Public, unauthenticated — bumps a route's affiliate-link-click counter
    by 1, AND (given `partner`, e.g. "booking"/"kiwitaxi"/"gocity") that
    partner's own click count, for the admin Statistics tab's per-partner
    breakdown — see database.increment_partner_click_count. `partner`
    defaults to "unknown" only for safety against a stale frontend that
    hasn't been redeployed with the param yet; every current call site
    always passes a real slug. Note: this counts CLICKS, not confirmed
    bookings/commissions — actual commission revenue lives in each
    partner's own affiliate dashboard, not here.
    """
    database.increment_affiliate_click_count(video_id)
    database.increment_partner_click_count(partner)
    return {"status": "ok"}


@app.post("/track/home-cta")
def track_home_cta(button_id: str = "unknown"):
    """
    Public, unauthenticated — bumps a homepage CTA button's click count by
    1 (e.g. button_id="paste_video" or "pick_city", the two hero buttons
    added in the Nov 2026 homepage redesign). Not tied to a video_id since
    these are clicked before any route exists. This is the homepage's
    entire "analytics": a cookie-free, no-PII counter, same family as
    /track/affiliate-click above — never a third-party tracking tool, so
    it doesn't trigger the Privacy Policy/consent-banner obligations a
    real analytics SDK would. See database.increment_home_cta_click_count
    and the admin Statistics tab (get_stats()'s "home_cta_clicks").
    """
    database.increment_home_cta_click_count(button_id)
    return {"status": "ok"}


@app.post("/track/homepage-visit")
def track_homepage_visit(utm_source: str = "direct", utm_content: str = "", route: str = ""):
    """
    Public, unauthenticated — bumps the counter for one (today's UTC
    date, utm_source, utm_content, route) combo by 1. Called once per
    homepage page load from index.html's bootstrap (trackHomepageVisit()).

    utm_source is whatever the frontend resolved it to: the real
    ?utm_source= value when present, otherwise the bare referrer domain
    (e.g. "instagram.com", "google.com") read from document.referrer, or
    "direct" when there's no referrer at all (typed URL, bookmark, app).
    The frontend never sends a referrer PATH or query string here — only
    the bare hostname — so nothing personal (like a search term) reaches
    this endpoint. No IP, no per-visit log — just a counter per combo.
    See database.increment_homepage_visit_count and the admin Statistics
    tab's "Visits by source" / "Visits by post" / "Visits today" cards.
    """
    database.increment_homepage_visit_count(
        utm_source or "direct", utm_content or "(none)", route or "(none)"
    )
    return {"status": "ok"}


@app.get("/routes")
def list_public_routes():
    """
    Public, unauthenticated summary of every approved route — everything
    the homepage route grid needs (destination, duration, price category,
    tags, creator handle, stop count, hero photo) without exposing admin
    fields or requiring the admin secret. No pending/rejected routes here.

    If an admin has set featured_route_ids (via /admin/site-settings),
    only those routes are returned, in that exact order — this is how an
    admin manually curates the homepage instead of it always showing every
    approved route. Empty featured_route_ids (the default) means "show
    everything approved", unchanged from the original behavior.
    """
    all_approved = database.list_public_approved()
    featured_ids = database.get_site_settings().get("featured_route_ids", [])
    if not featured_ids:
        return all_approved
    by_id = {r["video_id"]: r for r in all_approved}
    return [by_id[vid] for vid in featured_ids if vid in by_id]


@app.get("/site-settings")
def get_public_site_settings():
    """Public, unauthenticated — homepage hero slides + featured routes."""
    return database.get_site_settings()


@app.put("/admin/site-settings", dependencies=[Depends(verify_admin_secret)])
def admin_update_site_settings(settings: SiteSettings):
    """
    Sets the homepage's hero slide images and/or the admin-curated list of
    featured routes. Send an empty featured_route_ids list to go back to
    "show all approved routes automatically".
    """
    database.set_site_settings(settings.hero_slides, settings.featured_route_ids)
    return {"status": "ok"}


@app.get("/itinerary/{video_id}", response_model=ExtractResponse)
def get_itinerary(video_id: str):
    """
    Fetches a previously-generated itinerary by its stable video_id.
    Used to restore a shared route link (?route=<video_id>) on page load,
    since the frontend only has the ID at that point, not the original URL.
    """
    cached = database.get_itinerary(video_id)
    if not cached:
        raise HTTPException(404, "Itinerary not found for this route ID")
    if _is_unknown_destination(cached.destination):
        # A shared link pointing at a stale UNKNOWN-destination row (see
        # _is_unknown_destination above) — same clean rejection, not a
        # route full of invented "Unknown" stops.
        raise HTTPException(
            422,
            "This video doesn't look like a travel video. Please try another."
        )
    return ExtractResponse(
        itinerary=cached,
        source="cache",
        video_id=video_id,
        cached=True,
    )


@app.get("/admin/itineraries")
def list_itineraries():
    """Lists all cached itineraries — useful for building the admin panel."""
    return database.list_itineraries()


_ALLOWED_IMAGE_TYPES = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
}
_MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15MB — generous for a phone photo


@app.post("/admin/upload-image", dependencies=[Depends(verify_admin_secret)])
async def admin_upload_image(file: UploadFile = File(...)):
    """
    Saves an uploaded image file (hero/gallery/stop photo) directly onto
    Railway's persistent Volume and returns a direct URL served by this
    same backend — lets the admin panel offer a real drag-and-drop/
    file-picker upload without depending on a third-party host.

    Previously this uploaded to imgbb.com. That's been retired: imgbb is a
    free host with no reliability guarantee, and — worse — when an imgbb
    image goes missing it doesn't return a 404, it silently serves back
    its own "image not found" placeholder graphic with a 200 OK, so the
    site's own broken-image fallback never even triggers. Storing files
    ourselves removes that failure mode entirely: the photo is only ever
    gone if this server's Volume is gone, same as the database already
    depends on.
    """
    content_type = (file.content_type or "").lower()
    extension = _ALLOWED_IMAGE_TYPES.get(content_type)
    if not extension:
        raise HTTPException(
            415,
            f"Unsupported file type '{content_type}'. "
            f"Allowed: {', '.join(sorted(_ALLOWED_IMAGE_TYPES))}.",
        )

    contents = await file.read()
    if len(contents) > _MAX_UPLOAD_BYTES:
        raise HTTPException(
            413,
            f"Image is larger than the {_MAX_UPLOAD_BYTES // (1024 * 1024)}MB limit.",
        )
    if not contents:
        raise HTTPException(400, "Uploaded file is empty.")

    # Random filename — never trust the original filename (path traversal,
    # collisions, weird characters) — same principle as the slugify() rule
    # already used elsewhere for route names.
    filename = f"{uuid.uuid4().hex}{extension}"
    file_path = IMAGES_DIR / filename

    try:
        file_path.write_bytes(contents)
    except OSError as e:
        raise HTTPException(500, f"Could not save image: {e}")

    return {"url": f"{BACKEND_BASE_URL}/uploads/{filename}"}


@app.post("/admin/quality-check/{video_id}", dependencies=[Depends(verify_admin_secret)])
def admin_quality_check(video_id: str):
    """
    The admin panel's ONLY "🤖 AI Check" button — does everything in one
    click, one cost:

      1. Auto-fixes what can be fixed: for stops missing coordinates or a
         real photo, re-runs Google Places and backfills whatever it can
         confidently resolve. Only calls Places for BROKEN stops — a route
         with no issues costs zero Places calls, and each fixable stop
         costs exactly one call (not two, from folding the old separate
         "confirm" + "fetch" steps into a single _get_place_photo_and_location
         call).
      2. Runs the quality check (Claude Haiku, ~$0.001) against the
         now-updated data — generic names, coordinate/country plausibility,
         plus the free deterministic checks.
      3. Saves both the fixed stop data (days_json) and the check result
         (qc_json).

    This used to be two separate buttons/endpoints ("Verify & fix
    locations" + "AI Check") — merged into one, since running them
    separately just meant paying for two API round-trips to get one
    useful answer. A stop Places still can't confidently match (usually a
    genuinely generic name like "Trastevere neighbourhood" rather than a
    specific place) can't be auto-fixed by any amount of re-running this —
    it needs a manual rename via Edit, then one more click of this same
    button.

    This ONLY flags/fixes location data — it never changes `status`.
    Approving or rejecting the route is always a separate, manual action
    via /admin/approve or /admin/reject.

    Returns the same shape as ai_quality_check() plus "fixed_count".
    """
    itinerary = database.get_itinerary(video_id)
    if itinerary is None:
        raise HTTPException(404, "Route not found")

    city = itinerary.destination.split(",")[0].strip()
    fixed_count = 0
    changed = False

    for day in itinerary.days:
        for stop in day.stops:
            needs_coords = stop.lat is None or stop.lng is None
            needs_photo = not stop.photo_url or "picsum.photos" in stop.photo_url.lower()
            if not (needs_coords or needs_photo):
                continue  # already fine — zero Places calls spent on it

            query = stop.name if city.lower() in stop.name.lower() else f"{stop.name}, {city}"
            photo_url, location = _get_place_photo_and_location(query)

            stop_fixed = False
            if location and needs_coords:
                stop.lat, stop.lng = location
                stop_fixed = True
            if photo_url and needs_photo:
                stop.photo_url = photo_url
                stop_fixed = True
            if stop_fixed:
                fixed_count += 1
                changed = True

    if changed:
        database.save_days(video_id, itinerary.days)

    # Dec 23 2026 — "" for a route generated before the transcript_text
    # column existed (never a crash, just means the video-comparison
    # checks below silently don't run — same as today's behavior).
    transcript_text = database.get_route_transcript(video_id)
    result = ai_quality_check(itinerary, transcript_text=transcript_text)
    result["fixed_count"] = fixed_count
    database.save_quality_check(video_id, result)
    return result


@app.post("/admin/backfill-travel-tips", dependencies=[Depends(verify_admin_secret)])
def admin_backfill_travel_tips(force: bool = False):
    """
    Manually re-triggers the same travel_tips backfill that already runs
    automatically at every startup (see _backfill_travel_tips_background).

    force=true instead re-generates EVERY approved route's travel_tips,
    even ones that already have some — use this once after a prompt
    change to upgrade tips written under the old prompt, not just fill in
    blanks. Costs roughly $0.0005 x number of approved routes.
    """
    targets = database.list_approved_for_travel_tips_refresh(force=force)
    filled = 0
    total_cost = 0.0
    for row in targets:
        tips, cost = generate_travel_tips(row["destination"])
        total_cost += cost
        if tips:
            database.set_travel_tips(row["video_id"], tips)
            filled += 1
    return {"status": "ok", "checked": len(targets), "filled": filled, "cost_usd": round(total_cost, 6)}


@app.post("/admin/backfill-coordinates", dependencies=[Depends(verify_admin_secret)])
def admin_backfill_coordinates(force: bool = False):
    """
    Fills in stop.lat/stop.lng for approved routes generated before
    Stop.lat/lng existed (or where Places didn't recognize a stop at the
    time) — this is what makes index.html's "View route on map" button
    appear (it's hidden whenever every stop in a route lacks coordinates,
    since a map with no pins would just look broken).

    For each targeted route, only stops missing lat/lng are looked up
    (force=true re-checks every stop instead, even ones that already have
    coordinates). Deliberately leaves stop.photo_url alone even when a
    photo lookup happens to return one — the goal here is coordinates only,
    not spending extra Places/Unsplash quota re-fetching photos that
    already work.

    Costs roughly $0.032 x number of stops checked (Google Places Text
    Search Pro SKU pricing). Returns how many routes were checked/updated,
    how many stops got coordinates, and the names of stops Places still
    couldn't match (worth a manual look).
    """
    targets = database.list_approved_missing_coordinates(force=force)
    routes_updated = 0
    stops_filled = 0
    unmatched: list[str] = []

    for row in targets:
        video_id = row["video_id"]
        itinerary = database.get_itinerary(video_id)
        if not itinerary:
            continue
        city = destination_search_city(itinerary.destination)
        route_changed = False

        for day in itinerary.days:
            for stop in day.stops:
                if not force and stop.lat is not None and stop.lng is not None:
                    continue
                name_query = stop.name if city.lower() in stop.name.lower() else f"{stop.name}, {city}"
                _, location = _get_place_photo_and_location(name_query)
                if location:
                    stop.lat, stop.lng = location
                    stops_filled += 1
                    route_changed = True
                else:
                    unmatched.append(f"{stop.name} ({itinerary.destination})")

        if route_changed:
            database.save_days(video_id, itinerary.days)
            routes_updated += 1

    for name in unmatched:
        print(f"[Coordinates backfill] No Places match for stop: {name}")

    return {
        "status": "ok",
        "routes_checked": len(targets),
        "routes_updated": routes_updated,
        "stops_filled": stops_filled,
        "stops_unmatched": len(unmatched),
        "unmatched_stop_names": unmatched,
        "approx_cost_usd": round(0.032 * (stops_filled + len(unmatched)), 4),
    }


@app.post("/admin/refresh-activity-booking-links", dependencies=[Depends(verify_admin_secret)])
def admin_backfill_activity_booking_urls():
    """
    RETIRED (2026-11-30) — DO NOT RUN. Disabled below rather than deleted,
    so this stays documented rather than silently vanishing.

    This endpoint, and the ai_analyzer._getyourguide_affiliate_url /
    _attach_booking_urls activity+sight branch it was built to backfill,
    both build GetYourGuide links in the `https://www.getyourguide.com/
    s/?q=...` format — confirmed LIVE (Correction 2 investigation,
    2026-11-30) to be broken: that endpoint ignores the query entirely and
    always shows the same generic results (Sydney), exactly the bug Phase
    A item 1 exists to fix. _attach_booking_urls's activity/sight branch
    has already been removed so new routes stop getting this broken link
    baked into stop.booking_url at generation time — see that function's
    docstring. Running this endpoint would do the opposite: re-populate
    booking_url with the SAME broken format on every activity stop,
    which — because the frontend checks `stop.booking_url || gygFallbackUrl`
    and a non-empty booking_url always wins — would override the correct
    GYG_LOCATIONS/live-resolve link with a broken one for every route it
    touches. Left in place only as a historical record of the old
    approach; no admin.html button calls it.
    """
    return {
        "status": "disabled",
        "reason": "This endpoint's GetYourGuide query format is confirmed broken (always shows the wrong city) — see this function's docstring. It would undo Phase A item 1's fix if run. Left disabled, not deleted.",
    }


def _unused_admin_backfill_activity_booking_urls_body():  # pragma: no cover — dead code, kept only as a historical reference; never called.
    routes = database.list_by_status("approved") + database.list_by_status("pending")
    routes_updated = 0
    stops_updated = 0
    # Diagnostic (Nov 2026): this endpoint was failing with a bare
    # "TypeError: Failed to fetch" in the browser and no server-side error
    # ever surfaced to us (no shell/log access from this session). That
    # symptom is what an UNHANDLED exception looks like from the browser —
    # Starlette's CORSMiddleware never gets a chance to add CORS headers to
    # a response that errored out past it, so fetch() reports it as a CORS
    # failure even though the real cause is a crash somewhere in this loop.
    # Catching per-route and returning what broke (instead of raising) lets
    # us see the real cause in the JSON response on the next run, then this
    # try/except and the errors list can come back out once it's fixed.
    errors: list[str] = []

    for row in routes:
        video_id = row["video_id"]
        try:
            itinerary = database.get_itinerary(video_id)
            if not itinerary:
                continue
            city = destination_search_city(itinerary.destination)
            route_changed = False

            for day in itinerary.days:
                for stop in day.stops:
                    if stop.category != "activity":
                        continue
                    name = (stop.name or "").strip()
                    if not name:
                        continue
                    new_url = _getyourguide_affiliate_url(f"{name} {city}".strip())
                    if new_url != (stop.booking_url or ""):
                        stop.booking_url = new_url
                        stops_updated += 1
                        route_changed = True

            if route_changed:
                database.save_days(video_id, itinerary.days)
                routes_updated += 1
        except Exception as e:
            errors.append(f"{video_id}: {type(e).__name__}: {e}")

    return {
        "status": "ok" if not errors else "completed_with_errors",
        "routes_checked": len(routes),
        "routes_updated": routes_updated,
        "stops_updated": stops_updated,
        "errors": errors,
    }


@app.get("/admin/google-photo-leak-counts", dependencies=[Depends(verify_admin_secret)])
def admin_google_photo_leak_counts():
    """
    Dec 2026 key-leak fix — read-only, ZERO Google Places calls (safe to
    run even while Places billing is suspended on this account). Answers
    Gerry's exact question after confirming the live leak (a route photo
    URL with the API key visible, key ending "...6E2M"): how many records
    across the database still contain a raw places.googleapis.com URL,
    and therefore roughly how many photos the prepared-but-not-yet-run
    extended /admin/backfill-stop-photos would need to re-download to
    clean them up. See database.count_google_photo_url_exposure for the
    exact counting logic/caveats (e.g. why trip_candidates_cache/
    trip_hotel_cache rows are reported separately — they get deleted, not
    re-downloaded).
    """
    return database.count_google_photo_url_exposure()


@app.post("/admin/backfill-stop-photos", dependencies=[Depends(verify_admin_secret)])
def admin_backfill_stop_photos(force: bool = False, all_statuses: bool = False, dry_run: bool = True):
    """
    Re-resolves every stop photo that's still a raw places.googleapis.com
    URL and permanently caches it onto our own Volume (see
    _build_photo_url/_cache_photo_to_volume in places.py). Those URLs were
    stored directly in the database before that fix shipped, and Google's
    photo `name` tokens expire — confirmed live that a months-old one now
    400s with "The photo resource in the request is invalid" — so every
    route generated before this fix is one expiry away from silently
    losing photos it used to have (frontend's imgFallback swaps in the
    gradient placeholder rather than a broken-image icon, which is why
    this reads as "missing" rather than erroring loudly).

    Dec 2026 extension (Gerry's key-leak follow-up — a leaked URL bakes
    PLACES_API_KEY straight into its query string, see
    places._build_photo_media_url, so this is now a security fix, not
    just a broken-photo fix):
      - all_statuses=False (default, unchanged): only approved routes —
        the original behaviour. all_statuses=True widens this to every
        route status (private/pending/rejected too), since a leaked key
        is exposed from ANY status whose preview/share link can be
        opened, not just approved ones.
      - Also now patches stop_cache directly for every stop it
        successfully re-resolves (database.upsert_stop_cache) — the
        table the OLD version of this endpoint never touched, which is
        why a stop could keep re-leaking even after its route was
        "fixed" (the next route to reuse that exact city+stop name would
        silently pull the still-poisoned stop_cache row). A resolution
        that fails writes nothing to stop_cache (upsert_stop_cache's own
        no-op-on-empty-photo_url guard) — same "retry next time" design
        as the new /trip/build candidate-photo resolution.
      - dry_run=True is now the DEFAULT (same safety convention as
        /admin/backfill-places-facts) — counts exactly what a real run
        would do, with ZERO Google Places calls, zero cost, and zero
        writes. Explicitly pass dry_run=False to actually spend quota and
        write changes. Per Gerry (Dec 2026): Google Places is currently
        suspended on this account (billing suspended) — do NOT pass
        dry_run=False until she says billing/the key situation is
        resolved; a real run would fail anyway while suspended.

    Same shape/cost model as /admin/backfill-coordinates otherwise: one
    Places call per stop actually re-resolved. force=True also re-checks
    routes/stops whose photos are already on our own /uploads/ (e.g.
    after a quality change); default only touches the ones still
    pointing straight at Google.
    """
    lister = database.list_all_with_google_photo_urls if all_statuses else database.list_approved_with_google_photo_urls
    targets = lister(force=force)

    if dry_run:
        # Zero-cost count: how many stops across these routes are still
        # google-url (or, with force=True, how many would be re-checked),
        # with NO Places call and NO write — just a report of what a real
        # run (dry_run=False) would attempt.
        routes_would_touch = 0
        stops_would_attempt = 0
        for row in targets:
            itinerary = database.get_itinerary(row["video_id"])
            if not itinerary:
                continue
            route_has_target = False
            for day in itinerary.days:
                for stop in day.stops:
                    is_google_url = "places.googleapis.com" in (stop.photo_url or "")
                    if force or is_google_url:
                        stops_would_attempt += 1
                        route_has_target = True
            if route_has_target:
                routes_would_touch += 1
        return {
            "status": "dry_run",
            "all_statuses": all_statuses,
            "force": force,
            "routes_checked": len(targets),
            "routes_would_update": routes_would_touch,
            "stops_would_attempt": stops_would_attempt,
            "approx_cost_usd_if_run": round(0.032 * stops_would_attempt, 4),
            "note": "No Places calls made, nothing written. Pass dry_run=false to actually run this.",
        }

    routes_updated = 0
    stops_fixed = 0
    unmatched: list[str] = []

    for row in targets:
        video_id = row["video_id"]
        itinerary = database.get_itinerary(video_id)
        if not itinerary:
            continue
        city = destination_search_city(itinerary.destination)
        route_changed = False

        for day in itinerary.days:
            for stop in day.stops:
                is_google_url = "places.googleapis.com" in (stop.photo_url or "")
                if not force and not is_google_url:
                    continue
                name_query = stop.name if city.lower() in stop.name.lower() else f"{stop.name}, {city}"
                photo_url, _location = _get_place_photo_and_location(name_query)
                if photo_url:
                    stop.photo_url = photo_url
                    stops_fixed += 1
                    route_changed = True
                    database.upsert_stop_cache(city, stop.name, photo_url)
                elif is_google_url:
                    unmatched.append(f"{stop.name} ({itinerary.destination})")

        if route_changed:
            database.save_days(video_id, itinerary.days)
            routes_updated += 1

    for name in unmatched:
        print(f"[Stop photos backfill] No Places match for stop: {name}")

    return {
        "status": "ok",
        "all_statuses": all_statuses,
        "routes_checked": len(targets),
        "routes_updated": routes_updated,
        "stops_fixed": stops_fixed,
        "stops_unmatched": len(unmatched),
        "unmatched_stop_names": unmatched,
        "approx_cost_usd": round(0.032 * (stops_fixed + len(unmatched)), 4),
    }


@app.post("/admin/backfill-places-facts", dependencies=[Depends(verify_admin_secret)])
def admin_backfill_places_facts(video_ids: str = "", dry_run: bool = True, refresh_places: bool = True):
    """
    Task 8 backfill (Nov 2026) for routes generated BEFORE Google-Places
    facts + fact-grounded descriptions existed. For each targeted route:
      1. places.backfill_stop_facts(itinerary) — force-refreshes every
         stop's place_type/address/area_label/opening_hours_weekly/rating/
         price_level from a fresh Places lookup (see that function's
         docstring for why it can't just reuse enrich_itinerary_with_photos'
         normal stop_cache path here).
      2. generate_grounded_descriptions() — rewrites every stop's
         user-facing description, grounded ONLY in those facts. Pass
         video_notes="" for every stop — NOT the stop's current
         description (see the dry-run finding below for why).

    IMPORTANT — found via a real dry-run on 3 homepage routes (Nov 2026):
    passing the stop's EXISTING description as video_notes, like the live
    video-extraction pipeline does, is wrong here. That existing
    description is pre-task-8 AI prose that itself still contains exactly
    the history/numbers/superlatives task 8 exists to remove ("Vienna's
    most legendary Konditorei, founded in 1786...", "One of Malta's most
    magnificent baroque interiors..."). _GROUNDED_DESCRIPTION_SYSTEM's
    rule 4 explicitly allows keeping a superlative claim when it's
    "present in video_notes" — which is the right call for a REAL video's
    raw observations, but means an old route's own old fabricated prose,
    fed back in as "video_notes", can sail straight through untouched.
    Confirmed live: Wiener Christkindlmarkt kept "one of Europe's largest"
    and St. John's Co-Cathedral's description didn't change AT ALL. So for
    backfill specifically this treats every stop like Build Your Own Trip
    (no video at all, video_notes="") — grounded purely in verified Places
    facts, nothing carried over from the old write-up, guaranteeing none
    of the old fabricated claims can survive.

    video_ids: optional comma-separated list of specific video_ids to
    target (e.g. Gerry's homepage preview set) — leave empty to target
    EVERY approved route. Always pass specific video_ids for a first,
    small preview before running it with no filter.

    dry_run=True (the default — this endpoint NEVER writes by accident):
    does the real Places + Haiku work and returns a before/after preview
    per route, but does not call database.save_days, so nothing changes
    on the live site. Pass dry_run=false once Gerry has reviewed the
    preview and wants it actually saved.

    refresh_places=True (default): calls places.backfill_stop_facts(), a
    real (paid) Places lookup per stop. Set to False to skip Places
    entirely and read each stop's facts back out of stop_cache instead
    (places.apply_cached_stop_facts) — free, but only finds anything for a
    stop that was ALREADY backfilled at least once before (backfill_stop_facts
    writes its results into stop_cache even under dry_run=true, so a
    previous preview run already seeded it). Use this when only the
    description prompt changed and the facts from a prior run are still
    good — e.g. iterating on _GROUNDED_DESCRIPTION_SYSTEM's wording without
    paying for Places again on every retry.

    Cost: ~$0.032/stop (Places Text Search Pro, only when refresh_places is
    true) + ~$0.0003/route (one batched Haiku call per route, always
    charged — regenerating descriptions is the point of every call to this
    endpoint). Charged the same whether dry_run is true or false, since the
    Places/AI calls happen either way; only the final database write is
    skipped under dry_run. approx_cost_usd below includes both (the Places
    portion is an estimate — Places doesn't return per-call cost, so it's
    stop count x $0.032).
    """
    ids = [v.strip() for v in video_ids.split(",") if v.strip()]
    rows = [{"video_id": v} for v in ids] if ids else database.list_by_status("approved")

    results = []
    total_cost = 0.0
    stops_checked_total = 0
    places_stops_attempted = 0
    for row in rows:
        video_id = row["video_id"]
        itinerary = database.get_itinerary(video_id)
        if not itinerary:
            results.append({"video_id": video_id, "error": "not found"})
            continue

        before = [
            {
                "name": s.name, "description": s.description, "place_type": s.place_type,
                "address": s.address, "area_label": s.area_label,
            }
            for day in itinerary.days for s in day.stops
        ]
        stops_checked_total += len(before)

        if refresh_places:
            # backfill_stop_facts() makes one billed Places Text Search
            # call per stop regardless of whether it finds a confident
            # match — so the attempted count (= every stop in this route),
            # not its own return value (stops with at least one new fact),
            # is what actually tracks cost. See places_cost_estimate below.
            stops_filled = backfill_stop_facts(itinerary)
            places_stops_attempted += len(before)
        else:
            stops_filled = apply_cached_stop_facts(itinerary)

        stop_inputs = [
            {
                "name": s.name, "video_notes": "", "place_type": s.place_type,
                "address": s.address, "area_label": s.area_label, "rating": s.rating,
                "user_rating_count": s.user_rating_count, "price_level": s.price_level,
                "opening_hours_weekly": s.opening_hours_weekly,
            }
            for day in itinerary.days for s in day.stops
        ]
        grounded, cost = generate_grounded_descriptions(stop_inputs)
        total_cost += cost
        for day in itinerary.days:
            for s in day.stops:
                if s.name in grounded:
                    s.description = grounded[s.name]

        after = [
            {
                "name": s.name, "description": s.description, "place_type": s.place_type,
                "address": s.address, "area_label": s.area_label,
            }
            for day in itinerary.days for s in day.stops
        ]

        if not dry_run:
            database.save_days(video_id, itinerary.days)

        results.append({
            "video_id": video_id,
            "destination": itinerary.destination,
            "stops_filled": stops_filled,
            "saved": not dry_run,
            "before": before,
            "after": after,
        })

    # Only stops that actually triggered a fresh (billed) Places call cost
    # anything here — when refresh_places=False this is 0 regardless of
    # stops_checked_total, since apply_cached_stop_facts never calls Places.
    # When refresh_places=True, every stop in the targeted routes triggers
    # one, matched or not (places_stops_attempted), not just the subset
    # backfill_stop_facts found a confident match for.
    places_cost_estimate = round(0.032 * places_stops_attempted, 4)
    return {
        "status": "ok",
        "dry_run": dry_run,
        "refresh_places": refresh_places,
        "routes_checked": len(rows),
        "approx_cost_usd": round(total_cost + places_cost_estimate, 4),
        "haiku_cost_usd": round(total_cost, 4),
        "places_cost_estimate_usd": places_cost_estimate,
        "routes": results,
    }


@app.post("/admin/backfill-is-free", dependencies=[Depends(verify_admin_secret)])
def admin_backfill_is_free(video_ids: str = "", dry_run: bool = True):
    """
    Task 13 backfill (Nov 2026): retroactively fills is_free (and, as of
    the "three states" follow-up, is_likely_paid too — same backfill_stop_
    facts() call now sets both) on routes generated BEFORE places.
    _is_free_by_type existed, so the frontend's "Get tickets via
    GetYourGuide" gate (index.html's renderAiStopCard) shows correctly:
    the "Free" label when is_free, the ticket button when is_likely_paid,
    and neither when both are false — confirmed live on real routes
    (Vienna, Bari) that EVERY stop had is_free=false, including
    obviously-free places (Stephansplatz, Graben & Kohlmarkt, Votivkirche,
    Vienna Rathaus exterior) — because no classification ever ran on the
    video-extraction path before task 13.

    Deliberately narrower than /admin/backfill-places-facts above: calls
    the SAME places.backfill_stop_facts() (one Places Text Search Pro
    call per stop — same cost, ~$0.032/stop) but skips
    generate_grounded_descriptions() entirely, so it NEVER rewrites a
    stop's description. That endpoint's dry-run already found old AI
    descriptions can get silently reworded by the Haiku pass even when
    only facts were meant to change — pointless risk here, since all this
    needs is is_free/price_level refreshed, not new prose. Also cheaper:
    no Haiku cost at all, only the Places calls.

    video_ids: optional comma-separated list to target specific routes
    (e.g. Vienna/Bari first, to verify, before running with no filter).
    Leave empty to target EVERY approved route.

    dry_run=True (default): runs the real (billed) Places lookups and
    returns a before/after is_free/price_level preview per stop, but never
    calls database.save_days — nothing changes on the live site. Pass
    dry_run=false once the preview looks right.
    """
    ids = [v.strip() for v in video_ids.split(",") if v.strip()]
    rows = [{"video_id": v} for v in ids] if ids else database.list_by_status("approved")

    results = []
    stops_attempted_total = 0
    for row in rows:
        video_id = row["video_id"]
        itinerary = database.get_itinerary(video_id)
        if not itinerary:
            results.append({"video_id": video_id, "error": "not found"})
            continue

        before = [
            {"name": s.name, "category": s.category, "is_free": s.is_free,
             "is_likely_paid": getattr(s, "is_likely_paid", False), "price_level": s.price_level}
            for day in itinerary.days for s in day.stops
        ]
        stops_attempted_total += len(before)

        backfill_stop_facts(itinerary)

        after = [
            {"name": s.name, "category": s.category, "is_free": s.is_free,
             "is_likely_paid": getattr(s, "is_likely_paid", False), "price_level": s.price_level}
            for day in itinerary.days for s in day.stops
        ]

        if not dry_run:
            database.save_days(video_id, itinerary.days)

        results.append({
            "video_id": video_id,
            "destination": itinerary.destination,
            "now_free_count": sum(1 for s in after if s["is_free"]),
            # Task 13 follow-up (Nov 2026, "three states" fix): how many
            # stops this run flagged as a real ticketed attraction — the
            # OTHER half of the three-state picture (is_free handles the
            # first half above). A stop counted in neither this nor
            # now_free_count is the deliberate third state: genuinely
            # unsure, so the frontend shows neither a "Free" label nor a
            # "Get tickets" button for it.
            "now_likely_paid_count": sum(1 for s in after if s["is_likely_paid"]),
            "saved": not dry_run,
            "before": before,
            "after": after,
        })

    return {
        "status": "ok",
        "dry_run": dry_run,
        "routes_checked": len(rows),
        "places_cost_estimate_usd": round(0.032 * stops_attempted_total, 4),
        "routes": results,
    }


@app.post("/admin/backfill-destination-country", dependencies=[Depends(verify_admin_secret)])
def admin_backfill_destination_country(video_ids: str = "", dry_run: bool = True):
    """
    Task 13 backfill (Nov 2026): fills destination_country/
    destination_country_code on routes generated before task 13 existed,
    so the frontend's iVisaUrl can show a real per-country visa link
    instead of always falling back to iVisa's generic homepage — see
    index.html's iVisaUrl and _IVISA_COUNTRY_SLUGS.

    Much cheaper than the two backfills above: ONE Places Text Search Pro
    call per ROUTE (places.resolve_destination_country), not per stop —
    see backfill_destination_country.

    video_ids: optional comma-separated list to target specific routes.
    Leave empty to target EVERY approved route.

    dry_run=True (default): runs the real Places lookup and returns the
    resolved country per route, but never calls database.save_days —
    nothing changes on the live site. Pass dry_run=false once the preview
    looks right.
    """
    ids = [v.strip() for v in video_ids.split(",") if v.strip()]
    rows = [{"video_id": v} for v in ids] if ids else database.list_by_status("approved")

    results = []
    for row in rows:
        video_id = row["video_id"]
        itinerary = database.get_itinerary(video_id)
        if not itinerary:
            results.append({"video_id": video_id, "error": "not found"})
            continue

        before_code = itinerary.destination_country_code
        found = backfill_destination_country(itinerary)

        if not dry_run and found:
            database.save_destination_country(
                video_id, itinerary.destination_country, itinerary.destination_country_code,
            )

        results.append({
            "video_id": video_id,
            "destination": itinerary.destination,
            "before_code": before_code,
            "resolved_country": itinerary.destination_country,
            "resolved_code": itinerary.destination_country_code,
            "found": found,
            "saved": not dry_run and found,
        })

    return {
        "status": "ok",
        "dry_run": dry_run,
        "routes_checked": len(rows),
        "places_cost_estimate_usd": round(0.032 * len(rows), 4),
        "routes": results,
    }


@app.get("/admin/pending", dependencies=[Depends(verify_admin_secret)])
def admin_list_pending():
    """Full content of every route awaiting review — for the admin panel's Pending tab."""
    return database.list_by_status("pending")


@app.get("/admin/approved", dependencies=[Depends(verify_admin_secret)])
def admin_list_approved():
    """Full content of every published route — for the admin panel's Published tab."""
    return database.list_by_status("approved")


@app.get("/admin/creator-requests", dependencies=[Depends(verify_admin_secret)])
def admin_list_creator_requests():
    """The admin panel's new 'Creator requests' tab (Dec 29 2026, gogetway.com/creators)."""
    return {"requests": database.list_creator_requests()}


@app.post("/admin/creator-requests/{request_id}/status", dependencies=[Depends(verify_admin_secret)])
def admin_set_creator_request_status(request_id: int, body: CreatorRequestStatusIn):
    """Updates a creator request's status — the tab's new/in progress/sent dropdown."""
    if body.status not in ("new", "in_progress", "sent"):
        raise HTTPException(400, "status must be one of: new, in_progress, sent")
    if not database.set_creator_request_status(request_id, body.status):
        raise HTTPException(404, "Request not found")
    return {"status": "ok", "id": request_id}


@app.get("/admin/stats", dependencies=[Depends(verify_admin_secret)])
def admin_stats():
    """Counts for the admin panel's Statistics tab."""
    return database.get_stats()


# Google's own published pricing for the two Places API (New) SKUs this
# backend actually calls (developers.google.com/maps/billing-and-pricing/
# pricing, confirmed Dec 2026) — first-tier price (up to 100,000 calls/
# month), which is the tier GetWay is nowhere close to leaving:
#   - "Place Details Photos" (Enterprise, GetPhotoMedia): 1,000 free/mo,
#     then $7.00/1000 = $0.007/call.
#   - "Text Search Pro" (SearchText): 5,000 free/mo, then $32.00/1000 =
#     $0.032/call — same constant already used everywhere else in this
#     file for Places Text Search cost estimates. Approximation: a few of
#     GetWay's SearchText calls (Build Your Own Trip's attraction/hotel
#     search, which also requests rating/priceLevel) are actually on the
#     pricier Enterprise SKU (1,000 free/mo, $35/1000) — this dashboard
#     blends everything into Pro-tier numbers for simplicity, which is
#     the common case by call volume (every video-route stop lookup).
#     Real total can run slightly above this estimate; the exact number
#     is always the Billing console link below, never computed here.
_GOOGLE_PHOTO_OVERAGE_COST_PER_CALL_USD = 0.007
_GOOGLE_SEARCH_OVERAGE_COST_PER_CALL_USD = 0.032
_GOOGLE_PHOTO_FREE_CAP_PER_MONTH = 1000
_GOOGLE_SEARCH_FREE_CAP_PER_MONTH = 5000
# Gerry's own daily quota cap in Google Cloud Console (Dec 2026,
# "GetPhotoMediaRequest per day") — mirrored here ONLY for display
# alongside today's count; not enforced in code, Google enforces it.
_GOOGLE_PHOTO_DAILY_CAP = 30


@app.get("/admin/api-usage", dependencies=[Depends(verify_admin_secret)])
def admin_api_usage():
    """
    Dec 2026 (Gerry, after the key-leak cleanup) — read-only usage
    dashboard for admin.html's top banner: today's/this month's Google
    Places call counts (GetWay's own counters — see
    database.increment_api_usage, called from places._record_api_usage
    at the 4 real Places call sites) plus an approximate overage cost.
    Zero Google calls, zero Google Billing API access — this reads only
    GetWay's own database. "approx_overage_cost_usd" is a rough estimate
    (see the pricing comment above); the exact bill is always the
    Billing console link in the same banner, never this endpoint.
    """
    return database.get_api_usage_summary(
        photo_daily_cap=_GOOGLE_PHOTO_DAILY_CAP,
        photo_free_cap_per_month=_GOOGLE_PHOTO_FREE_CAP_PER_MONTH,
        search_free_cap_per_month=_GOOGLE_SEARCH_FREE_CAP_PER_MONTH,
        photo_overage_cost_per_call_usd=_GOOGLE_PHOTO_OVERAGE_COST_PER_CALL_USD,
        search_overage_cost_per_call_usd=_GOOGLE_SEARCH_OVERAGE_COST_PER_CALL_USD,
    )


@app.get("/admin/openai-transcription-usage", dependencies=[Depends(verify_admin_secret)])
def admin_openai_transcription_usage():
    """
    Dec 21 2026 (Gerry's condition on the OpenAI transcript fallback) —
    read-only usage dashboard: today's/this month's real gpt-transcribe
    call count, total minutes transcribed, and total real $ cost (see
    database.increment_openai_transcription_usage, called only from the
    main extraction endpoint right after a transcribe_audio_openai call
    that actually produced a transcript). Zero OpenAI calls of its own.
    """
    return database.get_openai_transcription_usage_summary()


@app.get("/admin/export", dependencies=[Depends(verify_admin_secret)])
def admin_export_routes():
    """
    Dumps every approved route as a downloadable JSON file.

    Used by the "Export all routes" button in admin.html, and by the
    nightly backup GitHub Action (.github/workflows/backup.yml) which
    hits this endpoint and commits the result to backups/ in the repo —
    a second copy of the data independent of the Railway Volume.
    """
    routes = database.list_by_status("approved")
    payload = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "count": len(routes),
        "routes": routes,
    }
    body = json.dumps(payload, indent=2, ensure_ascii=False, default=str)
    filename = f"routes-{datetime.now(timezone.utc).strftime('%Y-%m-%d')}.json"
    return Response(
        content=body,
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/admin/approve/{video_id}", dependencies=[Depends(verify_admin_secret)])
def admin_approve(video_id: str):
    """Marks a route as approved — makes it eligible for public display."""
    if not database.set_status(video_id, "approved"):
        raise HTTPException(404, "Route not found")
    # Approval is a strong signal the stops' current photos/addresses are
    # good — save them for reuse if this same city gets another route
    # generated later (e.g. a second Rome video also featuring the Colosseum).
    itinerary = database.get_itinerary(video_id)
    if itinerary:
        database.cache_stops_from_itinerary(itinerary.destination, itinerary)
    return {"status": "ok", "video_id": video_id, "new_status": "approved"}


@app.post("/admin/reject/{video_id}", dependencies=[Depends(verify_admin_secret)])
def admin_reject(video_id: str):
    """
    Marks a route as rejected (soft delete — kept in the DB so the
    Statistics tab can show a rejected count, and so a reject can be
    undone). Use DELETE /admin/route/{video_id} to permanently remove it.
    """
    if not database.set_status(video_id, "rejected"):
        raise HTTPException(404, "Route not found")
    return {"status": "ok", "video_id": video_id, "new_status": "rejected"}


@app.post("/admin/hide/{video_id}", dependencies=[Depends(verify_admin_secret)])
def admin_hide(video_id: str):
    """Un-publishes an approved route back to pending (the panel's 'Скрий' button)."""
    if not database.set_status(video_id, "pending"):
        raise HTTPException(404, "Route not found")
    return {"status": "ok", "video_id": video_id, "new_status": "pending"}


@app.post("/admin/make-private/{video_id}", dependencies=[Depends(verify_admin_secret)])
def admin_make_private(video_id: str):
    """
    Fix 4 (Dec 2026) — the admin panel's "Private" toggle, switched on.
    Independent of status/approve-reject: a private route stays reachable
    only via its own direct link (GET /itinerary/{video_id}, GET
    /trip/{slug} — neither filters on this) but disappears from the
    public library and search (GET /routes, via
    database.list_public_approved) and gets a noindex tag server-side
    (see middleware.js) for any visit via a direct ?route= link.
    """
    if not database.set_route_privacy(video_id, True):
        raise HTTPException(404, "Route not found")
    return {"status": "ok", "video_id": video_id, "is_private": True}


@app.post("/admin/make-public/{video_id}", dependencies=[Depends(verify_admin_secret)])
def admin_make_public(video_id: str):
    """Fix 4 (Dec 2026) — the admin panel's "Private" toggle, switched off."""
    if not database.set_route_privacy(video_id, False):
        raise HTTPException(404, "Route not found")
    return {"status": "ok", "video_id": video_id, "is_private": False}


_VISIBILITY_STATES = {
    "draft":     ("pending",  None),
    "link_only": ("approved", True),
    "published": ("approved", False),
}


@app.post("/admin/set-visibility/{video_id}", dependencies=[Depends(verify_admin_secret)])
def admin_set_visibility(video_id: str, body: VisibilityIn):
    """
    Dec 23 2026 (Gerry) — the admin panel's single "Чернова / Само с линк /
    Публикуван" select. Replaces 4 separate button clicks (Approve, Hide,
    Make public, Make private) with ONE call that sets both underlying
    fields (status, is_private) atomically — see models.VisibilityIn for
    the exact mapping. Reject is intentionally NOT reachable here — it
    stays its own button/endpoint (POST /admin/reject/{video_id}), a
    distinct soft-delete action, not a visibility level.

    "link_only" needs no login to view: GET /itinerary/{video_id} (and
    GET /trip/{slug}) have no auth check and don't look at is_private —
    it only controls whether the route is LISTED (GET /routes) and
    indexable (see models.VisibilityIn's own docstring / is_private's
    original Fix-4 docstring on admin_make_private above). Anyone who has
    the direct link can always open it.
    """
    if body.state not in _VISIBILITY_STATES:
        raise HTTPException(400, "state must be one of: draft, link_only, published")
    new_status, is_private = _VISIBILITY_STATES[body.state]
    if not database.set_status(video_id, new_status):
        raise HTTPException(404, "Route not found")
    if is_private is not None:
        database.set_route_privacy(video_id, is_private)
    if new_status == "approved":
        # Same reasoning as admin_approve above — a stop's current
        # photo/address is worth reusing for a later route in the same city.
        itinerary = database.get_itinerary(video_id)
        if itinerary:
            database.cache_stops_from_itinerary(itinerary.destination, itinerary)
    return {"status": "ok", "video_id": video_id, "new_status": new_status, "is_private": is_private}


@app.post("/admin/set-creator-joined/{video_id}", dependencies=[Depends(verify_admin_secret)])
def admin_set_creator_joined(video_id: str):
    """
    Phase 1 follow-up (Dec 2026, Gerry's consent requirement) — the admin
    panel's "Creator joined" toggle, switched on. Flips index.html's
    byline/footer from "Built by GetWay from @handle's video" to "Map
    guide by @handle" for this one route — see models.py's
    Itinerary.creator_joined.
    """
    if not database.set_creator_joined(video_id, True):
        raise HTTPException(404, "Route not found")
    return {"status": "ok", "video_id": video_id, "creator_joined": True}


@app.post("/admin/unset-creator-joined/{video_id}", dependencies=[Depends(verify_admin_secret)])
def admin_unset_creator_joined(video_id: str):
    """Phase 1 follow-up (Dec 2026) — the admin panel's "Creator joined" toggle, switched off."""
    if not database.set_creator_joined(video_id, False):
        raise HTTPException(404, "Route not found")
    return {"status": "ok", "video_id": video_id, "creator_joined": False}


# Empirical per-summary cost, measured from ai_analyzer's actual Haiku
# pricing constants on a handful of real generate_trip_summary() calls —
# used only to show an estimate in regenerate-summaries' dry_run, not to
# gate anything. The real per-call cost is still measured and summed
# below when dry_run=False.
_SUMMARY_REGEN_EST_COST_PER_ROUTE_USD = 0.00125


@app.post("/admin/regenerate-summaries", dependencies=[Depends(verify_admin_secret)])
def admin_regenerate_summaries(dry_run: bool = True, ids: str = ""):
    """
    Phase 1 follow-up (Dec 2026, Gerry's point 3 + her Porto correction):
    regenerates the `summary` field for a set of routes with the new
    neutral-tone Haiku prompt (ai_analyzer.generate_trip_summary / the
    updated _TRIP_SUMMARY_SYSTEM) — nothing else about the route (stops,
    photos, status, creator_handle, approval, etc.) is touched; see
    database.update_summary_only.

    ids: optional comma-separated video_id's, e.g.
    "tt_7538009994608856342" for Porto — which is public but still
    'pending' (NOT approved), so the default "every approved route"
    selection below would silently skip it. Passing ids targets exactly
    those routes regardless of status — this never reads or changes
    status/approval, so using it does NOT approve anything. Omit ids
    (default "") for the original behavior: every route with
    status='approved'.

    dry_run=True (default): zero Google/Claude calls, nothing written —
    just counts the selected routes and estimates cost. dry_run=false:
    actually calls Haiku once per selected route and overwrites its
    summary, returning real per-call cost summed from Anthropic's own
    token usage (not an estimate).
    """
    requested_ids = [v.strip() for v in ids.split(",") if v.strip()]
    targets: list[tuple[str, str, list[str]]] = []
    missing_ids: list[str] = []
    if requested_ids:
        for video_id in requested_ids:
            it = database.get_itinerary(video_id)
            if it is None:
                missing_ids.append(video_id)
                continue
            stop_names = [s.name for d in it.days for s in d.stops]
            targets.append((video_id, it.destination, stop_names))
    else:
        for r in database.list_by_status("approved"):
            stop_names = [s.get("name", "") for d in r.get("days", []) for s in d.get("stops", [])]
            targets.append((r["video_id"], r["destination"], stop_names))

    if dry_run:
        return {
            "dry_run": True,
            "selected_routes": len(targets),
            "missing_ids": missing_ids,
            "estimated_cost_usd": round(len(targets) * _SUMMARY_REGEN_EST_COST_PER_ROUTE_USD, 4),
        }
    updated = []
    failed = []
    total_cost_usd = 0.0
    for video_id, destination, stop_names in targets:
        summary, cost_usd = generate_trip_summary(destination, stop_names)
        total_cost_usd += cost_usd
        if not summary:
            failed.append(video_id)
            continue
        if database.update_summary_only(video_id, summary):
            updated.append(video_id)
        else:
            failed.append(video_id)
    return {
        "dry_run": False,
        "selected_routes": len(targets),
        "missing_ids": missing_ids,
        "updated": len(updated),
        "failed": failed,
        "total_cost_usd": round(total_cost_usd, 4),
    }


@app.post("/admin/rewrite-summary", dependencies=[Depends(verify_admin_secret)])
def admin_rewrite_summary(itinerary: Itinerary):
    """
    Dec 24 2026 round 9 (Gerry: a manual stop edit in the admin panel left
    the summary stale, pointing at stops that no longer match) — the admin
    editor's "Rewrite summary" button. Same Haiku call
    /admin/regenerate-summaries above already uses (generate_trip_summary,
    empirically ~$0.00125/call per _SUMMARY_REGEN_EST_COST_PER_ROUTE_USD),
    just scoped to the ONE route currently open in the editor, fed from
    the request body — the admin's CURRENT, possibly-unsaved days/stops
    as held in the browser — rather than re-reading the database, so an
    edit not yet saved is still reflected in the rewrite. Doesn't write
    to the database itself; the admin still applies it via the normal
    "Save changes" / PUT /admin/route/{video_id} like every other field.
    """
    stop_names = [s.name for d in itinerary.days for s in d.stops]
    summary, cost_usd = generate_trip_summary(itinerary.destination, stop_names)
    if not summary:
        raise HTTPException(502, "Haiku rewrite failed — try again")
    return {"summary": summary, "cost_usd": round(cost_usd, 6)}


@app.put("/admin/meta/{video_id}", dependencies=[Depends(verify_admin_secret)])
def admin_update_meta(video_id: str, meta: RouteMeta):
    """
    Sets the homepage-grid curation fields (price category, filter tags,
    creator handle) an admin picks when curating a route — separate from
    the content editor since these don't come from the AI extraction.
    """
    if not database.set_route_meta(video_id, meta.price_category, meta.tags, meta.creator_handle):
        raise HTTPException(404, "Route not found")
    return {"status": "ok", "video_id": video_id}


@app.put("/admin/route/{video_id}", dependencies=[Depends(verify_admin_secret)])
def admin_update_route(video_id: str, itinerary: Itinerary):
    """
    Overwrites a route's content (stops, hero/gallery photos, destination,
    duration) from the admin panel's inline editor. Status is untouched —
    use /admin/approve, /admin/reject, or /admin/hide for that.
    """
    if not database.update_itinerary_content(video_id, itinerary):
        raise HTTPException(404, "Route not found")
    # A manual save is an even stronger signal than approval that these
    # specific photos/addresses are the right ones — cache them too.
    database.cache_stops_from_itinerary(itinerary.destination, itinerary)
    return {"status": "ok", "video_id": video_id}


@app.get("/admin/search-place", dependencies=[Depends(verify_admin_secret)])
def admin_search_place(name: str, destination: str):
    """
    Dec 21 2026 (Gerry) — backs the admin panel's "Add stop" button: looks
    up `name` (scoped to `destination`'s own city) via Google Places
    (places.search_place_for_admin) and returns enough to build a real
    Stop client-side. Never raises on "no match" — returns
    {"found": false} so the panel can show that plainly instead of an
    error.
    """
    return places_module.search_place_for_admin(name, destination)


@app.get("/admin/search-place-candidates", dependencies=[Depends(verify_admin_secret)])
def admin_search_place_candidates(name: str, destination: str, context_hint: str = ""):
    """
    Dec 23 2026 (Gerry) — backs the AI Check's missing-places "Add"
    button: see places.search_place_candidates_for_admin's docstring.
    Returns up to 3 full candidates (not auto-picked) for the admin to
    choose from, instead of search_place_for_admin's single auto-pick.
    """
    return {"candidates": places_module.search_place_candidates_for_admin(name, destination, context_hint)}


@app.get("/admin/cover-photo-candidates", dependencies=[Depends(verify_admin_secret)])
def admin_cover_photo_candidates(destination: str):
    """
    Dec 24 2026 round 10 (Gerry: a Naples route's auto-picked cover photo
    was a water lily) — the admin panel's new "Change cover photo" button:
    6 urban-filtered Unsplash candidates for this destination, for Gerry
    to pick from herself instead of trusting the automatic best-liked
    pick. See places.get_cover_photo_candidates.
    """
    return {"candidates": get_cover_photo_candidates(destination)}


@app.post("/admin/set-cover-photo/{video_id}", dependencies=[Depends(verify_admin_secret)])
def admin_set_cover_photo(video_id: str, body: CoverPhotoIn):
    """
    Dec 24 2026 round 10 (Gerry) — applies one of the 6 candidates
    GET /admin/cover-photo-candidates returned: persists hero_photo_url +
    hero_attribution TOGETHER, atomically (see database.set_hero_photo),
    so the credit line on the public route page is never left pointing at
    the wrong photographer. Fires Unsplash's required download-tracking
    ping now — this IS the moment the photo is actually being used, unlike
    when it was just one of 6 thumbnails shown to choose from. Applies
    immediately (like the visibility/creator-joined toggles) — no
    separate "Save changes" needed for this field.
    """
    if not database.set_hero_photo(video_id, body.url, body.attribution.model_dump() if body.attribution else None):
        raise HTTPException(404, "Route not found")
    if body.download_location:
        trigger_unsplash_download_url(body.download_location)
    return {"status": "ok", "video_id": video_id, "hero_photo_url": body.url}


@app.post("/admin/extract-stops-from-video", dependencies=[Depends(verify_admin_secret)])
def admin_extract_stops_from_video(req: ExtractRequest):
    """
    Dec 24 2026 round 10 (Gerry: "Маршрут от няколко видеа — поставям
    линк към друго видео на същия създател, системата извлича местата от
    него (както при генериране) и ми ги показва с отметки") — the admin
    editor's new "Add stops from another video" button, step 1: runs the
    SAME paid multimodal-analysis pipeline a brand-new route would (see
    _extract_stops_from_second_video), but makes NO database writes at
    all — the admin reviews the returned stops with a checkbox picker
    first. Once confirmed: the checked stops are pushed into DATA
    client-side exactly like any other manually-added stop (not
    persisted until the normal "Save changes" click), while the source
    video's URL and transcript are persisted right away via the two
    small immediate-write endpoints below (admin_add_source_video /
    admin_append_transcript) — see their own docstrings for why those
    two can't wait for "Save changes" the way stop content does. Real $
    cost: same as a full "Generate again"
    (Sonnet multimodal analysis) — the admin.html button warns about this
    with a confirm() dialog before calling here, same pattern as
    "Generate again"'s own doRegenerate.
    """
    stops, destination, transcript_text, cost_usd = _extract_stops_from_second_video(req.url, req.max_frames)
    return {
        "stops": stops,
        "destination": destination,
        "transcript_text": transcript_text,
        "cost_usd": cost_usd,
        "canonical_url": req.url,
    }


@app.post("/admin/add-source-video/{video_id}", dependencies=[Depends(verify_admin_secret)])
def admin_add_source_video(video_id: str, body: SourceVideoIn):
    """
    Dec 24 2026 round 10 (Gerry) — records a second (or third, ...) source
    video on a route once the admin confirms which of its stops to merge
    in. Applies immediately (like set-cover-photo/set-visibility) — see
    database.add_source_video's docstring for why this can't wait for the
    general "Save changes" PUT.
    """
    if not database.add_source_video(video_id, body.url):
        raise HTTPException(404, "Route not found")
    return {"status": "ok", "video_id": video_id}


@app.post("/admin/append-transcript/{video_id}", dependencies=[Depends(verify_admin_secret)])
def admin_append_transcript(video_id: str, body: AppendTranscriptIn):
    """
    Dec 24 2026 round 10 (Gerry: "Пази и транскриптите им за AI Check") —
    appends the merged video's transcript onto the route's stored
    transcript_text (see database.append_route_transcript), so a later
    AI Check can cross-reference BOTH videos' narration, not just the
    original one. Applies immediately, same as admin_add_source_video.
    """
    if not database.append_route_transcript(video_id, body.transcript_text, body.source_url):
        raise HTTPException(404, "Route not found")
    return {"status": "ok", "video_id": video_id}


@app.delete("/admin/route/{video_id}", dependencies=[Depends(verify_admin_secret)])
def admin_delete_route(video_id: str):
    """Permanently deletes a route (the panel's 'Изтрий' button)."""
    if not database.delete_itinerary_permanently(video_id):
        raise HTTPException(404, "Route not found")
    return {"status": "ok", "video_id": video_id, "deleted": True}


@app.get("/health")
def health():
    return {"status": "ok", "version": "0.2.0"}


@app.get("/version")
def version():
    """
    Reports which commit is actually running on this deploy. Railway sets
    RAILWAY_GIT_COMMIT_SHA / RAILWAY_GIT_BRANCH / RAILWAY_DEPLOYMENT_ID
    automatically on every service it builds — no config needed on our
    side. Lets us (or Gerry, or a future dry-run script) check "is the
    backend actually on the commit I just pushed?" without guessing from
    an "Active" status in the dashboard, which only means *a* build is
    serving traffic, not *which* one. Empty strings if run locally
    outside Railway (the env vars simply won't exist).
    """
    commit = os.environ.get("RAILWAY_GIT_COMMIT_SHA", "")
    return {
        "commit": commit,
        "commit_short": commit[:7] if commit else "",
        "branch": os.environ.get("RAILWAY_GIT_BRANCH", ""),
        "deployment_id": os.environ.get("RAILWAY_DEPLOYMENT_ID", ""),
        "service": os.environ.get("RAILWAY_SERVICE_NAME", ""),
        "environment": os.environ.get("RAILWAY_ENVIRONMENT_NAME", ""),
    }




# ── Rankings section photos (homepage "Most visited destinations") ────────

_RANKING_PHOTO_QUERIES = {
    # Keys match the `key` field on each entry in index.html's
    # GLOBAL_TOURISM_RANKINGS / GLOBAL_TOURISM_VOLUME_HIGHLIGHT — this is
    # fixed editorial content (the Rankings list), refreshed by hand once a
    # year alongside the ranking data itself, not a live per-visitor search.
    "paris-france": "Paris Eiffel Tower cityscape",
    "madrid-spain": "Madrid Gran Via street",
    "tokyo-japan": "Tokyo Shibuya crossing skyline",
    "rome-italy": "Rome Colosseum aerial",
    "milan-italy": "Milan Duomo cathedral",
    "bangkok-thailand": "Bangkok Wat Arun temple skyline",
}

_ranking_photos_cache: dict | None = None


@app.get("/demo/rankings-photos")
def get_rankings_photos():
    """
    Real photos for the homepage Rankings section's fixed city list,
    fetched from Unsplash server-side (keeps the API key off the client,
    cached in memory after the first mostly-successful call since this is
    fixed editorial content, not a live search).
    """
    global _ranking_photos_cache
    if _ranking_photos_cache is not None:
        return _ranking_photos_cache

    result = {}
    for key, query in _RANKING_PHOTO_QUERIES.items():
        candidates = sorted(
            _unsplash_candidates(query, per_page=10),
            key=lambda r: r.get("likes", 0), reverse=True,
        )
        if candidates:
            best = candidates[0]
            _trigger_unsplash_download(best)
            result[key] = {
                "url": best.get("urls", {}).get("regular", ""),
                "attribution": _attribution_from_candidate(best),
            }
        else:
            result[key] = {"url": "", "attribution": None}

    found = sum(1 for v in result.values() if v.get("url"))
    if found >= len(_RANKING_PHOTO_QUERIES) // 2:
        _ranking_photos_cache = result
    else:
        print(f"[Demo] Only found {found}/{len(_RANKING_PHOTO_QUERIES)} ranking photos — not caching, will retry next request")

    return result


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
