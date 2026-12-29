"""
database.py — SQLite cache layer.

Two tables:
  itineraries  — full extracted routes, keyed by video_id
  troll_cache  — previous troll-filter decisions (avoid re-checking same URL)

SQLite is perfect for this stage: zero setup, single file, fast reads.
Upgrade path: swap engine URL for PostgreSQL when you scale.
"""

import json
import os
import secrets
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from models import Itinerary

# CRITICAL: this must point at a Railway Volume mount (persistent disk),
# NOT a path inside the code directory. The code directory gets rebuilt
# from scratch on every deploy — a database file living there is wiped
# every single time new code is pushed. Set the DATA_DIR environment
# variable to the Volume's mount path (e.g. "/data") in Railway →
# Variables. Falls back to the old (non-persistent!) behavior only if
# DATA_DIR isn't set, so local development still works without a volume.
DATA_DIR = Path(os.getenv("DATA_DIR", str(Path(__file__).parent)))
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "getway.db"


def _conn() -> sqlite3.Connection:
    """Returns a thread-safe SQLite connection with dict rows."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Creates tables if they don't exist yet. Call once at app startup."""
    with _conn() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS itineraries (
                video_id    TEXT PRIMARY KEY,
                url         TEXT NOT NULL,
                destination TEXT NOT NULL,
                duration    TEXT NOT NULL,
                days_json   TEXT NOT NULL,       -- full Itinerary.days as JSON
                created_at  TEXT NOT NULL,
                added_by    TEXT DEFAULT 'ai'    -- 'ai' | 'manual' (admin panel later)
            );

            CREATE TABLE IF NOT EXISTS troll_cache (
                video_id    TEXT PRIMARY KEY,
                is_travel   INTEGER NOT NULL,    -- 1 = travel, 0 = rejected
                reason      TEXT,
                checked_at  TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS reviews (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                video_id    TEXT NOT NULL,       -- itinerary video_id, or a
                                                  -- fixed key for static demo
                                                  -- routes (e.g. "mallorca-demo-route")
                name        TEXT NOT NULL,
                title       TEXT NOT NULL,
                rating      INTEGER NOT NULL,
                text        TEXT NOT NULL,
                created_at  TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_reviews_video_id
                ON reviews (video_id);

            -- Dec 29 2026 (Gerry: new gogetway.com/creators request form —
            -- "Без автоматично генериране. Това е форма за заявка, а
            -- картата я правя аз") — every submission is just a queued
            -- request for Gerry to build the map herself; nothing here
            -- ever triggers the AI pipeline or a Google Places call. See
            -- main.py's POST /creator-requests (public, rate-limited) and
            -- GET/POST /admin/creator-requests (the admin panel's new
            -- "Creator requests" tab).
            CREATE TABLE IF NOT EXISTS creator_requests (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                name            TEXT NOT NULL,
                handle          TEXT NOT NULL,       -- TikTok/Instagram @handle, as typed
                email           TEXT NOT NULL,
                video_urls_json TEXT NOT NULL,       -- list[str], 1-3 links
                status          TEXT NOT NULL DEFAULT 'new',  -- new | in_progress | sent
                created_at      TEXT NOT NULL,
                comment         TEXT NOT NULL DEFAULT ''  -- optional free-text note from the creator, added Dec 29 2026
            );

            CREATE TABLE IF NOT EXISTS site_settings (
                id                       INTEGER PRIMARY KEY CHECK (id = 1),
                hero_slides_json         TEXT DEFAULT '[]',
                featured_route_ids_json  TEXT DEFAULT '[]'
            );

            CREATE TABLE IF NOT EXISTS stop_cache (
                cache_key          TEXT PRIMARY KEY,
                city               TEXT,
                stop_name          TEXT,
                photo_url          TEXT,
                maps_url_override  TEXT DEFAULT '',
                updated_at         TEXT
            );

            -- Correction 2 (2026-11-30): caches the live GetYourGuide
            -- location auto-resolve (see places.resolve_gyg_location) so a
            -- city outside the hand-verified GYG_LOCATIONS map only ever
            -- hits GYG's widget once. url IS NULL means "looked up, no
            -- confident match found" — a real, cached answer, not a miss —
            -- so the row's mere presence (not url's truthiness) is what
            -- means "already resolved, don't call the widget again".
            CREATE TABLE IF NOT EXISTS gyg_location_cache (
                city_key    TEXT PRIMARY KEY,
                url         TEXT,
                resolved_at TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_itineraries_destination
                ON itineraries (destination);

            CREATE TABLE IF NOT EXISTS trip_candidates_cache (
                cache_key        TEXT PRIMARY KEY,   -- "{city_lower}|{budget}|{activity_types}"
                city             TEXT NOT NULL,
                budget           TEXT NOT NULL,
                candidates_json  TEXT NOT NULL,       -- list[TripCandidate] as JSON
                created_at       TEXT NOT NULL,
                expires_at       TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS trip_hotel_cache (
                cache_key   TEXT PRIMARY KEY,   -- "{city_lower}|{budget}|{lat_rounded}|{lng_rounded}"
                city        TEXT NOT NULL,
                budget      TEXT NOT NULL,
                lat         REAL,
                lng         REAL,
                hotel_json  TEXT,               -- TripHotelRecommendation as JSON, or '' if none found
                created_at  TEXT NOT NULL,
                expires_at  TEXT NOT NULL
            );

            -- Real bug this fixes: _get_destination_gallery_unsplash and
            -- get_car_rental_photo_unsplash (places.py) were called fresh
            -- on EVERY /trip/build (no caching at all), each burning
            -- several Unsplash queries — Unsplash's free Demo tier is
            -- capped at 50 requests/hour, so a handful of Build Your Own
            -- Trip previews for popular destinations in the same hour
            -- could exhaust it, silently leaving LATER photo fetches in
            -- that same request (car rental fetches after the gallery)
            -- with nothing — confirmed live: a Norway build got a real
            -- hero/gallery photo but an empty car_rental_photo_url.
            -- Destination-level, not per-request — the same "Norway"
            -- gallery/car-rental photo is correct for every traveler.
            CREATE TABLE IF NOT EXISTS destination_gallery_cache (
                cache_key    TEXT PRIMARY KEY,   -- destination, lowercased/trimmed
                destination  TEXT NOT NULL,
                gallery_json TEXT NOT NULL,       -- list[{"url", "attribution"}] as JSON
                created_at   TEXT NOT NULL,
                expires_at   TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS car_rental_photo_cache (
                cache_key           TEXT PRIMARY KEY,   -- destination, lowercased/trimmed
                destination         TEXT NOT NULL,
                photo_url           TEXT NOT NULL DEFAULT '',  -- '' if none found (still cached, so a
                                                                 -- destination with no good match isn't
                                                                 -- re-queried every single build)
                attribution_json    TEXT,               -- UnsplashAttribution as JSON, or NULL
                created_at          TEXT NOT NULL,
                expires_at          TEXT NOT NULL
            );

            -- Dec 2026 (Gerry, Build Your Own Trip country filter): a
            -- destination's real country is essentially permanent (unlike
            -- a gallery photo or hotel price), so it's cached long and
            -- keyed on the destination name ALONE — not per (budget,
            -- activity_types) like trip_candidates_cache — so "Rome,
            -- low, food" and "Rome, high, shopping" share one lookup
            -- instead of paying for the same real-world fact twice. See
            -- places.resolve_destination_country.
            CREATE TABLE IF NOT EXISTS destination_country_cache (
                cache_key     TEXT PRIMARY KEY,   -- destination, lowercased/trimmed
                destination   TEXT NOT NULL,
                country_name  TEXT NOT NULL DEFAULT '',  -- '' if unresolved (still cached — see
                country_code  TEXT NOT NULL DEFAULT '',  -- get_destination_country_cache)
                created_at    TEXT NOT NULL,
                expires_at    TEXT NOT NULL
            );

            -- Homepage "Best places to visit this month" section — only 12
            -- possible keys (month names), and the same answer is correct
            -- for every visitor (seasonal patterns don't change year to
            -- year), so this is cached hard and long — see
            -- ai_analyzer.generate_month_calendar (generates all 12 months
            -- at once; every row here gets (re)written together).
            CREATE TABLE IF NOT EXISTS month_destinations_cache (
                cache_key         TEXT PRIMARY KEY,   -- month name, lowercased/trimmed
                month             TEXT NOT NULL,
                destinations_json TEXT NOT NULL,       -- list[{"name","reason"}] as JSON
                created_at        TEXT NOT NULL,
                expires_at        TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS custom_trips (
                slug                       TEXT PRIMARY KEY,   -- short, random, URL-safe — NOT sequential/guessable
                destination                TEXT NOT NULL,
                days                       INTEGER NOT NULL,
                people                     INTEGER NOT NULL DEFAULT 1,
                budget                     TEXT NOT NULL,
                selected_attractions_json  TEXT NOT NULL,       -- list[TripCandidate] as saved by the traveler — needed to reopen the builder pre-filled (edit-state)
                itinerary_json             TEXT NOT NULL,       -- full Itinerary as JSON — the locked, rendered snapshot (/trip/build's output)
                created_at                 TEXT NOT NULL,
                updated_at                 TEXT NOT NULL
            );

            -- Per-partner affiliate click counts (Booking, Expedia, Kiwitaxi,
            -- GoCity, etc.) — itineraries.affiliate_click_count is one total
            -- across every button on a route, with no way to tell which
            -- partner actually got clicked. This is the breakdown the admin
            -- Statistics tab's "Affiliate clicks by partner" card reads from.
            CREATE TABLE IF NOT EXISTS affiliate_partner_clicks (
                partner      TEXT PRIMARY KEY,
                click_count  INTEGER NOT NULL DEFAULT 0
            );

            -- Homepage CTA clicks (Nov 2026 homepage redesign: the two hero
            -- buttons "Paste a video" / "Pick a city"). Same cookie-free,
            -- no-PII counter pattern as affiliate_partner_clicks above —
            -- deliberately NOT a third-party analytics tool, so the
            -- Privacy Policy's "no cookies / no analytics tool" claim
            -- (Section 4) stays true without needing an update.
            CREATE TABLE IF NOT EXISTS home_cta_clicks (
                button_id    TEXT PRIMARY KEY,
                click_count  INTEGER NOT NULL DEFAULT 0
            );

            -- Homepage pageviews (Nov 2026 homepage redesign, decisions 5
            -- and 1-follow-up) — every page load, not just UTM-tagged
            -- ones: utm_source falls back to the referrer's bare domain
            -- (e.g. "instagram.com", "google.com") or "direct" when there
            -- is none. One counter row per distinct (date, source,
            -- content, route) combo, not a per-visit log — no time-of-
            -- day, no PII, no IP, nothing identifying a single visitor,
            -- just "this combo happened N times on this UTC date". Lets
            -- the admin Statistics tab show visits by source, by post
            -- (utm_content), which route a post drove traffic to, AND a
            -- same-day total.
            CREATE TABLE IF NOT EXISTS homepage_visits (
                visit_date   TEXT NOT NULL,
                utm_source   TEXT NOT NULL DEFAULT 'direct',
                utm_content  TEXT NOT NULL DEFAULT '(none)',
                route        TEXT NOT NULL DEFAULT '(none)',
                visit_count  INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (visit_date, utm_source, utm_content, route)
            );

            -- Dec 2026 (Gerry, after the key-leak cleanup + her own 30/day
            -- Cloud Console cap on GetPhotoMedia): a plain daily counter
            -- for the two real Google Places calls this backend makes
            -- (GetPhotoMedia, SearchText — confirmed the only two; see
            -- places._record_api_usage, called at each of the 4 actual
            -- requests.get/requests.post call sites in places.py). Lets
            -- the admin panel show "Google snimki dnes: X / 30" etc.
            -- without ever touching Google's own Billing API — this is
            -- GetWay's own, self-reported count of requests it sent, not
            -- a fetched bill (see admin_api_usage in main.py: it returns
            -- "approximate", not exact — the exact total stays on the
            -- Billing console link she's already added to the page).
            -- usage_date is UTC ('YYYY-MM-DD') to match every other date
            -- column in this file (e.g. homepage_visits.visit_date).
            CREATE TABLE IF NOT EXISTS api_usage_daily (
                usage_date  TEXT NOT NULL,
                metric      TEXT NOT NULL,  -- 'photo' (GetPhotoMedia) | 'search' (SearchText)
                count       INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (usage_date, metric)
            );

            -- Dec 21 2026 (Gerry's condition on the OpenAI transcript
            -- fallback: "брой разхода в admin таблото" — count the cost in
            -- the admin dashboard): a plain daily counter for every real
            -- gpt-transcribe call this backend makes (see
            -- extractor.transcribe_audio_openai, called only when TikTok's
            -- own ASR captions came back empty). Unlike api_usage_daily
            -- above (Google, pure call counts — cost is calculated from a
            -- free-tier cap), OpenAI has no free tier here, so the real $
            -- cost of each call is stored directly rather than derived.
            CREATE TABLE IF NOT EXISTS openai_transcription_usage_daily (
                usage_date       TEXT NOT NULL PRIMARY KEY,
                call_count       INTEGER NOT NULL DEFAULT 0,
                total_seconds    REAL NOT NULL DEFAULT 0.0,
                total_cost_usd   REAL NOT NULL DEFAULT 0.0
            );

            -- Tracks one-time DATA migrations (e.g. "clear this cache table
            -- once") that need a run-exactly-once guard — schema changes
            -- (new columns) instead use the PRAGMA table_info pattern below,
            -- which is naturally idempotent and doesn't need this table.
            CREATE TABLE IF NOT EXISTS _schema_migrations (
                name        TEXT PRIMARY KEY,
                applied_at  TEXT NOT NULL
            );
        """)

        # Migration: earlier versions of this table didn't store the hero
        # image or gallery photos, so cached/shared routes lost them on
        # reload even though a fresh generation had them. Add the columns
        # if they're missing (safe to run every startup).
        existing_cols = {row["name"] for row in conn.execute("PRAGMA table_info(itineraries)")}
        if "hero_photo_url" not in existing_cols:
            conn.execute("ALTER TABLE itineraries ADD COLUMN hero_photo_url TEXT DEFAULT ''")
        if "gallery_photo_urls_json" not in existing_cols:
            conn.execute("ALTER TABLE itineraries ADD COLUMN gallery_photo_urls_json TEXT DEFAULT '[]'")
        if "comments_json" not in existing_cols:
            conn.execute("ALTER TABLE itineraries ADD COLUMN comments_json TEXT DEFAULT '[]'")
        if "hero_attribution_json" not in existing_cols:
            conn.execute("ALTER TABLE itineraries ADD COLUMN hero_attribution_json TEXT DEFAULT NULL")
        if "gallery_attributions_json" not in existing_cols:
            conn.execute("ALTER TABLE itineraries ADD COLUMN gallery_attributions_json TEXT DEFAULT '[]'")
        if "status" not in existing_cols:
            # 'pending' | 'approved' | 'rejected'. Existing rows (generated
            # before the admin panel existed) default to 'approved' so they
            # keep working exactly as before — only newly-generated routes
            # start out pending review.
            conn.execute("ALTER TABLE itineraries ADD COLUMN status TEXT DEFAULT 'pending'")
            conn.execute("UPDATE itineraries SET status = 'approved' WHERE status IS NULL OR status = 'pending'")
        if "price_category" not in existing_cols:
            conn.execute("ALTER TABLE itineraries ADD COLUMN price_category TEXT DEFAULT ''")
        if "tags_json" not in existing_cols:
            conn.execute("ALTER TABLE itineraries ADD COLUMN tags_json TEXT DEFAULT '[]'")
        if "creator_handle" not in existing_cols:
            conn.execute("ALTER TABLE itineraries ADD COLUMN creator_handle TEXT DEFAULT ''")
        if "summary" not in existing_cols:
            conn.execute("ALTER TABLE itineraries ADD COLUMN summary TEXT DEFAULT ''")
        if "generation_cost_usd" not in existing_cols:
            conn.execute("ALTER TABLE itineraries ADD COLUMN generation_cost_usd REAL DEFAULT 0.0")
        if "view_count" not in existing_cols:
            conn.execute("ALTER TABLE itineraries ADD COLUMN view_count INTEGER DEFAULT 0")
        if "affiliate_click_count" not in existing_cols:
            conn.execute("ALTER TABLE itineraries ADD COLUMN affiliate_click_count INTEGER DEFAULT 0")
        if "hotel_banner_photo_url" not in existing_cols:
            conn.execute("ALTER TABLE itineraries ADD COLUMN hotel_banner_photo_url TEXT DEFAULT ''")
        if "car_rental_recommended" not in existing_cols:
            conn.execute("ALTER TABLE itineraries ADD COLUMN car_rental_recommended INTEGER DEFAULT 0")
        if "car_rental_note" not in existing_cols:
            conn.execute("ALTER TABLE itineraries ADD COLUMN car_rental_note TEXT DEFAULT ''")
        if "car_rental_photo_url" not in existing_cols:
            conn.execute("ALTER TABLE itineraries ADD COLUMN car_rental_photo_url TEXT DEFAULT ''")
        if "car_rental_attribution_json" not in existing_cols:
            conn.execute("ALTER TABLE itineraries ADD COLUMN car_rental_attribution_json TEXT DEFAULT NULL")
        if "qc_json" not in existing_cols:
            # AI Quality Check result (see quality_check.ai_quality_check):
            # {"score", "status", "issues", "suggestions", "cost_usd"}.
            # NULL until the check has run at least once for this route.
            # Purely informational for the admin panel — never affects
            # status (pending/approved/rejected), which stays a manual call.
            conn.execute("ALTER TABLE itineraries ADD COLUMN qc_json TEXT DEFAULT NULL")
        if "fun_fact" not in existing_cols:
            # RETIRED (task 8, Oct 2026) — see models.Itinerary.fun_fact.
            # Column kept only so old rows don't need a migration to drop
            # it; nothing writes to it anymore.
            conn.execute("ALTER TABLE itineraries ADD COLUMN fun_fact TEXT DEFAULT ''")
        if "travel_tips_json" not in existing_cols:
            # 3-5 short, practical, destination-specific tips — see
            # models.Itinerary.travel_tips. New routes get it from the same
            # Sonnet call; existing rows start empty and are backfilled by
            # main.py's startup task / POST /admin/backfill-travel-tips.
            conn.execute("ALTER TABLE itineraries ADD COLUMN travel_tips_json TEXT DEFAULT '[]'")
        if "fun_facts_json" not in existing_cols:
            # RETIRED (task 8, Oct 2026) — see models.Itinerary.fun_facts.
            # Column kept only so old rows don't need a migration to drop
            # it; nothing writes to it anymore.
            conn.execute("ALTER TABLE itineraries ADD COLUMN fun_facts_json TEXT DEFAULT '[]'")
        if "destination_country" not in existing_cols:
            # Task 13 (Nov 2026, visa-by-country) — see
            # models.Itinerary.destination_country/_code and
            # places.resolve_destination_country. Existing routes start
            # empty (same "nothing to show" default as every other
            # Places-sourced fact introduced after the fact) until
            # backfilled via POST /admin/backfill-destination-country.
            conn.execute("ALTER TABLE itineraries ADD COLUMN destination_country TEXT DEFAULT ''")
        if "destination_country_code" not in existing_cols:
            conn.execute("ALTER TABLE itineraries ADD COLUMN destination_country_code TEXT DEFAULT ''")
        if "pipeline_version" not in existing_cols:
            # Task 15 (Nov 2026, "Generate again") — see
            # models.Itinerary.pipeline_version. Existing routes start blank
            # (pipeline predates this field entirely, nothing to label them
            # with) until the next save/regenerate stamps a real value.
            conn.execute("ALTER TABLE itineraries ADD COLUMN pipeline_version TEXT DEFAULT ''")
        if "pending_regeneration_json" not in existing_cols:
            # Task 15 follow-up (Gerry's Nov 2026 feedback, point 3): holds a
            # freshly regenerated result for an APPROVED (live) route that is
            # waiting for Gerry's review — see save_pending_regeneration /
            # approve_pending_regeneration / discard_pending_regeneration
            # below. NULL means "nothing pending". Never touched by
            # save_itinerary or save_regenerated_itinerary themselves.
            conn.execute("ALTER TABLE itineraries ADD COLUMN pending_regeneration_json TEXT DEFAULT NULL")
        if "is_private" not in existing_cols:
            # Fix 4 (Dec 2026, Gerry's "private route" request): a private
            # route is reachable only via its own direct link (GET
            # /itinerary/{video_id} and GET /trip/{slug} never filter on
            # this — unchanged) but is excluded from the public library/
            # search (list_public_approved below) and, on the frontend,
            # gets a noindex meta tag. DEFAULT 0 here means every EXISTING
            # row (already-approved, already-live routes) stays exactly as
            # public as it is today after this migration runs — this
            # column only starts new Magic Box routes private, via the
            # explicit value save_itinerary() writes below, never via this
            # schema default. Independent of `status`: an admin can
            # approve a route (content is good) while it's still private
            # (not ready to show publicly) — both must hold for the route
            # to appear in the library/search.
            conn.execute("ALTER TABLE itineraries ADD COLUMN is_private INTEGER DEFAULT 0")
        if "creator_joined" not in existing_cols:
            # Phase 1 route-page redesign follow-up (Dec 2026, Gerry's
            # consent requirement): True only once the video's creator has
            # actually agreed to be credited as having made the guide
            # themselves — see models.py's Itinerary.creator_joined for
            # the full story and index.html's renderAiRoute for the
            # "Map guide by @handle" vs. "Built by GetWay from @handle's
            # video" wording this drives. DEFAULT 0 means every existing
            # route (nobody has agreed yet) keeps the "Built by GetWay"
            # wording until Gerry flips it per-route from the admin
            # panel — see set_creator_joined / POST
            # /admin/set-creator-joined below.
            conn.execute("ALTER TABLE itineraries ADD COLUMN creator_joined INTEGER DEFAULT 0")
        if "transcript_text" not in existing_cols:
            # Dec 23 2026 (Gerry, "AI Check comparing route to video"): the
            # raw creator-narration transcript used at generation time —
            # already fetched for free (TikTok ASR captions, or the OpenAI
            # fallback when TikTok withholds them; see main.py's /extract),
            # just never kept past that one request before now. Saved so a
            # LATER admin check (quality_check.ai_quality_check's
            # transcript_text param) can independently re-read it and catch
            # a place the original generation call noticed but didn't add
            # as a stop — re-reading the transcript itself, not trusting
            # that same call's own "what I dropped" list, since a place it
            # never recognized at all wouldn't be on that list either.
            # Existing rows start empty (nothing was kept for them) — only
            # a future "Generate again" backfills this for an old route.
            conn.execute("ALTER TABLE itineraries ADD COLUMN transcript_text TEXT DEFAULT ''")
        if "extra_source_urls_json" not in existing_cols:
            # Dec 24 2026 round 10 (Gerry: "Маршрут от няколко видеа" —
            # multi-video routes, merged via the admin's new "Add stops
            # from another video" picker). URLs of any OTHER same-creator
            # videos whose stops got merged into this route — see
            # models.py's Itinerary.extra_source_urls for why this is
            # public-facing (unlike the merged videos' transcripts,
            # appended to transcript_text below instead). Existing rows
            # start empty — every route is still single-video until an
            # admin explicitly merges a second one in.
            conn.execute("ALTER TABLE itineraries ADD COLUMN extra_source_urls_json TEXT DEFAULT '[]'")

        # Migration: stop_cache gained lat/lng (so a cache hit can restore
        # the stop's map pin, not just its photo — previously only a fresh
        # Places lookup ever set Stop.lat/lng) and task-8's Places facts
        # (place_type, address, area_label, opening_hours_weekly as JSON,
        # rating, user_rating_count, price_level) — see places.py's
        # _facts_from_place for where these come from. Existing rows start
        # empty/NULL and simply won't show facts until that stop's photo is
        # next (re)saved via upsert_stop_cache, which is harmless — the
        # frontend already treats an empty fact as "don't show this field".
        existing_stop_cache_cols = {row["name"] for row in conn.execute("PRAGMA table_info(stop_cache)")}
        if "lat" not in existing_stop_cache_cols:
            conn.execute("ALTER TABLE stop_cache ADD COLUMN lat REAL DEFAULT NULL")
        if "lng" not in existing_stop_cache_cols:
            conn.execute("ALTER TABLE stop_cache ADD COLUMN lng REAL DEFAULT NULL")
        if "place_type" not in existing_stop_cache_cols:
            conn.execute("ALTER TABLE stop_cache ADD COLUMN place_type TEXT DEFAULT ''")
        if "address" not in existing_stop_cache_cols:
            conn.execute("ALTER TABLE stop_cache ADD COLUMN address TEXT DEFAULT ''")
        if "area_label" not in existing_stop_cache_cols:
            conn.execute("ALTER TABLE stop_cache ADD COLUMN area_label TEXT DEFAULT ''")
        if "opening_hours_weekly_json" not in existing_stop_cache_cols:
            conn.execute("ALTER TABLE stop_cache ADD COLUMN opening_hours_weekly_json TEXT DEFAULT '[]'")
        if "rating" not in existing_stop_cache_cols:
            conn.execute("ALTER TABLE stop_cache ADD COLUMN rating REAL DEFAULT 0.0")
        if "user_rating_count" not in existing_stop_cache_cols:
            conn.execute("ALTER TABLE stop_cache ADD COLUMN user_rating_count INTEGER DEFAULT 0")
        if "price_level" not in existing_stop_cache_cols:
            conn.execute("ALTER TABLE stop_cache ADD COLUMN price_level TEXT DEFAULT ''")
        # Task 13 (Nov 2026): is_free — see places._is_free_by_type. NULL
        # (not 0) on existing rows, distinct from a freshly-computed False,
        # so upsert_stop_cache's COALESCE can tell "never classified" from
        # "classified, not free" and avoid clobbering a real False with a
        # stale/no-op upsert that didn't pass facts at all.
        if "is_free" not in existing_stop_cache_cols:
            conn.execute("ALTER TABLE stop_cache ADD COLUMN is_free INTEGER DEFAULT NULL")
        # Task 13 follow-up (Nov 2026, "three states" fix): is_likely_paid —
        # see places._is_likely_paid_by_type. Same NULL-vs-False reasoning
        # as is_free just above: NULL means "never classified", a real
        # False means "classified, no paid signal found" — upsert_stop_
        # cache's COALESCE needs to tell those apart the same way.
        if "is_likely_paid" not in existing_stop_cache_cols:
            conn.execute("ALTER TABLE stop_cache ADD COLUMN is_likely_paid INTEGER DEFAULT NULL")

        # Migration: creator_requests gained an optional free-text comment
        # (Gerry, Dec 29 2026, same day — "незадължително поле за коментар
        # ... Коментарът да се вижда в admin → Creator requests и в
        # имейла"). Existing rows (submitted before this existed) start
        # with '', which the admin tab/email both just render as nothing.
        existing_creator_request_cols = {row["name"] for row in conn.execute("PRAGMA table_info(creator_requests)")}
        if "comment" not in existing_creator_request_cols:
            conn.execute("ALTER TABLE creator_requests ADD COLUMN comment TEXT DEFAULT ''")

        # Migration: trip_candidates_cache gained an activity_types column
        # (Build Your Own Trip's "what kind of activities?" wizard step) —
        # default '' for rows saved before this existed, which correctly
        # represents "no activity filter" (the old attractions-only
        # behavior). See _trip_cache_key/_activity_types_cache_key below;
        # existing rows' cache_key was computed WITHOUT this segment, so
        # they simply won't be matched by a post-migration lookup and will
        # be re-saved under the new key format on next request — a one-time
        # cache-cold-start for previously-cached (city, budget) pairs, not
        # a correctness issue.
        existing_trip_candidates_cols = {row["name"] for row in conn.execute("PRAGMA table_info(trip_candidates_cache)")}
        if "activity_types" not in existing_trip_candidates_cols:
            conn.execute("ALTER TABLE trip_candidates_cache ADD COLUMN activity_types TEXT DEFAULT ''")

        # One-time migration: wipe trip_candidates_cache entirely. Rows
        # cached before TripCandidate.is_free's free-type logic was fixed
        # (Colosseum/monument-type places were wrongly marked free) and
        # before estimated_price existed at all are stale in a way that
        # silently masks both fixes — a cache HIT just returns the old
        # dicts as-is, so Pydantic fills estimated_price with its default
        # "" and it looks like the feature never worked, even though the
        # code is correct. Guarded by _schema_migrations so this runs
        # exactly once, not on every deploy — it's a one-time reset, not a
        # standing "always clear the cache" behavior.
        _CACHE_RESET_MIGRATION = "clear_trip_candidates_cache_for_estimated_price_and_free_type_fix"
        already_applied = conn.execute(
            "SELECT 1 FROM _schema_migrations WHERE name = ?", (_CACHE_RESET_MIGRATION,)
        ).fetchone()
        if not already_applied:
            cleared = conn.execute("DELETE FROM trip_candidates_cache").rowcount
            conn.execute(
                "INSERT INTO _schema_migrations (name, applied_at) VALUES (?, ?)",
                (_CACHE_RESET_MIGRATION, datetime.utcnow().isoformat()),
            )
            print(f"[DB] One-time migration: cleared {cleared} stale trip_candidates_cache row(s)")

        # Second one-time migration, same reasoning/pattern as above under a
        # NEW key so it runs again: is_free now comes from the AI curation
        # pass's own per-candidate judgment (previously only the blunt
        # Places-type heuristic), and category/section assignment for
        # activity-type-search results now reflects what the place actually
        # IS rather than which search found it. Rows cached before this
        # would keep showing the old, wrong is_free/category values on a
        # cache HIT.
        _CACHE_RESET_MIGRATION_2 = "clear_trip_candidates_cache_for_ai_is_free_and_content_based_category"
        already_applied_2 = conn.execute(
            "SELECT 1 FROM _schema_migrations WHERE name = ?", (_CACHE_RESET_MIGRATION_2,)
        ).fetchone()
        if not already_applied_2:
            cleared_2 = conn.execute("DELETE FROM trip_candidates_cache").rowcount
            conn.execute(
                "INSERT INTO _schema_migrations (name, applied_at) VALUES (?, ?)",
                (_CACHE_RESET_MIGRATION_2, datetime.utcnow().isoformat()),
            )
            print(f"[DB] One-time migration: cleared {cleared_2} stale trip_candidates_cache row(s) (is_free/category fix)")

        # Third one-time migration, same reasoning/pattern as above: rows
        # cached before curate_candidates started dropping Places results
        # with no `location` field can still contain a coordinate-less
        # candidate (confirmed live — a saved Norway trip had a whole day
        # with zero mappable stops because of exactly this). A cache HIT on
        # one of those stale rows would keep serving the bad candidate
        # after the fix, since the fix only runs on a fresh Places search.
        _CACHE_RESET_MIGRATION_3 = "clear_trip_candidates_cache_for_dropped_no_location_candidates"
        already_applied_3 = conn.execute(
            "SELECT 1 FROM _schema_migrations WHERE name = ?", (_CACHE_RESET_MIGRATION_3,)
        ).fetchone()
        if not already_applied_3:
            cleared_3 = conn.execute("DELETE FROM trip_candidates_cache").rowcount
            conn.execute(
                "INSERT INTO _schema_migrations (name, applied_at) VALUES (?, ?)",
                (_CACHE_RESET_MIGRATION_3, datetime.utcnow().isoformat()),
            )
            print(f"[DB] One-time migration: cleared {cleared_3} stale trip_candidates_cache row(s) (no-location candidate fix)")

        # Fourth one-time migration: month_destinations_cache rows saved by
        # the old per-month-independent generator are stale in a way a
        # cache HIT would keep serving forever (its 180-day TTL) — that
        # generator had no visibility across months, so it kept reaching
        # for the same "safe" destinations repeatedly (confirmed live:
        # Kenya/Tanzania in 3 of 5 months checked, Iceland in 3 of 5) and
        # only produced 5 destinations with no photo_url at all. Clearing
        # it lets every month regenerate under generate_month_calendar,
        # which sees all 12 months at once and can actually spread variety.
        _CACHE_RESET_MIGRATION_4 = "clear_month_destinations_cache_for_calendar_rewrite"
        already_applied_4 = conn.execute(
            "SELECT 1 FROM _schema_migrations WHERE name = ?", (_CACHE_RESET_MIGRATION_4,)
        ).fetchone()
        if not already_applied_4:
            cleared_4 = conn.execute("DELETE FROM month_destinations_cache").rowcount
            conn.execute(
                "INSERT INTO _schema_migrations (name, applied_at) VALUES (?, ?)",
                (_CACHE_RESET_MIGRATION_4, datetime.utcnow().isoformat()),
            )
            print(f"[DB] One-time migration: cleared {cleared_4} stale month_destinations_cache row(s) (calendar rewrite)")

        # Fifth one-time migration: the first calendar prompt (migration 4,
        # above) still let the same destination repeat under different
        # name spellings — confirmed live: "Kenya/Tanzania" or "Kenya"
        # showed up in 3 of 5 months sampled straight after that rewrite.
        # The prompt now hard-caps every destination to ONE appearance in
        # the whole calendar, so these rows need clearing again to pick up
        # the stricter rule.
        _CACHE_RESET_MIGRATION_5 = "clear_month_destinations_cache_for_hard_one_appearance_cap"
        already_applied_5 = conn.execute(
            "SELECT 1 FROM _schema_migrations WHERE name = ?", (_CACHE_RESET_MIGRATION_5,)
        ).fetchone()
        if not already_applied_5:
            cleared_5 = conn.execute("DELETE FROM month_destinations_cache").rowcount
            conn.execute(
                "INSERT INTO _schema_migrations (name, applied_at) VALUES (?, ?)",
                (_CACHE_RESET_MIGRATION_5, datetime.utcnow().isoformat()),
            )
            print(f"[DB] One-time migration: cleared {cleared_5} stale month_destinations_cache row(s) (one-appearance cap)")

        # Sixth one-time migration: even after the hard one-appearance-cap
        # prompt (migration 5), live data still showed disguised repeats —
        # the same country reused across several months under a different
        # specific park/city name each time (East-Africa safaris in 4
        # different months, India in 4 different months). The generator
        # now catches this deterministically in Python
        # (ai_analyzer._destination_root_tokens) rather than trusting the
        # model's self-audit alone, so these rows need clearing again.
        _CACHE_RESET_MIGRATION_6 = "clear_month_destinations_cache_for_root_token_dedup"
        already_applied_6 = conn.execute(
            "SELECT 1 FROM _schema_migrations WHERE name = ?", (_CACHE_RESET_MIGRATION_6,)
        ).fetchone()
        if not already_applied_6:
            cleared_6 = conn.execute("DELETE FROM month_destinations_cache").rowcount
            conn.execute(
                "INSERT INTO _schema_migrations (name, applied_at) VALUES (?, ?)",
                (_CACHE_RESET_MIGRATION_6, datetime.utcnow().isoformat()),
            )
            print(f"[DB] One-time migration: cleared {cleared_6} stale month_destinations_cache row(s) (root-token dedup)")

        # Seventh one-time migration: the root-token dedup pass added in
        # migration 6 had a bug in its own safety net — it topped up a
        # short month from that month's OWN rejected candidates, which
        # had already been rejected for conflicting with an earlier
        # month, silently re-adding the exact repeats it existed to
        # remove (confirmed live: Maldives came back in 3 months). Fixed
        # by asking for a wider 12-per-month raw pool and only falling
        # back to a repeat when a month has fewer than 3 unique
        # survivors — these rows need clearing again to pick it up.
        _CACHE_RESET_MIGRATION_7 = "clear_month_destinations_cache_for_dedup_safety_net_fix"
        already_applied_7 = conn.execute(
            "SELECT 1 FROM _schema_migrations WHERE name = ?", (_CACHE_RESET_MIGRATION_7,)
        ).fetchone()
        if not already_applied_7:
            cleared_7 = conn.execute("DELETE FROM month_destinations_cache").rowcount
            conn.execute(
                "INSERT INTO _schema_migrations (name, applied_at) VALUES (?, ?)",
                (_CACHE_RESET_MIGRATION_7, datetime.utcnow().isoformat()),
            )
            print(f"[DB] One-time migration: cleared {cleared_7} stale month_destinations_cache row(s) (dedup safety-net fix)")

        # Eighth one-time migration: destination_gallery_cache rows saved
        # as an empty gallery ("[]") before places._get_destination_gallery_unsplash
        # gained a Google Places fallback are stuck serving that empty
        # result until their short 0.25-day TTL naturally expires —
        # confirmed live: a route just built for a destination whose
        # gallery had failed earlier the same session kept coming back
        # completely photo-less even after the fallback code was deployed,
        # because the cache HIT returned before the new fallback logic
        # ever ran. Clearing only the EMPTY rows (not real cached
        # galleries) lets every one of them retry immediately.
        _CACHE_RESET_MIGRATION_8 = "clear_empty_destination_gallery_cache_for_places_fallback"
        already_applied_8 = conn.execute(
            "SELECT 1 FROM _schema_migrations WHERE name = ?", (_CACHE_RESET_MIGRATION_8,)
        ).fetchone()
        if not already_applied_8:
            cleared_8 = conn.execute(
                "DELETE FROM destination_gallery_cache WHERE gallery_json = '[]'"
            ).rowcount
            conn.execute(
                "INSERT INTO _schema_migrations (name, applied_at) VALUES (?, ?)",
                (_CACHE_RESET_MIGRATION_8, datetime.utcnow().isoformat()),
            )
            print(f"[DB] One-time migration: cleared {cleared_8} empty destination_gallery_cache row(s) (Places fallback fix)")

        # Ninth one-time migration: wipe trip_candidates_cache entirely.
        # During a Google Places outage (confirmed live 2026-10-08: every
        # Text Search returned nothing, for every city — Paris and
        # Edinburgh alike), the then-current code cached whatever came
        # back, so any (city, budget, activity_types) combination searched
        # during the window is pinned to an empty candidate list for the
        # full 30-day TTL. A cache HIT on one of those returns [] before
        # any Places call happens, so those destinations stay permanently
        # attraction-less even once Places is healthy again — confirmed
        # live for Edinburgh/mid/history. get_trip_candidates now refuses
        # to cache an empty result at all, which stops new rows like this
        # appearing, but it cannot clean up the ones already written.
        #
        # Unscoped rather than `WHERE candidates_json = '[]'` (the narrower
        # shape migration 8 uses for galleries) by explicit choice: the
        # outage was global, so there is no reason to believe only the
        # empty-looking rows are affected, and a dropped good row just
        # costs one re-search on next request.
        _CACHE_RESET_MIGRATION_9 = "clear_trip_candidates_cache_for_places_outage_empty_results"
        already_applied_9 = conn.execute(
            "SELECT 1 FROM _schema_migrations WHERE name = ?", (_CACHE_RESET_MIGRATION_9,)
        ).fetchone()
        if not already_applied_9:
            cleared_9 = conn.execute("DELETE FROM trip_candidates_cache").rowcount
            conn.execute(
                "INSERT INTO _schema_migrations (name, applied_at) VALUES (?, ?)",
                (_CACHE_RESET_MIGRATION_9, datetime.utcnow().isoformat()),
            )
            print(f"[DB] One-time migration: cleared {cleared_9} trip_candidates_cache row(s) (Places outage empty-result fix)")

        # Tenth one-time migration: _REGION_CALENDAR_SYSTEM_TEMPLATE had no
        # rule against inventing holidays/events or misattributing a real
        # one's month — confirmed live in October's cached results: Tet
        # (Vietnam's Lunar New Year, actually late Jan/Feb) attributed to
        # Vietnam in October, and a Vendimia grape-harvest festival
        # attributed to Germany. The prompt now has an explicit factual-
        # accuracy section (no invented events, correct month required,
        # fall back to a plain seasonal reason when unsure) — these rows
        # need clearing again so the next request regenerates under it.
        _CACHE_RESET_MIGRATION_10 = "clear_month_destinations_cache_for_factual_accuracy_fix"
        already_applied_10 = conn.execute(
            "SELECT 1 FROM _schema_migrations WHERE name = ?", (_CACHE_RESET_MIGRATION_10,)
        ).fetchone()
        if not already_applied_10:
            cleared_10 = conn.execute("DELETE FROM month_destinations_cache").rowcount
            conn.execute(
                "INSERT INTO _schema_migrations (name, applied_at) VALUES (?, ?)",
                (_CACHE_RESET_MIGRATION_10, datetime.utcnow().isoformat()),
            )
            print(f"[DB] One-time migration: cleared {cleared_10} stale month_destinations_cache row(s) (factual-accuracy fix)")

        # Eleventh one-time migration: migration 10's "name it if you're
        # confident and double-check the month" rule still let real errors
        # through — a spot-check found FESPACO (Burkina Faso) attached to
        # April instead of its real late-Feb/early-March dates, and a
        # Serengeti wildebeest-calving reason attached to April, weeks
        # after the real Jan-March peak. The prompt's rule is now
        # categorical (no named event at all, ever, for any destination —
        # see ai_analyzer._REGION_CALENDAR_SYSTEM_TEMPLATE's FACTUAL
        # ACCURACY section) rather than confidence-based. These rows need
        # clearing again so the next request regenerates under it.
        _CACHE_RESET_MIGRATION_11 = "clear_month_destinations_cache_for_no_named_events_rule"
        already_applied_11 = conn.execute(
            "SELECT 1 FROM _schema_migrations WHERE name = ?", (_CACHE_RESET_MIGRATION_11,)
        ).fetchone()
        if not already_applied_11:
            cleared_11 = conn.execute("DELETE FROM month_destinations_cache").rowcount
            conn.execute(
                "INSERT INTO _schema_migrations (name, applied_at) VALUES (?, ?)",
                (_CACHE_RESET_MIGRATION_11, datetime.utcnow().isoformat()),
            )
            print(f"[DB] One-time migration: cleared {cleared_11} stale month_destinations_cache row(s) (no-named-events rule)")

        # Fifth month_destinations_cache reset (Nov 2026, v10 — Gerry's
        # final decision for this feature): "v9"'s categorical ban on
        # named events still left natural phenomena to the model's own
        # judgment, and that's where the next confirmed error showed up
        # (a Pretoria jacaranda-bloom reason placed in June, the real
        # Southern Hemisphere winter, when the actual bloom is Oct-Nov).
        # Natural phenomena are now banned outright and named events may
        # only come from ai_analyzer._VERIFIED_EVENTS_LIST, a short
        # hand-verified list, in one of its listed months (see
        # _REGION_CALENDAR_SYSTEM_TEMPLATE). These rows also predate the
        # TTL going from 180 days to effectively permanent and the
        # switch to manual-only regeneration (main.py's
        # /admin/regenerate-month-calendar) — clearing them ensures the
        # one generation that gets manually verified under v10 is a
        # clean one, not a mix of stale v9 rows that happened not to
        # have expired yet.
        _CACHE_RESET_MIGRATION_12 = "clear_month_destinations_cache_for_verified_events_whitelist"
        already_applied_12 = conn.execute(
            "SELECT 1 FROM _schema_migrations WHERE name = ?", (_CACHE_RESET_MIGRATION_12,)
        ).fetchone()
        if not already_applied_12:
            cleared_12 = conn.execute("DELETE FROM month_destinations_cache").rowcount
            conn.execute(
                "INSERT INTO _schema_migrations (name, applied_at) VALUES (?, ?)",
                (_CACHE_RESET_MIGRATION_12, datetime.utcnow().isoformat()),
            )
            print(f"[DB] One-time migration: cleared {cleared_12} stale month_destinations_cache row(s) (verified-events whitelist, v10)")

        # Sixth month_destinations_cache reset (Nov 2026, v11 — a full
        # audit of the actual v10 generation, not a spot-check, found the
        # "trust the prompt" approach failing at real scale: 51 of 595
        # entries named a banned natural phenomenon anyway, several named
        # a whitelisted event in the wrong month (Gion Matsuri in June,
        # Obon in July), two invented events not on the list at all, and
        # ~15 put an event's own name in the destination field instead of
        # a real place. v11 moves all of this validation into CODE (see
        # ai_analyzer._BANNED_PHENOMENON_RE, _VERIFIED_EVENTS, and
        # places.destination_is_real_place) rather than trusting the
        # prompt alone — these rows predate that and need to go so the
        # next generation (meant to be the final, fully-verified one) is
        # clean from the start.
        _CACHE_RESET_MIGRATION_13 = "clear_month_destinations_cache_for_code_level_validation"
        already_applied_13 = conn.execute(
            "SELECT 1 FROM _schema_migrations WHERE name = ?", (_CACHE_RESET_MIGRATION_13,)
        ).fetchone()
        if not already_applied_13:
            cleared_13 = conn.execute("DELETE FROM month_destinations_cache").rowcount
            conn.execute(
                "INSERT INTO _schema_migrations (name, applied_at) VALUES (?, ?)",
                (_CACHE_RESET_MIGRATION_13, datetime.utcnow().isoformat()),
            )
            print(f"[DB] One-time migration: cleared {cleared_13} stale month_destinations_cache row(s) (code-level validation, v11)")

        # NOTE: a v13 migration that would have wiped month_destinations_cache
        # again (for the Kyoto/April + Uganda/April seasonal-accuracy bug —
        # see ai_analyzer._SEASONAL_CONTRADICTION_RULES) was written here and
        # then explicitly reverted per Gerry (2026-11-29): the v11 data is
        # hand-verified and must stay locked, full stop — no more wipes. The
        # two known-wrong entries are hand-patched in place instead, same
        # surgical approach as /admin/patch-v11-month-cache — see
        # main.py's /admin/patch-v13-seasonal-accuracy. The code-level check
        # itself (ai_analyzer._violates_seasonal_facts) stays wired into
        # generate_month_calendar so it still protects any FUTURE
        # regeneration — it just no longer has a cache-clearing migration
        # attached to it.

        # Migration 14 (Dec 2026, key-leak fix — Gerry confirmed live: a
        # route's raw Google photo URL, with the API key visible in it, key
        # ending "...6E2M", was loading directly in a visitor's browser).
        # places._build_photo_url/_cache_photo_to_volume no longer ever
        # return/store that raw URL (see places.py), but trip_candidates_cache
        # and trip_hotel_cache rows written BEFORE that fix can still hold
        # one baked into their JSON blob. Unlike itinerary stops or
        # stop_cache (which the prepared, not-yet-run extended backfill
        # re-resolves via Places — see /admin/backfill-stop-photos), these
        # two tables are pure TTL caches of a search the frontend can always
        # re-issue for free next time it's needed (candidates: re-curated
        # from a fresh Text Search; hotel: re-picked from a fresh Nearby
        # Search) — so the safe, zero-Google-cost fix is just to delete the
        # poisoned rows outright, same precedent as migration 9 above (which
        # already did a full, unconditional wipe of trip_candidates_cache
        # for an unrelated Places-outage reason).
        _CACHE_RESET_MIGRATION_14 = "clear_google_photo_urls_from_trip_caches_key_leak_fix"
        already_applied_14 = conn.execute(
            "SELECT 1 FROM _schema_migrations WHERE name = ?", (_CACHE_RESET_MIGRATION_14,)
        ).fetchone()
        if not already_applied_14:
            cleared_candidates_14 = conn.execute(
                "DELETE FROM trip_candidates_cache WHERE candidates_json LIKE '%places.googleapis.com%'"
            ).rowcount
            cleared_hotels_14 = conn.execute(
                "DELETE FROM trip_hotel_cache WHERE hotel_json LIKE '%places.googleapis.com%'"
            ).rowcount
            conn.execute(
                "INSERT INTO _schema_migrations (name, applied_at) VALUES (?, ?)",
                (_CACHE_RESET_MIGRATION_14, datetime.utcnow().isoformat()),
            )
            print(f"[DB] One-time migration: cleared {cleared_candidates_14} trip_candidates_cache + "
                  f"{cleared_hotels_14} trip_hotel_cache row(s) containing a raw Google photo URL (key-leak fix, v14)")

        # Migration 15 (Dec 2026, key-leak fix round 2 — Gerry, after
        # running the extended POST /admin/backfill-stop-photos with
        # all_statuses=true): that backfill re-resolved most stops, but
        # left two gaps, both confirmed live via GET
        # /admin/google-photo-leak-counts:
        #   - stop_cache: the backfill only overwrites a stop_cache row on
        #     a SUCCESSFUL re-resolution (see admin_backfill_stop_photos in
        #     main.py — database.upsert_stop_cache is called only inside
        #     the `if photo_url:` branch), so any row it never touched
        #     stays poisoned. 38 such rows confirmed.
        #   - itineraries.days_json: a stop whose re-resolution found no
        #     Places match (`elif is_google_url: unmatched.append(...)`)
        #     keeps its OLD raw photo_url untouched. 2 such stops across 2
        #     routes confirmed.
        # Gerry's fix, zero Google Places calls either way (safe even
        # while Places billing is suspended):
        #   - stop_cache: delete the 38 poisoned rows outright — the next
        #     route that needs that exact city+stop name just re-resolves
        #     fresh at generation time (one small, ordinary Places call
        #     then, not a bulk backfill), same precedent as migration 14.
        #   - itineraries: blank photo_url ("") directly in days_json for
        #     the 2 still-leaking stops — identical in effect to a stop
        #     whose photo was never found, so the frontend's existing
        #     imgFallback (index.html) already shows the gradient
        #     placeholder for it with no new frontend code.
        _CACHE_RESET_MIGRATION_15 = "clear_stop_cache_and_blank_remaining_stop_photo_leaks_round2"
        already_applied_15 = conn.execute(
            "SELECT 1 FROM _schema_migrations WHERE name = ?", (_CACHE_RESET_MIGRATION_15,)
        ).fetchone()
        if not already_applied_15:
            cleared_stop_cache_15 = conn.execute(
                "DELETE FROM stop_cache WHERE photo_url LIKE '%places.googleapis.com%'"
            ).rowcount

            leak_rows_15 = conn.execute(
                "SELECT video_id, days_json FROM itineraries WHERE days_json LIKE '%places.googleapis.com%'"
            ).fetchall()
            stops_blanked_15 = 0
            routes_touched_15 = 0
            for leak_row in leak_rows_15:
                days = json.loads(leak_row["days_json"])
                route_changed_15 = False
                for day in days:
                    for stop in day.get("stops", []):
                        if "places.googleapis.com" in (stop.get("photo_url") or ""):
                            stop["photo_url"] = ""
                            stops_blanked_15 += 1
                            route_changed_15 = True
                if route_changed_15:
                    conn.execute(
                        "UPDATE itineraries SET days_json = ? WHERE video_id = ?",
                        (json.dumps(days), leak_row["video_id"]),
                    )
                    routes_touched_15 += 1

            conn.execute(
                "INSERT INTO _schema_migrations (name, applied_at) VALUES (?, ?)",
                (_CACHE_RESET_MIGRATION_15, datetime.utcnow().isoformat()),
            )
            print(f"[DB] One-time migration: deleted {cleared_stop_cache_15} stale stop_cache row(s) and "
                  f"blanked {stops_blanked_15} stop photo(s) across {routes_touched_15} route(s) still "
                  f"leaking the old Google Places key (key-leak fix round 2, v15)")

        # Migration 16 (Dec 2026, Gerry's Build Your Own Trip live test):
        # three real backend fixes shipped the same day this ran (the
        # restaurant budget-fallback, hotel review-count weighting, and
        # the destination-country filter for attraction/food search) all
        # only take effect on a CACHE MISS — trip_candidates_cache and
        # trip_hotel_cache both have a 30-day TTL (_TRIP_CACHE_TTL_DAYS),
        # so any (city, budget, activity_types) combination already cached
        # from before this deploy would keep silently serving the OLD,
        # pre-fix results for up to a month, masking every one of these
        # fixes for exactly the destinations Gerry just tested (Rome,
        # China). Both tables are exclusively Build Your Own Trip's own
        # cache (never read by the video-extraction pipeline — unlike
        # stop_cache/itineraries, deliberately left untouched here), so
        # wiping them entirely is zero-cost (no Google/Claude call) and
        # safe: the next visitor for any given combination just pays the
        # same one-time real search this already always does on a fresh
        # destination.
        _CACHE_RESET_MIGRATION_16 = "clear_trip_candidates_and_hotel_cache_for_dec18_byot_fixes"
        already_applied_16 = conn.execute(
            "SELECT 1 FROM _schema_migrations WHERE name = ?", (_CACHE_RESET_MIGRATION_16,)
        ).fetchone()
        if not already_applied_16:
            cleared_candidates_16 = conn.execute("DELETE FROM trip_candidates_cache").rowcount
            cleared_hotels_16 = conn.execute("DELETE FROM trip_hotel_cache").rowcount
            conn.execute(
                "INSERT INTO _schema_migrations (name, applied_at) VALUES (?, ?)",
                (_CACHE_RESET_MIGRATION_16, datetime.utcnow().isoformat()),
            )
            print(f"[DB] One-time migration: cleared {cleared_candidates_16} trip_candidates_cache row(s) and "
                  f"{cleared_hotels_16} trip_hotel_cache row(s) (Dec 18 Build Your Own Trip fixes, v16)")

        # Migration (Nov 2026, decision 1 follow-up): homepage_visits
        # launched minutes earlier without a date dimension, so "total
        # visits today" wasn't answerable, and without a referrer-domain/
        # "direct" fallback, so a plain (no-UTM) visit wrote nothing at
        # all. Added visit_date to the primary key. That table had at
        # most a handful of diagnostic-test rows at this point (no real
        # campaign traffic yet) — nothing worth preserving, so this just
        # drops and recreates it with the new shape instead of migrating
        # data in place.
        existing_hv_cols = {row["name"] for row in conn.execute("PRAGMA table_info(homepage_visits)")}
        if existing_hv_cols and "visit_date" not in existing_hv_cols:
            conn.execute("DROP TABLE homepage_visits")
            conn.execute("""
                CREATE TABLE homepage_visits (
                    visit_date   TEXT NOT NULL,
                    utm_source   TEXT NOT NULL DEFAULT 'direct',
                    utm_content  TEXT NOT NULL DEFAULT '(none)',
                    route        TEXT NOT NULL DEFAULT '(none)',
                    visit_count  INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (visit_date, utm_source, utm_content, route)
                )
            """)
            print("[DB] One-time migration: recreated homepage_visits with visit_date (no prior rows worth keeping)")

        # Seed the singleton site_settings row once, with the hero slides
        # that were previously hardcoded in index.html — so nothing changes
        # visually on the homepage until an admin actually edits them.
        row = conn.execute("SELECT id FROM site_settings WHERE id = 1").fetchone()
        if row is None:
            default_hero_slides = json.dumps([
                "https://images.unsplash.com/photo-1476514525535-07fb3b4ae5f1?w=2000&auto=format&fit=crop",
                "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=2000&auto=format&fit=crop",
                "https://images.unsplash.com/photo-1488085061387-422e29b40080?w=2000&auto=format&fit=crop",
            ])
            conn.execute(
                "INSERT INTO site_settings (id, hero_slides_json, featured_route_ids_json) VALUES (1, ?, '[]')",
                (default_hero_slides,),
            )

    print(f"[DB] Initialised at {DB_PATH}")


# ── Itinerary cache ───────────────────────────────────────────────────────────

def get_itinerary(video_id: str) -> Itinerary | None:
    """Returns a cached Itinerary or None if not found."""
    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM itineraries WHERE video_id = ?", (video_id,)
        ).fetchone()
    if not row:
        return None
    days = json.loads(row["days_json"])
    gallery_urls = json.loads(row["gallery_photo_urls_json"] or "[]")
    comments = json.loads(row["comments_json"] or "[]")
    hero_attribution = json.loads(row["hero_attribution_json"]) if row["hero_attribution_json"] else None
    gallery_attributions = json.loads(row["gallery_attributions_json"] or "[]")
    car_rental_attribution = json.loads(row["car_rental_attribution_json"]) if row["car_rental_attribution_json"] else None
    return Itinerary(
        destination=row["destination"],
        duration=row["duration"],
        days=days,
        source_url=row["url"] or "",
        extra_source_urls=json.loads(row["extra_source_urls_json"] or "[]"),
        summary=row["summary"] or "",
        creator_handle=row["creator_handle"] or "",
        price_category=row["price_category"] or "",
        generation_cost_usd=row["generation_cost_usd"] or 0.0,
        hotel_banner_photo_url=row["hotel_banner_photo_url"] or "",
        car_rental_recommended=bool(row["car_rental_recommended"]),
        car_rental_note=row["car_rental_note"] or "",
        car_rental_photo_url=row["car_rental_photo_url"] or "",
        car_rental_attribution=car_rental_attribution,
        view_count=row["view_count"] or 0,
        affiliate_click_count=row["affiliate_click_count"] or 0,
        hero_photo_url=row["hero_photo_url"] or "",
        hero_attribution=hero_attribution,
        gallery_photo_urls=gallery_urls,
        gallery_attributions=gallery_attributions,
        comments=comments,
        fun_fact=row["fun_fact"] or "",
        fun_facts=json.loads(row["fun_facts_json"] or "[]"),
        travel_tips=json.loads(row["travel_tips_json"] or "[]"),
        destination_country=row["destination_country"] or "",
        destination_country_code=row["destination_country_code"] or "",
        pipeline_version=row["pipeline_version"] or "",
        is_private=bool(row["is_private"]),
        creator_joined=bool(row["creator_joined"]),
    )


def _attr_to_dict(attr) -> dict | None:
    """
    Normalizes an attribution value to a plain dict for JSON storage.
    Accepts either an UnsplashAttribution instance (has .model_dump()) or
    an already-plain dict (places.py sets it directly as a dict, which
    doesn't have .model_dump()) — calling .model_dump() unconditionally
    crashed on the latter.
    """
    if attr is None:
        return None
    return attr.model_dump() if hasattr(attr, "model_dump") else dict(attr)


def find_routes_with_null_gallery_attributions() -> list[dict]:
    """
    Diagnostic (Nov 2026 gallery_attributions type-fix — see models.py's
    Itinerary.gallery_attributions comment for the full story): scans
    every route, across ALL statuses, for a `null` entry in
    gallery_attributions_json. A null entry is legitimate — it means that
    one gallery photo came from the Google Places fallback in
    places._get_destination_gallery_unsplash and has no Unsplash
    attribution to show — but it used to crash Itinerary(...) construction
    before the field was widened to list[Optional[UnsplashAttribution]].
    Read-only, no side effects — just reports which routes have at least
    one, so they can be spot-checked live now that the fix is deployed.
    """
    with _conn() as conn:
        rows = conn.execute(
            "SELECT video_id, status, destination, gallery_attributions_json FROM itineraries"
        ).fetchall()
    results = []
    for row in rows:
        try:
            attrs = json.loads(row["gallery_attributions_json"] or "[]")
        except (json.JSONDecodeError, TypeError):
            continue
        null_count = sum(1 for a in attrs if a is None)
        if null_count:
            results.append({
                "video_id": row["video_id"],
                "status": row["status"],
                "destination": row["destination"],
                "null_count": null_count,
                "gallery_size": len(attrs),
            })
    return results


def save_itinerary(video_id: str, url: str, itinerary: Itinerary, pipeline_version: str = "") -> None:
    """
    Saves a freshly extracted itinerary to the cache — for a brand-new
    video_id only (POST /extract on a cache miss). Deliberately still an
    INSERT OR REPLACE: there's no prior row's status/price_category/tags/
    creator_handle/view_count/affiliate_click_count to protect yet, since
    this video_id has never been saved before. A REGENERATE of an EXISTING
    route must go through save_regenerated_itinerary instead — see that
    function's docstring for why INSERT OR REPLACE is unsafe there.
    """
    with _conn() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO itineraries
               (video_id, url, destination, duration, days_json, created_at,
                hero_photo_url, gallery_photo_urls_json, comments_json,
                hero_attribution_json, gallery_attributions_json, summary,
                generation_cost_usd, car_rental_recommended, car_rental_note,
                car_rental_photo_url, car_rental_attribution_json,
                fun_fact, travel_tips_json, fun_facts_json,
                destination_country, destination_country_code, pipeline_version,
                is_private)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                video_id,
                url,
                itinerary.destination,
                itinerary.duration,
                json.dumps([d.model_dump() for d in itinerary.days]),
                datetime.utcnow().isoformat(),
                itinerary.hero_photo_url,
                json.dumps(itinerary.gallery_photo_urls),
                json.dumps([c.model_dump() for c in itinerary.comments]),
                json.dumps(_attr_to_dict(itinerary.hero_attribution)),
                json.dumps([_attr_to_dict(a) for a in itinerary.gallery_attributions]),
                itinerary.summary,
                itinerary.generation_cost_usd,
                int(itinerary.car_rental_recommended),
                itinerary.car_rental_note,
                itinerary.car_rental_photo_url,
                json.dumps(_attr_to_dict(itinerary.car_rental_attribution)),
                itinerary.fun_fact,
                json.dumps(itinerary.travel_tips),
                json.dumps(itinerary.fun_facts),
                itinerary.destination_country,
                itinerary.destination_country_code,
                pipeline_version,
                # Fix 4 (Dec 2026): every brand-new Magic Box route starts
                # PRIVATE (1) — Gerry's explicit default — regardless of
                # the column's own schema DEFAULT 0 above (that default is
                # only for existing rows the migration touches). She
                # switches a route public herself via
                # set_route_privacy/POST /admin/make-public.
                1,
            ),
        )
    print(f"[DB] Saved itinerary for {video_id} ({itinerary.destination}) — private by default")


def save_regenerated_itinerary(video_id: str, itinerary: Itinerary, pipeline_version: str = "") -> bool:
    """
    "Generate again" (Task 15, Nov 2026) — overwrites an EXISTING route's
    content with a freshly re-run pipeline's output, the same way
    update_itinerary_content() does for the admin inline editor: an
    UPDATE naming only the content columns, never INSERT OR REPLACE.

    INSERT OR REPLACE deletes the whole row and reinserts it, so any
    column not in that call's VALUES list silently resets to its schema
    DEFAULT. save_itinerary()'s column list has never included status,
    price_category, tags_json, creator_handle, view_count,
    affiliate_click_count, or added_by — harmless there because a
    brand-new video_id has no prior row to lose. Reusing save_itinerary
    for a regenerate of an ALREADY-APPROVED, admin-curated route would
    silently flip status back to 'pending' (unpublishing it), and wipe
    its view/click stats and Gerry's hand-picked price_category/tags/
    creator_handle — all without a single error or log line.

    Also leaves url/created_at untouched — created_at drives the
    homepage/routes "ORDER BY created_at DESC", so a content refresh
    shouldn't silently jump a route back to the top of "newest" as a
    side effect; url doesn't change because this is still the same
    source video.

    Returns False if video_id doesn't exist.
    """
    with _conn() as conn:
        cur = conn.execute(
            """UPDATE itineraries
               SET destination = ?, duration = ?, days_json = ?,
                   hero_photo_url = ?, gallery_photo_urls_json = ?,
                   comments_json = ?, hero_attribution_json = ?,
                   gallery_attributions_json = ?, summary = ?,
                   generation_cost_usd = ?, car_rental_recommended = ?,
                   car_rental_note = ?, car_rental_photo_url = ?,
                   car_rental_attribution_json = ?, fun_fact = ?,
                   travel_tips_json = ?, fun_facts_json = ?,
                   destination_country = ?, destination_country_code = ?,
                   pipeline_version = ?, extra_source_urls_json = ?
               WHERE video_id = ?""",
            (
                itinerary.destination,
                itinerary.duration,
                json.dumps([d.model_dump() for d in itinerary.days]),
                itinerary.hero_photo_url,
                json.dumps(itinerary.gallery_photo_urls),
                json.dumps([c.model_dump() for c in itinerary.comments]),
                json.dumps(_attr_to_dict(itinerary.hero_attribution)),
                json.dumps([_attr_to_dict(a) for a in itinerary.gallery_attributions]),
                itinerary.summary,
                itinerary.generation_cost_usd,
                int(itinerary.car_rental_recommended),
                itinerary.car_rental_note,
                itinerary.car_rental_photo_url,
                json.dumps(_attr_to_dict(itinerary.car_rental_attribution)),
                itinerary.fun_fact,
                json.dumps(itinerary.travel_tips),
                json.dumps(itinerary.fun_facts),
                itinerary.destination_country,
                itinerary.destination_country_code,
                pipeline_version,
                # Dec 24 2026 round 10: "Generate again" re-runs the
                # pipeline on the ORIGINAL single source video only — any
                # second video previously merged in via "Add stops from
                # another video" has no part in this fresh result, so its
                # URL (and the byline's "videos" plural it drove) must not
                # survive a regenerate. transcript_text is deliberately
                # NOT reset here (handled by this function's caller — see
                # _finish_regeneration — which already manages that column).
                "[]",
                video_id,
            ),
        )
    if cur.rowcount > 0:
        print(f"[DB] Regenerated itinerary for {video_id} ({itinerary.destination}) — "
              f"status/stats/curation fields preserved")
    return cur.rowcount > 0


def get_route_status(video_id: str) -> str | None:
    """
    Cheapest possible status lookup — just the one column, no itinerary
    content parsing. Used to decide whether a freshly regenerated result
    can be applied immediately (pending/rejected: no live audience to
    protect) or must wait for Gerry's approval (approved: live and public)
    — see save_pending_regeneration / save_regenerated_itinerary. Returns
    None if video_id doesn't exist.
    """
    with _conn() as conn:
        row = conn.execute(
            "SELECT status FROM itineraries WHERE video_id = ?", (video_id,)
        ).fetchone()
    return row["status"] if row else None


def save_pending_regeneration(
    video_id: str, itinerary: Itinerary, pipeline_version: str = "", quality_check: dict | None = None
) -> bool:
    """
    Task 15 follow-up (Gerry's Nov 2026 feedback, point 3): stores a freshly
    regenerated result for an ALREADY-APPROVED route WITHOUT touching any
    live content column — the opposite of save_regenerated_itinerary, which
    applies immediately. Visitors keep seeing the current (live) content
    until Gerry reviews the new one side-by-side in the admin panel and
    explicitly approves (approve_pending_regeneration) or discards
    (discard_pending_regeneration) it.

    quality_check is stored alongside so the admin comparison view can show
    the NEW content's AI Quality Check score without touching the live
    route's own qc_json (which must keep describing the content that's
    actually live until/unless this gets approved).

    Overwrites any previous pending regeneration for this video_id — only
    one pending version is kept at a time, so a second trigger before the
    first is reviewed replaces it rather than stacking.

    Returns False if video_id doesn't exist.
    """
    payload = {
        "itinerary": itinerary.model_dump(),
        "pipeline_version": pipeline_version,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "quality_check": quality_check,
    }
    with _conn() as conn:
        cur = conn.execute(
            "UPDATE itineraries SET pending_regeneration_json = ? WHERE video_id = ?",
            (json.dumps(payload, ensure_ascii=False), video_id),
        )
    if cur.rowcount > 0:
        print(f"[DB] Saved pending regeneration for {video_id} ({itinerary.destination}) — "
              f"awaiting admin review, live content unchanged")
    return cur.rowcount > 0


def get_pending_regeneration(video_id: str) -> dict | None:
    """
    Returns the stored pending-regeneration payload (see
    save_pending_regeneration) for the admin panel's old-vs-new comparison
    view — {"itinerary": {...}, "pipeline_version": str, "generated_at":
    iso-string, "quality_check": dict | None} — or None if this route has
    no pending regeneration waiting (including if video_id doesn't exist).
    """
    with _conn() as conn:
        row = conn.execute(
            "SELECT pending_regeneration_json FROM itineraries WHERE video_id = ?",
            (video_id,),
        ).fetchone()
    if not row or not row["pending_regeneration_json"]:
        return None
    return json.loads(row["pending_regeneration_json"])


def approve_pending_regeneration(video_id: str) -> bool:
    """
    Applies a pending regeneration (see save_pending_regeneration) to the
    live route — same column set and same preserved fields (status, price_
    category, tags, creator_handle, stats, url, created_at) as
    save_regenerated_itinerary, since this IS that same apply step, just
    delayed until Gerry approves it from the admin panel. Also carries the
    pending result's own quality_check over to the live qc_json, so the
    score shown on the card matches what's actually live afterward. Clears
    the pending slot once applied.

    Returns False if there was nothing pending (or video_id doesn't exist)
    — caller should treat that as "nothing to approve", not silently no-op.
    """
    pending = get_pending_regeneration(video_id)
    if not pending:
        return False
    itinerary = Itinerary(**pending["itinerary"])
    applied = save_regenerated_itinerary(video_id, itinerary, pipeline_version=pending.get("pipeline_version", ""))
    if not applied:
        return False
    qc = pending.get("quality_check")
    if qc:
        with _conn() as conn:
            conn.execute("UPDATE itineraries SET qc_json = ? WHERE video_id = ?",
                         (json.dumps(qc, ensure_ascii=False), video_id))
    with _conn() as conn:
        conn.execute(
            "UPDATE itineraries SET pending_regeneration_json = NULL WHERE video_id = ?",
            (video_id,),
        )
    print(f"[DB] Approved pending regeneration for {video_id} — now live")
    return True


def discard_pending_regeneration(video_id: str) -> bool:
    """
    Throws away a pending regeneration without applying it — the live
    route is left completely untouched. The admin panel's "Keep current"
    choice in the old-vs-new comparison view. Returns False if video_id
    doesn't exist (returns True even if there was nothing pending, as long
    as the route exists, since the end state — no pending regeneration —
    is the same either way).
    """
    with _conn() as conn:
        cur = conn.execute(
            "UPDATE itineraries SET pending_regeneration_json = NULL WHERE video_id = ?",
            (video_id,),
        )
    return cur.rowcount > 0


def list_itineraries() -> list[dict]:
    """Returns all cached itineraries (for admin panel later)."""
    with _conn() as conn:
        rows = conn.execute(
            "SELECT video_id, url, destination, duration, created_at, added_by "
            "FROM itineraries ORDER BY created_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def _row_to_admin_dict(row: sqlite3.Row) -> dict:
    """
    Full itinerary content + admin metadata (status, video_id, url,
    created_at) — everything the admin panel needs to render a preview
    and inline editor without a second request.
    """
    return {
        "video_id": row["video_id"],
        "url": row["url"],
        "destination": row["destination"],
        "duration": row["duration"],
        "days": json.loads(row["days_json"]),
        "summary": row["summary"] or "",
        "hero_photo_url": row["hero_photo_url"] or "",
        "hero_attribution": json.loads(row["hero_attribution_json"]) if row["hero_attribution_json"] else None,
        "gallery_photo_urls": json.loads(row["gallery_photo_urls_json"] or "[]"),
        "status": row["status"] or "pending",
        "created_at": row["created_at"],
        "price_category": row["price_category"] or "",
        "tags": json.loads(row["tags_json"] or "[]"),
        "creator_handle": row["creator_handle"] or "",
        "generation_cost_usd": row["generation_cost_usd"] or 0.0,
        "view_count": row["view_count"] or 0,
        "affiliate_click_count": row["affiliate_click_count"] or 0,
        "hotel_banner_photo_url": row["hotel_banner_photo_url"] or "",
        "car_rental_recommended": bool(row["car_rental_recommended"]),
        "car_rental_note": row["car_rental_note"] or "",
        "car_rental_photo_url": row["car_rental_photo_url"] or "",
        "quality_check": json.loads(row["qc_json"]) if row["qc_json"] else None,
        "fun_fact": row["fun_fact"] or "",
        "fun_facts": json.loads(row["fun_facts_json"] or "[]"),
        "travel_tips": json.loads(row["travel_tips_json"] or "[]"),
        "destination_country": row["destination_country"] or "",
        "destination_country_code": row["destination_country_code"] or "",
        "pending_regeneration": json.loads(row["pending_regeneration_json"]) if row["pending_regeneration_json"] else None,
        "is_private": bool(row["is_private"]),
        "creator_joined": bool(row["creator_joined"]),
        "extra_source_urls": json.loads(row["extra_source_urls_json"] or "[]"),
    }


def set_route_meta(video_id: str, price_category: str, tags: list[str], creator_handle: str) -> bool:
    """
    Saves the homepage-grid curation fields an admin sets when approving a
    route (price category, filter tags, creator handle) — separate from
    update_itinerary_content since these aren't part of the Itinerary
    content model itself. Returns False if video_id doesn't exist.
    """
    with _conn() as conn:
        cur = conn.execute(
            "UPDATE itineraries SET price_category = ?, tags_json = ?, creator_handle = ? WHERE video_id = ?",
            (price_category, json.dumps(tags), creator_handle, video_id),
        )
    return cur.rowcount > 0


def save_quality_check(video_id: str, result: dict) -> bool:
    """
    Saves an AI Quality Check result (see quality_check.ai_quality_check)
    against an existing route — called automatically right after a new
    route is generated, and on demand from the admin panel's "🤖 AI Check"
    button. This only stores a score/issues/suggestions for the admin to
    read; it never touches `status` — approve/reject/hide are always a
    manual decision. Returns False if video_id doesn't exist.
    """
    with _conn() as conn:
        cur = conn.execute(
            "UPDATE itineraries SET qc_json = ? WHERE video_id = ?",
            (json.dumps(result, ensure_ascii=False), video_id),
        )
    return cur.rowcount > 0


def save_route_transcript(video_id: str, transcript_text: str) -> bool:
    """
    Dec 23 2026 — stores the raw creator-narration transcript used at
    generation time (see the transcript_text migration above for why).
    Called right after save_itinerary / save_regenerated_itinerary /
    save_pending_regeneration in main.py, using the SAME transcript_text
    already fetched for that generation — no extra network/API call.
    A no-op write of "" is still worth doing (clears a stale transcript
    from a previous attempt on a "Generate again" that found nothing this
    time). Returns False if video_id doesn't exist.
    """
    with _conn() as conn:
        cur = conn.execute(
            "UPDATE itineraries SET transcript_text = ? WHERE video_id = ?",
            (transcript_text or "", video_id),
        )
    return cur.rowcount > 0


def get_route_transcript(video_id: str) -> str:
    """Returns the stored transcript for a route, or '' if none (never generated, or predates this column)."""
    with _conn() as conn:
        row = conn.execute(
            "SELECT transcript_text FROM itineraries WHERE video_id = ?", (video_id,)
        ).fetchone()
    return (row["transcript_text"] or "") if row else ""


def append_route_transcript(video_id: str, extra_transcript: str, source_url: str = "") -> bool:
    """
    Dec 24 2026 round 10 (Gerry: "Маршрут от няколко видеа ... Пази и
    транскриптите им за AI Check") — unlike save_route_transcript (which
    OVERWRITES, used when the pipeline re-runs on the SAME single source
    video), this APPENDS a second video's transcript onto the first's, so
    a later AI Check (quality_check.ai_quality_check's transcript_text
    param) can cross-check EVERY merged video's narration against the
    route, not just the original one. A blank `extra_transcript` (the
    merged video had no transcript either) is still a no-op-safe call —
    nothing is appended, matching save_route_transcript's own "empty is
    fine" stance. Returns False if video_id doesn't exist.
    """
    with _conn() as conn:
        row = conn.execute("SELECT transcript_text FROM itineraries WHERE video_id = ?", (video_id,)).fetchone()
        if not row:
            return False
        if not extra_transcript:
            return True  # nothing to append — same "empty is fine" stance as save_route_transcript
        existing = row["transcript_text"] or ""
        separator = f"\n\n--- Transcript from {source_url or 'another video'} ---\n\n" if existing else ""
        cur = conn.execute(
            "UPDATE itineraries SET transcript_text = ? WHERE video_id = ?",
            (existing + separator + extra_transcript, video_id),
        )
    return cur.rowcount > 0


def add_source_video(video_id: str, url: str) -> bool:
    """
    Dec 24 2026 round 10 (Gerry: "Маршрут от няколко видеа" — the admin's
    "Add stops from another video" picker) — appends `url` to this
    route's extra_source_urls (see models.py's Itinerary.extra_source_urls
    for why this is a separate, immediate-persist write rather than
    going through the general editor's "Save changes" PUT: it must be
    public-facing the moment the admin confirms the merge, since
    index.html's byline pluralization reads it straight from the public
    /itinerary/{video_id} response). Idempotent — adding the same URL
    twice is a no-op, not a duplicate entry. Returns False if video_id
    doesn't exist.
    """
    with _conn() as conn:
        row = conn.execute("SELECT extra_source_urls_json FROM itineraries WHERE video_id = ?", (video_id,)).fetchone()
        if not row:
            return False
        urls = json.loads(row["extra_source_urls_json"] or "[]")
        if url not in urls:
            urls.append(url)
        cur = conn.execute(
            "UPDATE itineraries SET extra_source_urls_json = ? WHERE video_id = ?",
            (json.dumps(urls), video_id),
        )
    return cur.rowcount > 0


def save_destination_country(video_id: str, name: str, code: str) -> bool:
    """
    Task 13 backfill: a narrow UPDATE for just destination_country/
    destination_country_code, same minimal style as save_quality_check
    above — NOT save_itinerary, whose INSERT OR REPLACE would reset every
    other column (status, tags, view_count, qc_json, ...) back to its
    table default, since a route it's updating already exists. Returns
    False if video_id doesn't exist.
    """
    with _conn() as conn:
        cur = conn.execute(
            "UPDATE itineraries SET destination_country = ?, destination_country_code = ? WHERE video_id = ?",
            (name, code, video_id),
        )
    return cur.rowcount > 0


def save_days(video_id: str, days: list) -> bool:
    """
    Updates ONLY the days_json column for an existing route — used by
    /admin/verify-locations when it backfills a stop's coordinates/photo
    after a fresh Places match. Deliberately narrower than save_itinerary(),
    which does an INSERT OR REPLACE against a fixed column list that
    doesn't include status/qc_json/view_count/etc. — calling that here
    would silently reset a route's approval status and quality-check
    result. Returns False if video_id doesn't exist.
    """
    with _conn() as conn:
        cur = conn.execute(
            "UPDATE itineraries SET days_json = ? WHERE video_id = ?",
            (json.dumps([d.model_dump() for d in days]), video_id),
        )
    return cur.rowcount > 0


def list_approved_missing_coordinates(force: bool = False) -> list[dict]:
    """
    Returns [{"video_id": ..., "destination": ...}, ...] for every approved
    route where at least one stop is missing lat/lng — the set POST
    /admin/backfill-coordinates needs to fix. Mirrors
    list_approved_for_fun_fact_refresh, except the "missing" check can't be
    done in SQL (coordinates live inside days_json, one field per stop), so
    this loads each approved route's days and checks in Python instead.

    force=True returns every approved route regardless of whether it
    already has full coordinates — used to re-check routes after a Places
    query-building change, not just fill in blanks.
    """
    with _conn() as conn:
        rows = conn.execute(
            "SELECT video_id, destination, days_json FROM itineraries WHERE status = 'approved'"
        ).fetchall()
    result = []
    for r in rows:
        if force:
            result.append({"video_id": r["video_id"], "destination": r["destination"]})
            continue
        days = json.loads(r["days_json"])
        missing = any(
            stop.get("lat") is None or stop.get("lng") is None
            for day in days
            for stop in day.get("stops", [])
        )
        if missing:
            result.append({"video_id": r["video_id"], "destination": r["destination"]})
    return result


def list_approved_with_google_photo_urls(force: bool = False) -> list[dict]:
    """
    Returns [{"video_id": ..., "destination": ...}, ...] for every approved
    route with at least one stop whose photo_url still points straight at
    places.googleapis.com — the set POST /admin/backfill-stop-photos needs
    to fix. Those URLs predate places.py's _build_photo_url caching the
    photo onto our own Volume (see that function for why: Google's photo
    `name` tokens expire), so every one of them is either already dead or
    one expiry away from it. Once backfilled, a stop's photo_url becomes
    our own /uploads/... URL and stops matching here — safe to re-run.

    force=True returns every approved route regardless, same convention as
    list_approved_missing_coordinates.
    """
    with _conn() as conn:
        rows = conn.execute(
            "SELECT video_id, destination, days_json FROM itineraries WHERE status = 'approved'"
        ).fetchall()
    result = []
    for r in rows:
        if force:
            result.append({"video_id": r["video_id"], "destination": r["destination"]})
            continue
        days = json.loads(r["days_json"])
        has_google_url = any(
            "places.googleapis.com" in (stop.get("photo_url") or "")
            for day in days
            for stop in day.get("stops", [])
        )
        if has_google_url:
            result.append({"video_id": r["video_id"], "destination": r["destination"]})
    return result


def list_all_with_google_photo_urls(force: bool = False) -> list[dict]:
    """
    Dec 2026 key-leak fix — same as list_approved_with_google_photo_urls
    above, but across EVERY route status (private/pending/rejected too,
    not just approved). The Dec 2026 live leak (a route's raw Google
    photo URL, with the API key visible in it, loading in a visitor's
    browser) can happen on any status a route's preview/share link can be
    opened from — approved is just the one status the OLD backfill
    covered. force=True returns every route regardless, same convention
    as the approved-only version.
    """
    with _conn() as conn:
        rows = conn.execute("SELECT video_id, destination, status, days_json FROM itineraries").fetchall()
    result = []
    for r in rows:
        if force:
            result.append({"video_id": r["video_id"], "destination": r["destination"], "status": r["status"]})
            continue
        days = json.loads(r["days_json"])
        has_google_url = any(
            "places.googleapis.com" in (stop.get("photo_url") or "")
            for day in days
            for stop in day.get("stops", [])
        )
        if has_google_url:
            result.append({"video_id": r["video_id"], "destination": r["destination"], "status": r["status"]})
    return result


def count_google_photo_url_exposure() -> dict:
    """
    Dec 2026 key-leak fix — read-only, ZERO Google Places cost. Answers
    exactly what Gerry asked after confirming the live leak (a route
    photo URL with the API key visible, key ending "...6E2M"): how many
    records across the database still contain a raw places.googleapis.com
    URL (which bakes PLACES_API_KEY into its query string — see
    places._build_photo_media_url), and therefore how many photos the
    (not-yet-run) extended backfill would need to re-download to clean
    them up. Every count here is a pure SQL/string scan — no network
    call, safe to run even while Google Places billing is suspended.
    """
    with _conn() as conn:
        itinerary_rows = conn.execute("SELECT days_json FROM itineraries").fetchall()
        stops_with_leak = 0
        routes_with_leak = 0
        for r in itinerary_rows:
            days = json.loads(r["days_json"])
            leaked_here = sum(
                1
                for day in days
                for stop in day.get("stops", [])
                if "places.googleapis.com" in (stop.get("photo_url") or "")
            )
            if leaked_here:
                stops_with_leak += leaked_here
                routes_with_leak += 1

        stop_cache_leak = conn.execute(
            "SELECT COUNT(*) FROM stop_cache WHERE photo_url LIKE '%places.googleapis.com%'"
        ).fetchone()[0]
        candidates_cache_leak = conn.execute(
            "SELECT COUNT(*) FROM trip_candidates_cache WHERE candidates_json LIKE '%places.googleapis.com%'"
        ).fetchone()[0]
        hotel_cache_leak = conn.execute(
            "SELECT COUNT(*) FROM trip_hotel_cache WHERE hotel_json LIKE '%places.googleapis.com%'"
        ).fetchone()[0]

    # The backfill only ever re-downloads ONE photo per *stop_cache* row
    # (keyed by city+stop name — that's the shared, de-duplicated unit) and
    # per *itinerary stop* that isn't already resolvable from stop_cache.
    # trip_candidates_cache/trip_hotel_cache rows are never backfilled by a
    # Places call — they're simply deleted (migration 14: a stale cache
    # entry just gets recomputed, cheaply, the next time it's requested),
    # so they're reported separately and are NOT added into
    # approx_backfill_photo_downloads below.
    return {
        "routes_with_leaked_photo_url": routes_with_leak,
        "stops_with_leaked_photo_url": stops_with_leak,
        "stop_cache_rows_with_leaked_photo_url": stop_cache_leak,
        "trip_candidates_cache_rows_with_leaked_photo_url": candidates_cache_leak,
        "trip_hotel_cache_rows_with_leaked_photo_url": hotel_cache_leak,
        "approx_backfill_photo_downloads": stops_with_leak,
        "approx_backfill_cost_usd": round(0.032 * stops_with_leak, 4),
        "note": (
            "trip_candidates_cache/trip_hotel_cache rows are cleaned by plain "
            "deletion (migration 14), not a Places re-download — their counts "
            "above are informational only, not part of approx_backfill_photo_downloads."
        ),
    }


# RETIRED (task 8, Oct 2026) — the six functions below (set_fun_fact
# through list_approved_for_fun_facts_refresh) have no remaining caller.
# "Curious facts" were removed site-wide per Gerry's instruction — an
# "AI"-labeled fact that happens to be wrong isn't made true by the label.
# Kept in place, unused, rather than deleted: removing them would mean
# also touching every fun_fact/fun_facts_json SQL site in save_itinerary/
# get_itinerary (risk of a positional-parameter bug for no functional
# gain, since those columns just stay empty either way). See
# models.Itinerary.fun_fact/fun_facts for the same note on the columns
# themselves. If facts are ever reintroduced, task 8's spec requires a
# cited source + link, which none of this plumbing has room for — build
# that as new fields/functions rather than reviving these.

def set_fun_fact(video_id: str, fun_fact: str) -> bool:
    """
    Updates ONLY the fun_fact column for an existing route. RETIRED — see
    the module note immediately above; no caller remains.
    """
    with _conn() as conn:
        cur = conn.execute(
            "UPDATE itineraries SET fun_fact = ? WHERE video_id = ?",
            (fun_fact, video_id),
        )
    return cur.rowcount > 0


def list_approved_missing_fun_fact() -> list[dict]:
    """
    Returns [{"video_id": ..., "destination": ...}, ...] for every approved
    route whose fun_fact is still empty — exactly the set the backfill
    path needs to fill in. Only approved routes, since those are the only
    ones the public /routes endpoint (and therefore the homepage fact
    chip) actually shows.
    """
    with _conn() as conn:
        rows = conn.execute(
            """SELECT video_id, destination FROM itineraries
               WHERE status = 'approved' AND (fun_fact IS NULL OR fun_fact = '')"""
        ).fetchall()
    return [{"video_id": r["video_id"], "destination": r["destination"]} for r in rows]


def list_approved_for_fun_fact_refresh(force: bool = False) -> list[dict]:
    """
    Same as list_approved_missing_fun_fact(), except when force=True it
    returns EVERY approved route regardless of whether fun_fact is already
    filled — used by POST /admin/backfill-fun-facts?force=true to
    re-generate facts that were written before a prompt change (e.g. to
    make them more surprising/quirky), not just fill in blanks.
    """
    if not force:
        return list_approved_missing_fun_fact()
    with _conn() as conn:
        rows = conn.execute(
            """SELECT video_id, destination FROM itineraries WHERE status = 'approved'"""
        ).fetchall()
    return [{"video_id": r["video_id"], "destination": r["destination"]} for r in rows]


def set_travel_tips(video_id: str, travel_tips: list[str]) -> bool:
    """
    Updates ONLY the travel_tips_json column for an existing route — used
    by the backfill path (main.py's startup task and POST
    /admin/backfill-travel-tips) to fill in tips for a route that was
    generated before this field existed. Returns False if video_id doesn't
    exist. Mirrors set_fun_fact exactly.
    """
    with _conn() as conn:
        cur = conn.execute(
            "UPDATE itineraries SET travel_tips_json = ? WHERE video_id = ?",
            (json.dumps(travel_tips), video_id),
        )
    return cur.rowcount > 0


def list_approved_missing_travel_tips() -> list[dict]:
    """
    Returns [{"video_id": ..., "destination": ...}, ...] for every approved
    route whose travel_tips is still empty. Mirrors
    list_approved_missing_fun_fact exactly.
    """
    with _conn() as conn:
        rows = conn.execute(
            """SELECT video_id, destination FROM itineraries
               WHERE status = 'approved' AND (travel_tips_json IS NULL OR travel_tips_json = '' OR travel_tips_json = '[]')"""
        ).fetchall()
    return [{"video_id": r["video_id"], "destination": r["destination"]} for r in rows]


def list_approved_for_travel_tips_refresh(force: bool = False) -> list[dict]:
    """
    Same as list_approved_missing_travel_tips(), except when force=True it
    returns EVERY approved route regardless of whether travel_tips is
    already filled. Mirrors list_approved_for_fun_fact_refresh exactly.
    """
    if not force:
        return list_approved_missing_travel_tips()
    with _conn() as conn:
        rows = conn.execute(
            """SELECT video_id, destination FROM itineraries WHERE status = 'approved'"""
        ).fetchall()
    return [{"video_id": r["video_id"], "destination": r["destination"]} for r in rows]


def set_fun_facts(video_id: str, fun_facts: list[str]) -> bool:
    """
    Updates ONLY the fun_facts_json column for an existing route — used by
    the backfill path (main.py's startup task and POST
    /admin/backfill-fun-facts, the same endpoint that already backfills the
    singular fun_fact) to fill in the richer fact list for a route
    generated before this field existed. Returns False if video_id doesn't
    exist. Mirrors set_travel_tips exactly.
    """
    with _conn() as conn:
        cur = conn.execute(
            "UPDATE itineraries SET fun_facts_json = ? WHERE video_id = ?",
            (json.dumps(fun_facts), video_id),
        )
    return cur.rowcount > 0


def list_approved_missing_fun_facts() -> list[dict]:
    """
    Returns [{"video_id": ..., "destination": ...}, ...] for every approved
    route whose fun_facts is still empty. Mirrors
    list_approved_missing_travel_tips exactly.
    """
    with _conn() as conn:
        rows = conn.execute(
            """SELECT video_id, destination FROM itineraries
               WHERE status = 'approved' AND (fun_facts_json IS NULL OR fun_facts_json = '' OR fun_facts_json = '[]')"""
        ).fetchall()
    return [{"video_id": r["video_id"], "destination": r["destination"]} for r in rows]


def list_approved_for_fun_facts_refresh(force: bool = False) -> list[dict]:
    """
    Same as list_approved_missing_fun_facts(), except when force=True it
    returns EVERY approved route regardless of whether fun_facts is
    already filled. Mirrors list_approved_for_travel_tips_refresh exactly.
    """
    if not force:
        return list_approved_missing_fun_facts()
    with _conn() as conn:
        rows = conn.execute(
            """SELECT video_id, destination FROM itineraries WHERE status = 'approved'"""
        ).fetchall()
    return [{"video_id": r["video_id"], "destination": r["destination"]} for r in rows]


# Task 16 (Nov 2026, "If you liked this" genuine similarity) — ISO-3166-1
# alpha-2 country code → continent, for the "same continent" recommendation
# signal. destination_country_code is already resolved and backfilled for
# every approved route (Task 13's visa feature — places.resolve_destination_
# country), so this just reuses it instead of adding a second lookup. Not
# exhaustive of every territory on Earth, but covers every country GetWay's
# routes have featured so far plus the rest of the common ones — an unlisted
# code just means no continent bonus for that route (same as today), never
# an error. "Europe"/"Asia" etc. are picked to match how a traveler would
# actually group these for a "similar trip" comparison, not strict UN
# geoscheme (e.g. Russia/Turkey/Cyprus → Europe, since that's the usual
# travel-content framing; the Caribbean → North America).
_CONTINENT_BY_COUNTRY_CODE: dict[str, str] = {}
for _codes, _continent in [
    ("AL AD AT BY BE BA BG HR CY CZ DK EE FI FR DE GR HU IS IE IT LV LI LT LU MT MD MC ME NL "
     "MK NO PL PT RO RU SM RS SK SI ES SE CH UA GB VA XK TR", "Europe"),
    ("AF AM AZ BH BD BT BN KH CN GE IN ID IR IQ IL JP JO KZ KW KG LA LB MY MV MN MM NP KP OM "
     "PK PH QA SA SG KR LK SY TW TJ TH TL TM AE UZ VN YE PS", "Asia"),
    ("DZ AO BJ BW BF BI CM CV CF TD KM CG CD CI DJ EG GQ ER SZ ET GA GM GH GN GW KE LS LR LY "
     "MG MW ML MR MU MA MZ NA NE NG RW ST SN SC SL SO ZA SS SD TZ TG TN UG ZM ZW", "Africa"),
    ("CA US MX GT BZ SV HN NI CR PA CU BS BB DO HT JM TT AG DM GD KN LC VC GL BM", "North America"),
    ("AR BO BR CL CO EC GY PY PE SR UY VE", "South America"),
    ("AU NZ FJ PG WS TO VU SB KI FM PW NR TV MH NC PF GU", "Oceania"),
]:
    for _code in _codes.split():
        _CONTINENT_BY_COUNTRY_CODE[_code] = _continent


def list_public_approved() -> list[dict]:
    """
    Lightweight summary of every approved route — everything the homepage
    route grid needs to render a card, and nothing more (no full stop
    content, no admin-only fields). Used by the public GET /routes endpoint.

    Also returns destination_country_code and its derived continent (Task
    16, Nov 2026) — the missing signal "If you liked this" needs to
    recommend genuinely similar routes (same continent + similar trip
    type) instead of whatever happens to tie on shared tags, which is what
    index.html's renderCrossRecommendations() was doing before.
    """
    with _conn() as conn:
        rows = conn.execute(
            """SELECT video_id, destination, duration, days_json, hero_photo_url,
                      price_category, tags_json, creator_handle, summary, fun_fact,
                      destination_country_code
               FROM itineraries
               WHERE status = 'approved' AND (is_private = 0 OR is_private IS NULL)
               ORDER BY created_at DESC"""
        ).fetchall()
    result = []
    for r in rows:
        days = json.loads(r["days_json"])
        stop_count = sum(len(d.get("stops", [])) for d in days)
        country_code = (r["destination_country_code"] or "").upper()
        result.append({
            "video_id": r["video_id"],
            "destination": r["destination"],
            "duration": r["duration"],
            "day_count": len(days),
            "stop_count": stop_count,
            "hero_photo_url": r["hero_photo_url"] or "",
            "price_category": r["price_category"] or "€€",
            "tags": json.loads(r["tags_json"] or "[]"),
            "creator_handle": r["creator_handle"] or "",
            "summary": r["summary"] or "",
            "fun_fact": r["fun_fact"] or "",
            "destination_country_code": country_code,
            "continent": _CONTINENT_BY_COUNTRY_CODE.get(country_code, ""),
        })
    return result


def list_by_status(status: str) -> list[dict]:
    """Returns full itinerary content for every route with the given status."""
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM itineraries WHERE status = ? ORDER BY created_at DESC",
            (status,),
        ).fetchall()
    return [_row_to_admin_dict(r) for r in rows]


def set_status(video_id: str, status: str) -> bool:
    """Updates just the status column. Returns False if video_id doesn't exist."""
    with _conn() as conn:
        cur = conn.execute(
            "UPDATE itineraries SET status = ? WHERE video_id = ?", (status, video_id)
        )
    return cur.rowcount > 0


def set_route_privacy(video_id: str, is_private: bool) -> bool:
    """
    Fix 4 (Dec 2026) — the admin panel's "Private" toggle. Independent of
    `status`: a route can be approved (content is good) and still private
    (not ready for public discovery), or even pending and already flipped
    public (not the normal flow, but nothing stops it — list_public_approved
    still requires status='approved' too, so it has no visible effect until
    also approved). Returns False if video_id doesn't exist.
    """
    with _conn() as conn:
        cur = conn.execute(
            "UPDATE itineraries SET is_private = ? WHERE video_id = ?",
            (int(is_private), video_id),
        )
    return cur.rowcount > 0


def set_creator_joined(video_id: str, joined: bool) -> bool:
    """
    Phase 1 follow-up (Dec 2026) — the admin panel's "Creator joined"
    toggle (same pattern as set_route_privacy above). Independent of
    `status`/`is_private`: whether the creator has agreed to be credited
    is unrelated to whether Gerry has approved the route's content or made
    it public. Returns False if video_id doesn't exist.
    """
    with _conn() as conn:
        cur = conn.execute(
            "UPDATE itineraries SET creator_joined = ? WHERE video_id = ?",
            (int(joined), video_id),
        )
    return cur.rowcount > 0


def update_summary_only(video_id: str, summary: str) -> bool:
    """
    Phase 1 follow-up (Dec 2026) — regenerating a route's `summary` text
    only (Gerry: new neutral-tone summaries for the 27 already-approved
    routes, via the Haiku call in ai_analyzer.generate_trip_summary),
    without touching stops, photos, status, or any other field. Narrow
    and deliberate: unlike save_regenerated_itinerary (full content
    overwrite) or set_route_meta (curation fields), this touches exactly
    one column. Returns False if video_id doesn't exist.
    """
    with _conn() as conn:
        cur = conn.execute(
            "UPDATE itineraries SET summary = ? WHERE video_id = ?",
            (summary, video_id),
        )
    return cur.rowcount > 0


def set_hero_photo(video_id: str, url: str, attribution: dict | None) -> bool:
    """
    Dec 24 2026 round 10 (Gerry: admin panel's "Change cover photo" picker)
    — sets hero_photo_url AND hero_attribution_json together, atomically,
    the moment the admin picks one of the 6 suggested Unsplash candidates.
    Narrow and immediate-persist, same pattern as update_summary_only
    above — deliberately separate from update_itinerary_content (the
    general editor "Save changes" path), which has never touched
    hero_attribution_json at all (a pre-existing gap: pasting a photo URL
    there changes hero_photo_url but silently leaves the OLD photo's
    attribution in place) — fixing that path too is out of scope for this
    round; this function exists so the NEW picker never has that problem
    in the first place. Returns False if video_id doesn't exist.
    """
    with _conn() as conn:
        cur = conn.execute(
            "UPDATE itineraries SET hero_photo_url = ?, hero_attribution_json = ? WHERE video_id = ?",
            (url, json.dumps(attribution) if attribution else None, video_id),
        )
    return cur.rowcount > 0


def delete_itinerary_permanently(video_id: str) -> bool:
    """Hard-deletes a route. Used by the admin 'Изтрий' button (not 'Отхвърли')."""
    with _conn() as conn:
        cur = conn.execute("DELETE FROM itineraries WHERE video_id = ?", (video_id,))
    return cur.rowcount > 0


def update_itinerary_content(video_id: str, itinerary: Itinerary) -> bool:
    """
    Overwrites the editable content of a route (days/stops, hero photo,
    gallery, destination, duration) from the admin inline editor.
    Deliberately does NOT touch status/url/created_at/comments — those
    aren't part of what the admin editor edits.
    Returns False if video_id doesn't exist.
    """
    with _conn() as conn:
        cur = conn.execute(
            """UPDATE itineraries
               SET destination = ?, duration = ?, days_json = ?,
                   hero_photo_url = ?, gallery_photo_urls_json = ?, summary = ?,
                   hotel_banner_photo_url = ?, car_rental_recommended = ?,
                   car_rental_note = ?, fun_fact = ?, travel_tips_json = ?, fun_facts_json = ?
               WHERE video_id = ?""",
            (
                itinerary.destination,
                itinerary.duration,
                json.dumps([d.model_dump() for d in itinerary.days]),
                itinerary.hero_photo_url,
                json.dumps(itinerary.gallery_photo_urls),
                itinerary.summary,
                itinerary.hotel_banner_photo_url,
                int(itinerary.car_rental_recommended),
                itinerary.car_rental_note,
                itinerary.fun_fact,
                json.dumps(itinerary.travel_tips),
                json.dumps(itinerary.fun_facts),
                video_id,
            ),
        )
    return cur.rowcount > 0


def get_stats() -> dict:
    """Counts for the admin Statistics tab: totals by status, top destinations, cost, and engagement."""
    with _conn() as conn:
        total = conn.execute("SELECT COUNT(*) c FROM itineraries").fetchone()["c"]
        pending = conn.execute(
            "SELECT COUNT(*) c FROM itineraries WHERE status = 'pending'"
        ).fetchone()["c"]
        approved = conn.execute(
            "SELECT COUNT(*) c FROM itineraries WHERE status = 'approved'"
        ).fetchone()["c"]
        rejected = conn.execute(
            "SELECT COUNT(*) c FROM itineraries WHERE status = 'rejected'"
        ).fetchone()["c"]
        top_rows = conn.execute(
            """SELECT destination, COUNT(*) c FROM itineraries
               GROUP BY destination ORDER BY c DESC LIMIT 5"""
        ).fetchall()
        total_cost = conn.execute(
            "SELECT COALESCE(SUM(generation_cost_usd), 0) c FROM itineraries"
        ).fetchone()["c"]
        total_views = conn.execute(
            "SELECT COALESCE(SUM(view_count), 0) c FROM itineraries"
        ).fetchone()["c"]
        total_affiliate_clicks = conn.execute(
            "SELECT COALESCE(SUM(affiliate_click_count), 0) c FROM itineraries"
        ).fetchone()["c"]
        most_viewed_row = conn.execute(
            """SELECT video_id, destination, view_count FROM itineraries
               WHERE view_count > 0 ORDER BY view_count DESC LIMIT 1"""
        ).fetchone()
        most_clicked_row = conn.execute(
            """SELECT video_id, destination, affiliate_click_count FROM itineraries
               WHERE affiliate_click_count > 0 ORDER BY affiliate_click_count DESC LIMIT 1"""
        ).fetchone()
        partner_click_rows = conn.execute(
            "SELECT partner, click_count FROM affiliate_partner_clicks ORDER BY click_count DESC"
        ).fetchall()
        home_cta_rows = conn.execute(
            "SELECT button_id, click_count FROM home_cta_clicks ORDER BY click_count DESC"
        ).fetchall()
        visits_by_source_rows = conn.execute(
            """SELECT utm_source, SUM(visit_count) c FROM homepage_visits
               GROUP BY utm_source ORDER BY c DESC"""
        ).fetchall()
        visits_by_content_rows = conn.execute(
            """SELECT utm_content, SUM(visit_count) c FROM homepage_visits
               WHERE utm_content != '(none)' GROUP BY utm_content ORDER BY c DESC"""
        ).fetchall()
        today = datetime.utcnow().strftime("%Y-%m-%d")
        visits_today_row = conn.execute(
            "SELECT COALESCE(SUM(visit_count), 0) c FROM homepage_visits WHERE visit_date = ?", (today,)
        ).fetchone()
    return {
        "total": total,
        "pending": pending,
        "approved": approved,
        "rejected": rejected,
        "top_destinations": [{"destination": r["destination"], "count": r["c"]} for r in top_rows],
        "total_generation_cost_usd": total_cost,
        "total_views": total_views,
        "total_affiliate_clicks": total_affiliate_clicks,
        "most_viewed": (
            {"destination": most_viewed_row["destination"], "views": most_viewed_row["view_count"]}
            if most_viewed_row else None
        ),
        "most_clicked": (
            {"destination": most_clicked_row["destination"], "clicks": most_clicked_row["affiliate_click_count"]}
            if most_clicked_row else None
        ),
        "partner_clicks": [
            {"partner": r["partner"], "clicks": r["click_count"]} for r in partner_click_rows
        ],
        "home_cta_clicks": [
            {"button_id": r["button_id"], "clicks": r["click_count"]} for r in home_cta_rows
        ],
        "visits_by_source": [
            {"source": r["utm_source"], "visits": r["c"]} for r in visits_by_source_rows
        ],
        "visits_by_content": [
            {"content": r["utm_content"], "visits": r["c"]} for r in visits_by_content_rows
        ],
        "visits_today": visits_today_row["c"],
    }


def increment_view_count(video_id: str) -> bool:
    """Bumps a route's view counter by 1. Silently no-ops if the video_id doesn't exist."""
    with _conn() as conn:
        cur = conn.execute(
            "UPDATE itineraries SET view_count = view_count + 1 WHERE video_id = ?", (video_id,)
        )
    return cur.rowcount > 0


def increment_affiliate_click_count(video_id: str) -> bool:
    """Bumps a route's affiliate-link-click counter by 1 (Booking/Expedia/Airbnb buttons)."""
    with _conn() as conn:
        cur = conn.execute(
            "UPDATE itineraries SET affiliate_click_count = affiliate_click_count + 1 WHERE video_id = ?",
            (video_id,),
        )
    return cur.rowcount > 0


def increment_partner_click_count(partner: str) -> None:
    """
    Bumps `partner`'s (e.g. "booking", "kiwitaxi", "gocity") click count by
    1 — the breakdown itineraries.affiliate_click_count alone can't give,
    since that's one total across every affiliate button on a route. Upsert:
    first click for a partner creates its row at 1, every one after that
    just increments.
    """
    with _conn() as conn:
        conn.execute(
            """INSERT INTO affiliate_partner_clicks (partner, click_count) VALUES (?, 1)
               ON CONFLICT(partner) DO UPDATE SET click_count = click_count + 1""",
            (partner,),
        )


def increment_home_cta_click_count(button_id: str) -> None:
    """
    Bumps a homepage CTA button's (e.g. "paste_video", "pick_city") click
    count by 1 — upsert, same shape as increment_partner_click_count.
    This is the entire "analytics" implementation for the Nov 2026
    homepage redesign: a cookie-free, no-PII counter per button, visible
    in the admin Statistics tab. No third-party tool involved.
    """
    with _conn() as conn:
        conn.execute(
            """INSERT INTO home_cta_clicks (button_id, click_count) VALUES (?, 1)
               ON CONFLICT(button_id) DO UPDATE SET click_count = click_count + 1""",
            (button_id,),
        )


def increment_homepage_visit_count(utm_source: str, utm_content: str, route: str) -> None:
    """
    Bumps the counter for one (today's UTC date, utm_source, utm_content,
    route) combo by 1 — upsert, same shape as
    increment_partner_click_count/increment_home_cta_click_count. The
    date is just a UTC calendar date (no time-of-day), added so
    get_stats() can report a same-day visit total — it's still not a
    per-visit log and identifies no one. Empty strings are normalized by
    the caller (see main.track_homepage_visit) to "direct"/"(none)" so a
    combo missing a field still groups cleanly instead of splitting into
    "" vs NULL variants.
    """
    visit_date = datetime.utcnow().strftime("%Y-%m-%d")
    with _conn() as conn:
        conn.execute(
            """INSERT INTO homepage_visits (visit_date, utm_source, utm_content, route, visit_count) VALUES (?, ?, ?, ?, 1)
               ON CONFLICT(visit_date, utm_source, utm_content, route) DO UPDATE SET visit_count = visit_count + 1""",
            (visit_date, utm_source, utm_content, route),
        )


def increment_api_usage(metric: str) -> None:
    """
    Dec 2026 (Gerry's Google-usage dashboard) — bumps today's UTC counter
    for one Google Places metric by 1. metric is always literally "photo"
    (GetPhotoMedia) or "search" (SearchText) — see places._record_api_usage,
    the single call site every actual requests.get/requests.post to Google
    goes through, called right before each request is sent (so a retried
    attempt that reaches Google counts again too, same as it would against
    Google's own quota — only a connection error that never reaches Google
    at all isn't counted). Same upsert shape as
    increment_homepage_visit_count above. Never raises on its own — a
    caller wrapping it defensively is this function's business, not
    this one's.
    """
    usage_date = datetime.utcnow().strftime("%Y-%m-%d")
    with _conn() as conn:
        conn.execute(
            """INSERT INTO api_usage_daily (usage_date, metric, count) VALUES (?, ?, 1)
               ON CONFLICT(usage_date, metric) DO UPDATE SET count = count + 1""",
            (usage_date, metric),
        )


def get_api_usage_summary(
    photo_daily_cap: int,
    photo_free_cap_per_month: int,
    search_free_cap_per_month: int,
    photo_overage_cost_per_call_usd: float,
    search_overage_cost_per_call_usd: float,
) -> dict:
    """
    Dec 2026 (Gerry's Google-usage dashboard) — reads GetWay's own
    api_usage_daily counters (see increment_api_usage above), zero Google
    calls. All the cap/pricing numbers are passed in from main.py rather
    than hardcoded here, so this stays pure data-reading and the actual
    $ figures (which can change if Google's pricing or Gerry's Cloud
    Console cap changes) live in exactly one place — see main.py's
    admin_api_usage for the current values and their sourcing.
    """
    today = datetime.utcnow().strftime("%Y-%m-%d")
    month_prefix = datetime.utcnow().strftime("%Y-%m")
    with _conn() as conn:
        photos_today = conn.execute(
            "SELECT count FROM api_usage_daily WHERE usage_date = ? AND metric = 'photo'",
            (today,),
        ).fetchone()
        photos_today = photos_today["count"] if photos_today else 0

        photos_this_month = conn.execute(
            "SELECT COALESCE(SUM(count), 0) FROM api_usage_daily WHERE usage_date LIKE ? AND metric = 'photo'",
            (f"{month_prefix}%",),
        ).fetchone()[0]

        searches_this_month = conn.execute(
            "SELECT COALESCE(SUM(count), 0) FROM api_usage_daily WHERE usage_date LIKE ? AND metric = 'search'",
            (f"{month_prefix}%",),
        ).fetchone()[0]

    photo_overage = max(0, photos_this_month - photo_free_cap_per_month)
    search_overage = max(0, searches_this_month - search_free_cap_per_month)
    approx_overage_cost_usd = round(
        photo_overage * photo_overage_cost_per_call_usd
        + search_overage * search_overage_cost_per_call_usd,
        2,
    )
    return {
        "date": today,
        "month": month_prefix,
        "photos_today": photos_today,
        "photos_today_cap": photo_daily_cap,
        "photos_this_month": photos_this_month,
        "photos_month_free_cap": photo_free_cap_per_month,
        "searches_this_month": searches_this_month,
        "searches_month_free_cap": search_free_cap_per_month,
        "approx_overage_cost_usd": approx_overage_cost_usd,
    }


def increment_openai_transcription_usage(duration_sec: float, cost_usd: float) -> None:
    """
    Dec 21 2026 (Gerry's condition on the OpenAI transcript fallback) —
    bumps today's UTC row in openai_transcription_usage_daily by one real
    gpt-transcribe call. Called only from main.py's call site, right after
    extractor.transcribe_audio_openai returns a non-empty transcript (a
    skipped/failed attempt costs nothing and isn't counted here — same
    "only count what actually happened" rule as increment_api_usage
    above). Never raises on its own, same as increment_api_usage.
    """
    usage_date = datetime.utcnow().strftime("%Y-%m-%d")
    with _conn() as conn:
        conn.execute(
            """INSERT INTO openai_transcription_usage_daily
                   (usage_date, call_count, total_seconds, total_cost_usd)
               VALUES (?, 1, ?, ?)
               ON CONFLICT(usage_date) DO UPDATE SET
                   call_count = call_count + 1,
                   total_seconds = total_seconds + excluded.total_seconds,
                   total_cost_usd = total_cost_usd + excluded.total_cost_usd""",
            (usage_date, duration_sec, cost_usd),
        )


def get_openai_transcription_usage_summary() -> dict:
    """
    Reads openai_transcription_usage_daily for the admin dashboard —
    today's and this month's call count, total minutes transcribed, and
    total real $ cost. Zero OpenAI calls of its own.
    """
    today = datetime.utcnow().strftime("%Y-%m-%d")
    month_prefix = datetime.utcnow().strftime("%Y-%m")
    with _conn() as conn:
        today_row = conn.execute(
            "SELECT call_count, total_seconds, total_cost_usd FROM openai_transcription_usage_daily WHERE usage_date = ?",
            (today,),
        ).fetchone()
        month_row = conn.execute(
            """SELECT COALESCE(SUM(call_count), 0), COALESCE(SUM(total_seconds), 0),
                      COALESCE(SUM(total_cost_usd), 0)
               FROM openai_transcription_usage_daily WHERE usage_date LIKE ?""",
            (f"{month_prefix}%",),
        ).fetchone()
    return {
        "date": today,
        "month": month_prefix,
        "calls_today": today_row["call_count"] if today_row else 0,
        "cost_today_usd": round(today_row["total_cost_usd"], 4) if today_row else 0.0,
        "calls_this_month": month_row[0],
        "minutes_this_month": round(month_row[1] / 60, 1),
        "cost_this_month_usd": round(month_row[2], 4),
    }


def get_site_settings() -> dict:
    """
    Returns the homepage's admin-controlled settings: hero_slides (list of
    image URLs for the rotating homepage background) and featured_route_ids
    (ordered list of video_ids to show on the homepage grid — empty means
    "show all approved routes automatically", the original default behavior).
    """
    with _conn() as conn:
        row = conn.execute("SELECT * FROM site_settings WHERE id = 1").fetchone()
    if row is None:
        return {"hero_slides": [], "featured_route_ids": []}
    return {
        "hero_slides": json.loads(row["hero_slides_json"] or "[]"),
        "featured_route_ids": json.loads(row["featured_route_ids_json"] or "[]"),
    }


def set_site_settings(hero_slides: list[str], featured_route_ids: list[str]) -> None:
    """Overwrites the homepage settings row (upsert — creates it if somehow missing)."""
    with _conn() as conn:
        conn.execute(
            """INSERT INTO site_settings (id, hero_slides_json, featured_route_ids_json)
               VALUES (1, ?, ?)
               ON CONFLICT(id) DO UPDATE SET
                 hero_slides_json = excluded.hero_slides_json,
                 featured_route_ids_json = excluded.featured_route_ids_json""",
            (json.dumps(hero_slides), json.dumps(featured_route_ids)),
        )


def clear_all_itineraries() -> int:
    """
    Deletes every cached itinerary. Used by the admin 'Clear Cache' button
    so previously-generated routes regenerate fresh (e.g. after a link
    format or pricing change) instead of serving stale cached data.
    Returns the number of rows deleted.
    """
    with _conn() as conn:
        cur = conn.execute("DELETE FROM itineraries")
        count = cur.rowcount
    print(f"[DB] Cleared {count} cached itineraries")
    return count


def delete_unknown_itineraries() -> int:
    """
    Hard-deletes every cached itinerary whose destination is the AI's
    "couldn't identify a real place" sentinel ("UNKNOWN"), or an equivalent
    blank/placeholder value a pre-fix row could have had (NULL, empty
    string, or "Unknown" in any case/whitespace). One-time cleanup for rows
    saved before ai_analyzer.py/main.py started rejecting these instead of
    caching them (see the UNKNOWN-destination check in main.py's /extract
    and GET /itinerary/{video_id}). Returns the number of rows deleted.
    """
    with _conn() as conn:
        cur = conn.execute(
            "DELETE FROM itineraries "
            "WHERE destination IS NULL "
            "   OR TRIM(destination) = '' "
            "   OR UPPER(TRIM(destination)) = 'UNKNOWN'"
        )
        count = cur.rowcount
    print(f"[DB] Deleted {count} stale UNKNOWN-destination itineraries")
    return count


# ── Troll filter cache ────────────────────────────────────────────────────────

def get_troll_decision(video_id: str) -> bool | None:
    """
    Returns:
      True  — previously confirmed as travel content
      False — previously rejected as non-travel
      None  — never checked before
    """
    with _conn() as conn:
        row = conn.execute(
            "SELECT is_travel FROM troll_cache WHERE video_id = ?", (video_id,)
        ).fetchone()
    if row is None:
        return None
    return bool(row["is_travel"])


def save_troll_decision(video_id: str, is_travel: bool, reason: str) -> None:
    """Stores the result of a troll-filter check so we never repeat it."""
    with _conn() as conn:
        conn.execute(
            """INSERT OR REPLACE INTO troll_cache
               (video_id, is_travel, reason, checked_at)
               VALUES (?, ?, ?, ?)""",
            (video_id, int(is_travel), reason, datetime.utcnow().isoformat()),
        )


# ── Reviews ────────────────────────────────────────────────────────────────

def save_review(video_id: str, name: str, title: str, rating: int, text: str) -> dict:
    """Saves a new review and returns it as a dict (ready for Review(**dict))."""
    created_at = datetime.utcnow().isoformat()
    with _conn() as conn:
        cur = conn.execute(
            """INSERT INTO reviews (video_id, name, title, rating, text, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (video_id, name, title, rating, text, created_at),
        )
        new_id = cur.lastrowid
    print(f"[DB] Saved review #{new_id} for {video_id} ({rating}★)")
    return {
        "id": new_id,
        "video_id": video_id,
        "name": name,
        "title": title,
        "rating": rating,
        "text": text,
        "created_at": created_at,
    }


# ── Troll-filter decision cache ──────────────────────────────────────────
# Avoids re-running the Haiku travel-content check (small but non-zero
# cost) for a video_id that's already been checked before — e.g. a repeat
# submission of the same link, or a re-extraction after Clear cache.

def get_troll_decision(video_id: str) -> bool | None:
    """Returns the cached is_travel decision for this video_id, or None if never checked."""
    with _conn() as conn:
        row = conn.execute(
            "SELECT is_travel FROM troll_cache WHERE video_id = ?", (video_id,)
        ).fetchone()
    if row is None:
        return None
    return bool(row["is_travel"])


def save_troll_decision(video_id: str, is_travel: bool, reason: str) -> None:
    """Saves (or updates) the troll-filter decision for a video_id."""
    with _conn() as conn:
        conn.execute(
            """INSERT INTO troll_cache (video_id, is_travel, reason, checked_at)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(video_id) DO UPDATE SET
                   is_travel = excluded.is_travel,
                   reason = excluded.reason,
                   checked_at = excluded.checked_at""",
            (video_id, int(is_travel), reason, datetime.utcnow().isoformat()),
        )


def get_reviews(video_id: str) -> list[dict]:
    """Returns all reviews for a video_id, most recent first."""
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM reviews WHERE video_id = ? ORDER BY created_at DESC",
            (video_id,),
        ).fetchall()
    return [dict(r) for r in rows]


# ── Creator map requests (Dec 29 2026, gogetway.com/creators) ───────────────
# "Без автоматично генериране. Това е форма за заявка, а картата я правя
# аз" — this is just a queue Gerry works through by hand in the admin
# panel's new "Creator requests" tab (status new → in_progress → sent).
# Nothing here ever becomes an Itinerary row or touches the AI pipeline.

def save_creator_request(name: str, handle: str, email: str, video_urls: list[str], comment: str = "") -> dict:
    """Saves a new creator request (status always starts 'new') and returns it as a dict."""
    created_at = datetime.utcnow().isoformat()
    with _conn() as conn:
        cur = conn.execute(
            """INSERT INTO creator_requests (name, handle, email, video_urls_json, status, created_at, comment)
               VALUES (?, ?, ?, ?, 'new', ?, ?)""",
            (name, handle, email, json.dumps(video_urls), created_at, comment),
        )
        new_id = cur.lastrowid
    print(f"[DB] Saved creator request #{new_id} from {handle} ({len(video_urls)} video(s))")
    return {
        "id": new_id, "name": name, "handle": handle, "email": email,
        "video_urls": video_urls, "status": "new", "created_at": created_at, "comment": comment,
    }


def list_creator_requests() -> list[dict]:
    """Returns every creator request, newest first, for the admin panel's 'Creator requests' tab."""
    with _conn() as conn:
        rows = conn.execute("SELECT * FROM creator_requests ORDER BY created_at DESC").fetchall()
    return [
        {
            "id": r["id"], "name": r["name"], "handle": r["handle"], "email": r["email"],
            "video_urls": json.loads(r["video_urls_json"] or "[]"),
            "status": r["status"], "created_at": r["created_at"],
            "comment": r["comment"] or "",
        }
        for r in rows
    ]


def set_creator_request_status(request_id: int, status: str) -> bool:
    """Updates a creator request's status (new/in_progress/sent). Returns False if request_id doesn't exist."""
    with _conn() as conn:
        cur = conn.execute(
            "UPDATE creator_requests SET status = ? WHERE id = ?", (status, request_id)
        )
    return cur.rowcount > 0


# ── Stop photo/address cache — reuse across routes for the same city ────────
# When the same destination gets a second (or third) route generated later,
# stops that already appeared before (e.g. "Colosseum" showing up again in a
# second Rome route) shouldn't have to be re-fetched and re-fixed by hand
# every time — reuse whatever photo and address Gerry already approved or
# fixed for that exact stop in this city.

def _stop_cache_key(city: str, stop_name: str) -> str:
    """Normalizes city+name into a stable lookup key (lowercase, trimmed)."""
    return f"{(city or '').strip().lower()}|{(stop_name or '').strip().lower()}"


def get_cached_stop(city: str, stop_name: str) -> dict | None:
    """
    Returns the saved photo/location/task-8-facts for this exact
    city+stop_name combination if a previous route already saved one, else
    None. Called during photo enrichment, before falling back to a fresh
    Places/Unsplash lookup. lat/lng and the fact fields can be None/empty
    even when photo_url is set, for rows saved before those columns existed
    (see the stop_cache migration) — callers already treat empty facts as
    "nothing to show".
    """
    key = _stop_cache_key(city, stop_name)
    with _conn() as conn:
        row = conn.execute(
            """SELECT photo_url, maps_url_override, lat, lng, place_type, address,
                      area_label, opening_hours_weekly_json, rating, user_rating_count,
                      price_level, is_free, is_likely_paid
               FROM stop_cache WHERE cache_key = ?""",
            (key,),
        ).fetchone()
    if not row or not row["photo_url"]:
        return None
    return {
        "photo_url": row["photo_url"],
        "maps_url_override": row["maps_url_override"] or "",
        "lat": row["lat"],
        "lng": row["lng"],
        "place_type": row["place_type"] or "",
        "address": row["address"] or "",
        "area_label": row["area_label"] or "",
        "opening_hours_weekly": json.loads(row["opening_hours_weekly_json"] or "[]"),
        "rating": row["rating"] or 0.0,
        "user_rating_count": row["user_rating_count"] or 0,
        "price_level": row["price_level"] or "",
        # task 13: NULL on a row never classified for is_free (saved before
        # task 13, or by a caller that passed no facts) — callers already
        # treat a missing/False is_free as "don't show the Free label",
        # same as any other unknown fact.
        "is_free": bool(row["is_free"]) if row["is_free"] is not None else False,
        # task 13 follow-up: same NULL-safe pattern for is_likely_paid —
        # missing/False means "don't show the ticket button either"
        # (the whole point of the three-state fix: unknown is neither).
        "is_likely_paid": bool(row["is_likely_paid"]) if row["is_likely_paid"] is not None else False,
    }


def upsert_stop_cache(
    city: str,
    stop_name: str,
    photo_url: str,
    maps_url_override: str = "",
    lat: float | None = None,
    lng: float | None = None,
    facts: dict | None = None,
) -> None:
    """
    Saves/updates one stop's photo+address+facts for reuse in future routes
    for the same city. `facts` is a dict shaped like places._facts_from_place
    (place_type, address, area_label, opening_hours_weekly, rating,
    user_rating_count, price_level, is_free, is_likely_paid) — omitted/
    None leaves those columns at their existing/default values rather
    than wiping them, so callers that don't have facts handy (e.g. an
    admin manually overriding just a photo) don't accidentally blank out
    facts saved by an earlier, fact-aware call. is_free and
    is_likely_paid (task 13 / its follow-up) use facts.get(...) rather
    than an `in facts` check, so they behave the same way: absent from
    the dict (None) preserves whatever was already cached, same as every
    other field here, instead of overwriting a real classification with
    "unknown".
    """
    if not stop_name or not photo_url:
        return
    facts = facts or {}
    is_free_value = facts.get("is_free")
    is_free_param = None if is_free_value is None else (1 if is_free_value else 0)
    is_likely_paid_value = facts.get("is_likely_paid")
    is_likely_paid_param = None if is_likely_paid_value is None else (1 if is_likely_paid_value else 0)
    key = _stop_cache_key(city, stop_name)
    with _conn() as conn:
        conn.execute(
            """INSERT INTO stop_cache (
                   cache_key, city, stop_name, photo_url, maps_url_override, updated_at,
                   lat, lng, place_type, address, area_label, opening_hours_weekly_json,
                   rating, user_rating_count, price_level, is_free, is_likely_paid
               )
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(cache_key) DO UPDATE SET
                   photo_url = excluded.photo_url,
                   maps_url_override = excluded.maps_url_override,
                   updated_at = excluded.updated_at,
                   lat = COALESCE(excluded.lat, stop_cache.lat),
                   lng = COALESCE(excluded.lng, stop_cache.lng),
                   place_type = CASE WHEN excluded.place_type != '' THEN excluded.place_type ELSE stop_cache.place_type END,
                   address = CASE WHEN excluded.address != '' THEN excluded.address ELSE stop_cache.address END,
                   area_label = CASE WHEN excluded.area_label != '' THEN excluded.area_label ELSE stop_cache.area_label END,
                   opening_hours_weekly_json = CASE WHEN excluded.opening_hours_weekly_json != '[]' THEN excluded.opening_hours_weekly_json ELSE stop_cache.opening_hours_weekly_json END,
                   rating = CASE WHEN excluded.rating != 0 THEN excluded.rating ELSE stop_cache.rating END,
                   user_rating_count = CASE WHEN excluded.user_rating_count != 0 THEN excluded.user_rating_count ELSE stop_cache.user_rating_count END,
                   price_level = CASE WHEN excluded.price_level != '' THEN excluded.price_level ELSE stop_cache.price_level END,
                   is_free = COALESCE(excluded.is_free, stop_cache.is_free),
                   is_likely_paid = COALESCE(excluded.is_likely_paid, stop_cache.is_likely_paid)""",
            (
                key, city, stop_name, photo_url, maps_url_override or "", datetime.utcnow().isoformat(),
                lat, lng,
                facts.get("place_type", "") or "",
                facts.get("address", "") or "",
                facts.get("area_label", "") or "",
                json.dumps(facts.get("opening_hours_weekly") or []),
                facts.get("rating", 0) or 0.0,
                facts.get("user_rating_count", 0) or 0,
                facts.get("price_level", "") or "",
                is_free_param,
                is_likely_paid_param,
            ),
        )


# ── GetYourGuide live location-resolve cache (Correction 2, 2026-11-30) ────
# For a city outside the hand-verified GYG_LOCATIONS map in index.html, the
# backend resolves it live via GYG's own official widget search (see
# places.resolve_gyg_location) and the result — found or not — is cached
# here so the same city is never looked up twice. Unlike stop_cache this
# never expires: a genuinely-found city page isn't going to stop existing,
# and a genuinely-unfindable one isn't going to start (if GYG adds a page
# for it later, a direct edit to this table or a cleared row is the way to
# pick that up, not an automatic expiry).

def get_gyg_location_cache(city_key: str) -> tuple[bool, str | None]:
    """
    Returns (found, url). found=False means this city has never been
    resolved — the caller should call GYG's widget and then save_* the
    result. found=True + url=None means it WAS already looked up and GYG
    had no confident match — the caller should skip the live lookup
    entirely and just report "no GetYourGuide link" again.
    """
    with _conn() as conn:
        row = conn.execute(
            "SELECT url FROM gyg_location_cache WHERE city_key = ?",
            (city_key,),
        ).fetchone()
    if row is None:
        return False, None
    return True, row["url"]


def save_gyg_location_cache(city_key: str, url: str | None) -> None:
    """Saves a resolved (or confirmed-not-found, url=None) GYG location lookup."""
    with _conn() as conn:
        conn.execute(
            """INSERT INTO gyg_location_cache (city_key, url, resolved_at)
               VALUES (?, ?, ?)
               ON CONFLICT(city_key) DO UPDATE SET
                   url = excluded.url,
                   resolved_at = excluded.resolved_at""",
            (city_key, url, datetime.utcnow().isoformat()),
        )


# ── Build Your Own Trip candidate cache — by (city, budget) ────────────────
# The broad Places search + AI curation pass (trip_builder.py) that builds a
# destination's candidate attraction list is a paid, several-second
# operation — cache the result per (city, budget tier) so the same
# combination isn't re-fetched/re-curated on every visitor. Expiry (rather
# than caching forever) accounts for Places data drifting over time
# (closures, new attractions) without needing a manual cache-clear.

def _activity_types_cache_key(activity_types: list[str] | None) -> str:
    """Canonical form of an activity_types list for cache keys: sorted, comma-joined, lowercase slugs. Empty/None -> ''."""
    if not activity_types:
        return ""
    return ",".join(sorted({t.strip().lower() for t in activity_types if t and t.strip()}))


def _trip_cache_key(city: str, budget: str, activity_types: list[str] | None = None) -> str:
    return f"{(city or '').strip().lower()}|{(budget or '').strip().lower()}|{_activity_types_cache_key(activity_types)}"


def get_trip_candidates_cache(city: str, budget: str, activity_types: list[str] | None = None) -> list[dict] | None:
    """
    Returns the cached candidate list (list of TripCandidate-shaped dicts)
    for this (city, budget, activity_types) combination, or None if
    there's no cache entry or it has expired. activity_types=None/[] means
    the plain attractions-only search — unchanged from before this
    parameter existed.
    """
    key = _trip_cache_key(city, budget, activity_types)
    with _conn() as conn:
        row = conn.execute(
            "SELECT candidates_json, expires_at FROM trip_candidates_cache WHERE cache_key = ?",
            (key,),
        ).fetchone()
    if not row:
        return None
    if row["expires_at"] < datetime.utcnow().isoformat():
        return None  # expired — caller will re-fetch and overwrite
    return json.loads(row["candidates_json"])


def save_trip_candidates_cache(city: str, budget: str, candidates: list[dict],
                                activity_types: list[str] | None = None, ttl_days: int = 30) -> None:
    """Saves/overwrites the candidate list cached for this (city, budget, activity_types) combination."""
    key = _trip_cache_key(city, budget, activity_types)
    activity_types_str = _activity_types_cache_key(activity_types)
    now = datetime.utcnow()
    expires_at = now + timedelta(days=ttl_days)
    with _conn() as conn:
        conn.execute(
            """INSERT INTO trip_candidates_cache
               (cache_key, city, budget, activity_types, candidates_json, created_at, expires_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(cache_key) DO UPDATE SET
                   candidates_json = excluded.candidates_json,
                   created_at = excluded.created_at,
                   expires_at = excluded.expires_at""",
            (key, city, budget, activity_types_str, json.dumps(candidates, ensure_ascii=False), now.isoformat(), expires_at.isoformat()),
        )
    print(f"[DB] Cached {len(candidates)} trip candidate(s) for {city} / {budget} "
          f"(activity_types={activity_types_str or 'none'}, expires {expires_at.date()})")


# ── Build Your Own Trip hotel cache — by (city, budget, rough location) ────
# The hotel search (places.search_hotels_near) is anchored to the centroid
# of whichever attractions the traveler selected — a slightly different
# centroid from a similar selection shouldn't force a fresh Places search,
# so the cache key rounds the location to a coarse grid (~1.1km per 0.01°)
# rather than keying on the exact float coordinates.

_HOTEL_CACHE_LOCATION_PRECISION = 2  # decimal degrees ≈ 1.1km grid cells


def _round_location(lat: float, lng: float) -> tuple[float, float]:
    return (round(lat, _HOTEL_CACHE_LOCATION_PRECISION), round(lng, _HOTEL_CACHE_LOCATION_PRECISION))


def _trip_hotel_cache_key(city: str, budget: str, lat: float, lng: float) -> str:
    r_lat, r_lng = _round_location(lat, lng)
    return f"{(city or '').strip().lower()}|{(budget or '').strip().lower()}|{r_lat}|{r_lng}"


def get_trip_hotel_cache(city: str, budget: str, lat: float, lng: float) -> dict | None:
    """
    Returns the cached hotel recommendation dict for this (city, budget,
    rough location) combination. A genuine "no qualifying hotel found"
    result is cached too (as {}), so a real miss isn't re-searched on every
    request either — callers should treat {} as "cached, no hotel" and
    only None as "not cached / expired, go search again".
    """
    key = _trip_hotel_cache_key(city, budget, lat, lng)
    with _conn() as conn:
        row = conn.execute(
            "SELECT hotel_json, expires_at FROM trip_hotel_cache WHERE cache_key = ?",
            (key,),
        ).fetchone()
    if not row:
        return None
    if row["expires_at"] < datetime.utcnow().isoformat():
        return None  # expired — caller will re-fetch and overwrite
    return json.loads(row["hotel_json"]) if row["hotel_json"] else {}


def save_trip_hotel_cache(city: str, budget: str, lat: float, lng: float, hotel: dict | None, ttl_days: int = 30) -> None:
    """Saves/overwrites the hotel recommendation cached for this (city, budget, rough location). `hotel=None` caches a "no hotel found" result."""
    key = _trip_hotel_cache_key(city, budget, lat, lng)
    r_lat, r_lng = _round_location(lat, lng)
    now = datetime.utcnow()
    expires_at = now + timedelta(days=ttl_days)
    with _conn() as conn:
        conn.execute(
            """INSERT INTO trip_hotel_cache
               (cache_key, city, budget, lat, lng, hotel_json, created_at, expires_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(cache_key) DO UPDATE SET
                   hotel_json = excluded.hotel_json,
                   created_at = excluded.created_at,
                   expires_at = excluded.expires_at""",
            (key, city, budget, r_lat, r_lng,
             json.dumps(hotel, ensure_ascii=False) if hotel else "",
             now.isoformat(), expires_at.isoformat()),
        )
    print(f"[DB] Cached hotel for {city} / {budget} near ({r_lat}, {r_lng}) (expires {expires_at.date()})")


def _destination_photo_cache_key(destination: str) -> str:
    return (destination or "").strip().lower()


def get_destination_gallery_cache(destination: str, count: int) -> list[dict] | None:
    """
    Returns the cached gallery (list of {"url", "likes", "attribution"}
    dicts) for (destination, count), or None if there's no cache entry or
    it has expired. `count` is part of the key — a cached count=1 result
    can't correctly serve a count=5 request. An empty list IS a valid
    cached result (a destination Unsplash genuinely had nothing good for)
    — only None means "go fetch".
    """
    key = f"{_destination_photo_cache_key(destination)}|{count}"
    with _conn() as conn:
        row = conn.execute(
            "SELECT gallery_json, expires_at FROM destination_gallery_cache WHERE cache_key = ?",
            (key,),
        ).fetchone()
    if not row or row["expires_at"] < datetime.utcnow().isoformat():
        return None
    return json.loads(row["gallery_json"])


def save_destination_gallery_cache(destination: str, count: int, gallery: list[dict], ttl_days: int = 30) -> None:
    """Saves/overwrites the photo gallery cached for (destination, count)."""
    key = f"{_destination_photo_cache_key(destination)}|{count}"
    now = datetime.utcnow()
    expires_at = now + timedelta(days=ttl_days)
    with _conn() as conn:
        conn.execute(
            """INSERT INTO destination_gallery_cache
               (cache_key, destination, gallery_json, created_at, expires_at)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(cache_key) DO UPDATE SET
                   gallery_json = excluded.gallery_json,
                   created_at = excluded.created_at,
                   expires_at = excluded.expires_at""",
            (key, destination, json.dumps(gallery, ensure_ascii=False), now.isoformat(), expires_at.isoformat()),
        )
    print(f"[DB] Cached gallery for '{destination}' (count={count}, {len(gallery)} photos, expires {expires_at.date()})")


def get_car_rental_photo_cache(destination: str) -> dict | None:
    """
    Returns {"url": ..., "attribution": ... | None} cached for `destination`,
    or None if there's no cache entry or it has expired. url="" IS a valid
    cached "nothing found" result — only a None RETURN means "go fetch".
    """
    key = _destination_photo_cache_key(destination)
    with _conn() as conn:
        row = conn.execute(
            "SELECT photo_url, attribution_json, expires_at FROM car_rental_photo_cache WHERE cache_key = ?",
            (key,),
        ).fetchone()
    if not row or row["expires_at"] < datetime.utcnow().isoformat():
        return None
    attribution = json.loads(row["attribution_json"]) if row["attribution_json"] else None
    return {"url": row["photo_url"] or "", "attribution": attribution}


def save_car_rental_photo_cache(destination: str, url: str, attribution: dict | None, ttl_days: int = 30) -> None:
    """Saves/overwrites the car rental photo cached for `destination`. url="" caches a "nothing found" result."""
    key = _destination_photo_cache_key(destination)
    now = datetime.utcnow()
    expires_at = now + timedelta(days=ttl_days)
    with _conn() as conn:
        conn.execute(
            """INSERT INTO car_rental_photo_cache
               (cache_key, destination, photo_url, attribution_json, created_at, expires_at)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(cache_key) DO UPDATE SET
                   photo_url = excluded.photo_url,
                   attribution_json = excluded.attribution_json,
                   created_at = excluded.created_at,
                   expires_at = excluded.expires_at""",
            (key, destination, url or "",
             json.dumps(attribution, ensure_ascii=False) if attribution else None,
             now.isoformat(), expires_at.isoformat()),
        )
    print(f"[DB] Cached car rental photo for '{destination}' (expires {expires_at.date()})")


def get_destination_country_cache(destination: str) -> dict | None:
    """
    Returns {"name": ..., "code": ...} cached for `destination`, or None if
    there's no cache entry or it has expired. An unresolved destination IS
    a valid cached result ({"name": "", "code": ""}) — only a None RETURN
    means "go resolve it for real". Shares the same cache_key normalization
    (_destination_photo_cache_key) as the other destination-level caches
    above, keyed on destination name alone (not budget/activity_types).
    """
    key = _destination_photo_cache_key(destination)
    with _conn() as conn:
        row = conn.execute(
            "SELECT country_name, country_code, expires_at FROM destination_country_cache WHERE cache_key = ?",
            (key,),
        ).fetchone()
    if not row or row["expires_at"] < datetime.utcnow().isoformat():
        return None
    return {"name": row["country_name"] or "", "code": row["country_code"] or ""}


def save_destination_country_cache(destination: str, country: dict, ttl_days: int = 36500) -> None:
    """
    Saves/overwrites the country cached for `destination`. country={"name":
    "", "code": ""} caches a "couldn't resolve" result too, so an
    unresolvable destination isn't re-queried on every single request.
    ttl_days defaults to effectively-permanent (~100 years, same precedent
    as save_month_destinations_cache) — a destination's real country isn't
    the kind of fact that goes stale.
    """
    key = _destination_photo_cache_key(destination)
    now = datetime.utcnow()
    expires_at = now + timedelta(days=ttl_days)
    with _conn() as conn:
        conn.execute(
            """INSERT INTO destination_country_cache
               (cache_key, destination, country_name, country_code, created_at, expires_at)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(cache_key) DO UPDATE SET
                   country_name = excluded.country_name,
                   country_code = excluded.country_code,
                   created_at = excluded.created_at,
                   expires_at = excluded.expires_at""",
            (key, destination, (country or {}).get("name", ""), (country or {}).get("code", ""),
             now.isoformat(), expires_at.isoformat()),
        )
    print(f"[DB] Cached country for '{destination}': {(country or {}).get('code') or '(unresolved)'}")


def get_month_destinations_cache(month: str) -> list[dict] | None:
    """
    Returns the cached destinations list for `month`, or None if there's
    no cache entry or it has expired. An empty list IS a valid cached
    result (the AI call failed and returned nothing) — only None means
    "go generate".

    Versioned cache-key prefix, bumped each time generate_month_calendar's
    output shape/logic changes enough that old cached rows would be wrong
    to keep serving for their remaining ~6-month TTL — a manual prod DB
    wipe would otherwise be needed instead. The `month` column itself is
    untouched (still the plain month name), only cache_key carries the
    version tag.
      "v2:" (2026-09-12) — added the per-destination "region" field.
      "v3:" (2026-09-12, same day) — replaced the single whole-year call
      + strict "every destination unique all year" rule with one call
      PER REGION and a per-(month,region) cap that allows a destination
      to legitimately repeat across months. Confirmed live the "v2"
      design's global uniqueness rule was starving later months (Jan-May
      hit the 10/month target every time, Oct/Nov/Dec fell to the
      emergency floor of 3) — see generate_month_calendar's docstring.
      "v4:" (2026-09-12, same day) — the "v3" rollout's own first
      regeneration got hit by several concurrent cold-cache requests
      (manual verification checks, back to back) each racing their own
      full 6-region regeneration; whichever finished last won the save,
      and it was missing entire regions (a November with no Europe pick
      at all, despite the prompt's own Christmas-markets example) because
      some of ITS OWN 6 region calls failed under the added concurrent
      Anthropic load. main.py's get_month_destinations now serializes
      regeneration with a lock so this can't recur.
      "v5:" (2026-09-12, same day) — even with the lock (one clean,
      solo regeneration, no concurrency), 2 of the 6 per-region calls
      still came back empty for every month (confirmed live twice:
      once losing Europe/Asia/Africa/North America, once losing Asia/
      Africa specifically) — a burst-rate-limit pattern from firing 6
      Anthropic calls back to back with no spacing, compounded by the
      old code giving up on a region permanently after one failure.
      generate_month_calendar() now spaces calls out and retries a
      failed one once before giving up — this bump clears the
      incomplete "v4" save from before that existed.
      "v6:" (2026-09-12, same day) — temporary diagnostic bump, since
      superseded by "v7" below; the X-Debug-Region-Errors response header
      and _last_generation_errors it relied on have been removed now that
      the real cause is confirmed and fixed.
      "v7:" (2026-09-13/14) — the real fixes, found via several local
      runs against the live API:
      1) every region except Oceania was hitting max_tokens=4000 and
      getting cut off mid-JSON-string every single time (not
      rate-limiting — retrying the same over-budget request just fails
      the same way twice).
      2) the prompt's own "max 3x/year" repeat rule turned out to not be
      reliably followed at all (one destination showed up in all 12
      months in a test run) — now enforced in code at the end of
      generate_month_calendar() instead of trusted to the prompt alone.
      3) fixing #2 alone just thinned out later months with no
      replacement, since each region+month's raw candidate list was
      already trimmed to TARGET_PER_REGION_MONTH before the cap ran —
      selection and the cap now happen together so a capped-out pick can
      be backfilled from further down that same raw list.
      4) the prompt asks for 15 raw candidates/month now (was "10-12",
      but the model was defaulting to exactly 10 regardless) so there's
      real headroom for #3's backfill to draw on; max_tokens raised to
      16000 to match. Confirmed live 2/6 regions (Asia, Africa) were
      recycling a tiny ~26-destination shortlist across the whole year
      instead of genuinely varying by month — added explicit prompt
      guidance against that, confirmed live it raised Asia's unique
      destination count from 26 to 120 across the year.
      "v8:" (2026-11-06) — the prompt had no rule against inventing a
      holiday/event or getting its month wrong. Confirmed live in
      October's cached results: Tet (Vietnam's Lunar New Year, actually
      late Jan/Feb) attributed to Vietnam in October, and a Vendimia
      grape-harvest festival attributed to Germany. Added an explicit
      factual-accuracy section to the prompt (no invented events, a
      named event's month must be correct, fall back to a plain
      seasonal reason when unsure) — bump clears the pre-fix "v7" rows.
      "v9:" (2026-11-06, same day) — "v8"'s softer "name it if you're
      confident and double-check the month" rule still wasn't enough:
      a spot-check of the v8 output found a FESPACO film-festival reason
      attached to the wrong month (April; FESPACO is really late Feb/
      early March) and a Serengeti wildebeest-calving reason attached to
      April, weeks after the real Jan-March peak. Per Gerry's decision,
      the rule is now categorical rather than confidence-based: NO named
      festival/holiday/human-organized event, for any destination, ever
      (not just "only when unsure") — reasons are seasonal only (weather,
      crowds, prices) or a genuine natural phenomenon described in general
      terms and only when its timing for that place is unambiguously
      well-known, never a narrow/specific peak-timing claim. Bump clears
      the pre-fix "v8" rows.
      "v10:" (2026-11-06, same day) — "v9"'s categorical ban on named
      events still left the model free to judge natural phenomena on its
      own "confidence", and that's exactly where the next confirmed error
      showed up: a Pretoria jacaranda-bloom reason placed in June (South
      African winter) when the real bloom is Oct-Nov. Per Gerry's final
      decision for this feature, the model no longer gets to use its own
      judgment about event OR phenomenon factuality at all: natural
      phenomena are banned outright (not just "only when well-known"),
      and a named event may ONLY be cited from ai_analyzer's new
      _VERIFIED_EVENTS_LIST — a short, hand-built, source-checked list —
      in one of that event's listed months. This data is also now
      intended to be generated once, manually verified in full (all 12
      months, every entry), and then left alone — see
      save_month_destinations_cache's ttl_days default below and
      main.py's /admin/regenerate-month-calendar (the only remaining way
      to regenerate it; GET /destinations/by-month no longer auto-
      regenerates on a miss). Bump clears the pre-fix "v9" rows.
      "v11:" (2026-11-06, same day) — a real v10 generation was audited
      in full (all 595 entries, not a spot-check) and the "trust the
      prompt" approach failed again, at real scale: 51 entries named a
      banned natural phenomenon anyway (aurora, wildebeest calving/
      migration, bloom/blossom, autumn foliage, coral spawning, whale
      season, migratory birds) despite the prompt's categorical "never,
      ever" wording; Gion Matsuri was cited for June even though the
      model's own text admitted "begins in July"; two events not on the
      list at all were invented ("Brisbane Festival", "Auckland
      Anniversary Day"); and ~15 entries put an event's own name in the
      destination field instead of a real place ("Thanksgiving, USA
      nationwide"). Per Gerry: a prompt rule alone is no longer trusted
      for this feature at all. generate_month_calendar() now gets
      STRUCTURED output (destination / reason_type / event_id /
      reason_detail) and independently re-validates every entry in code
      — a code-level natural-phenomenon keyword filter with synonyms
      (ai_analyzer._BANNED_PHENOMENON_RE), an event_id looked up against
      ai_analyzer._VERIFIED_EVENTS (month + location checked in code,
      display name/text always inserted by code, never the model's own
      words), and a Google Places check that the destination itself
      resolves to a real place (places.destination_is_real_place) — see
      that function's docstring and generate_month_calendar's updated
      one for the full list. Target per region/month also lowered from
      10 to 4 (ai_analyzer.TARGET_PER_REGION_MONTH) — smaller but fully
      validated beats larger and partly wrong. Bump clears the pre-fix
      "v10" rows (the ones with the confirmed errors above).
      No "v12:" bump (Nov 2026, same week): Gerry's required manual
      read-through of the full v11 generation (257 entries) found 5 more
      bad ones — 1 phenomenon-filter evasion, 4 filed under the wrong
      continent (see ai_analyzer/places' new destination_matches_region
      and the widened _BANNED_PHENOMENON_RE, added for any FUTURE
      regeneration) — but per Gerry's explicit decision this round is
      hand-patched directly in place (main.py's one-time
      /admin/patch-v11-month-cache) rather than regenerated, so the key
      stays "v11:" even though 2 more code-level checks now exist than
      existed when this data was actually generated.
    """
    key = "v11:" + month.strip().lower()
    with _conn() as conn:
        row = conn.execute(
            "SELECT destinations_json, expires_at FROM month_destinations_cache WHERE cache_key = ?",
            (key,),
        ).fetchone()
    if not row or row["expires_at"] < datetime.utcnow().isoformat():
        return None
    return json.loads(row["destinations_json"])


def save_month_destinations_cache(month: str, destinations: list[dict], ttl_days: int = 36500) -> None:
    """
    Saves/overwrites the destinations list cached for `month`.

    v10 (2026-11-06): TTL changed from 180 days to effectively permanent
    (~100 years) — per Gerry's decision, this data is now generated once
    against the verified-events whitelist, manually checked in full, and
    then deliberately left alone; it should never silently expire and
    regenerate on its own. See get_month_destinations_cache's docstring
    and main.py's /admin/regenerate-month-calendar, the only remaining
    way this ever gets regenerated (an explicit admin call, never a
    cache-miss side effect).

    v11 (2026-11-06, same day): key bumped alongside
    get_month_destinations_cache's — see that docstring's "v11:" entry.
    ttl_days unchanged (still effectively permanent).

    See get_month_destinations_cache's docstring for why the cache key
    (not the stored `month` value) carries a version prefix.
    """
    key = "v11:" + month.strip().lower()
    now = datetime.utcnow()
    expires_at = now + timedelta(days=ttl_days)
    with _conn() as conn:
        conn.execute(
            """INSERT INTO month_destinations_cache
               (cache_key, month, destinations_json, created_at, expires_at)
               VALUES (?, ?, ?, ?, ?)
               ON CONFLICT(cache_key) DO UPDATE SET
                   destinations_json = excluded.destinations_json,
                   created_at = excluded.created_at,
                   expires_at = excluded.expires_at""",
            (key, month, json.dumps(destinations, ensure_ascii=False), now.isoformat(), expires_at.isoformat()),
        )
    print(f"[DB] Cached {len(destinations)} destination(s) for month '{month}' (expires {expires_at.date()})")


# ── Custom-built trips (Build Your Own Trip Phase D: save + share) ─────────
# Separate table from `itineraries` on purpose — a custom trip has no
# video/URL, no troll-filter/quality-check history, and no approval
# workflow, so forcing it into the same table would mean a lot of
# always-empty columns. Keyed by a short random slug (not the sequential
# rowid) so a shared link can't be enumerated to browse other people's
# trips. No auth/ownership check anywhere here — matches the rest of the
# site, which has no user accounts at all.

def _generate_trip_slug() -> str:
    """8 URL-safe characters (6 random bytes) — short, shareable, not sequential/guessable."""
    return secrets.token_urlsafe(6)


def save_custom_trip(destination: str, days: int, people: int, budget: str,
                      selected_attractions: list[dict], itinerary: Itinerary,
                      slug: str | None = None) -> str:
    """
    Saves a custom-built trip (from /trip/build) and returns its slug.

    Pass `slug` to update an existing saved trip IN PLACE (the edit flow:
    GET /trip/{slug}/edit-state to reopen the builder pre-filled, rebuild
    via /trip/build, then save again with the same slug) — the same slug
    is returned. If that slug doesn't actually exist (e.g. a stale/typo'd
    value), this falls back to inserting a new row under it rather than
    raising, since there's no ownership model to violate here anyway.

    Omit `slug` (or pass None) to save a brand-new trip under a freshly
    generated one.
    """
    now = datetime.utcnow().isoformat()
    itinerary_json = json.dumps(itinerary.model_dump(), ensure_ascii=False)
    attractions_json = json.dumps(selected_attractions, ensure_ascii=False)

    with _conn() as conn:
        if slug:
            cur = conn.execute(
                """UPDATE custom_trips
                   SET destination = ?, days = ?, people = ?, budget = ?,
                       selected_attractions_json = ?, itinerary_json = ?, updated_at = ?
                   WHERE slug = ?""",
                (destination, days, people, budget, attractions_json, itinerary_json, now, slug),
            )
            if cur.rowcount > 0:
                print(f"[DB] Updated custom trip '{slug}' ({destination})")
                return slug
            final_slug = slug  # given but not found — save fresh under it instead of erroring
        else:
            final_slug = _generate_trip_slug()
            while conn.execute("SELECT 1 FROM custom_trips WHERE slug = ?", (final_slug,)).fetchone():
                final_slug = _generate_trip_slug()

        conn.execute(
            """INSERT INTO custom_trips
               (slug, destination, days, people, budget, selected_attractions_json,
                itinerary_json, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (final_slug, destination, days, people, budget, attractions_json, itinerary_json, now, now),
        )
    print(f"[DB] Saved custom trip '{final_slug}' ({destination})")
    return final_slug


def get_custom_trip(slug: str) -> dict | None:
    """
    Returns {"slug", "destination", "days", "people", "budget",
    "selected_attractions", "itinerary", "created_at", "updated_at"} for a
    saved custom trip, or None if the slug doesn't exist. "itinerary" and
    "selected_attractions" are returned as plain dicts/lists (already
    json.loads'd) — ready for Itinerary(**...) / TripCandidate(**...).
    """
    with _conn() as conn:
        row = conn.execute("SELECT * FROM custom_trips WHERE slug = ?", (slug,)).fetchone()
    if not row:
        return None
    return {
        "slug": row["slug"],
        "destination": row["destination"],
        "days": row["days"],
        "people": row["people"],
        "budget": row["budget"],
        "selected_attractions": json.loads(row["selected_attractions_json"]),
        "itinerary": json.loads(row["itinerary_json"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def cache_stops_from_itinerary(destination: str, itinerary: Itinerary) -> None:
    """
    Bulk-saves every stop's current photo+address+facts into the cache —
    called whenever an admin saves edits or approves a route, since that's
    the signal that the photos/facts in it (at least the ones worth
    keeping) are good. Cheap no-op for stops with no photo set.
    """
    city = (destination or "").split(",")[0].strip()
    for day in itinerary.days:
        for stop in day.stops:
            upsert_stop_cache(
                city,
                stop.name,
                stop.photo_url,
                getattr(stop, "maps_url_override", ""),
                lat=getattr(stop, "lat", None),
                lng=getattr(stop, "lng", None),
                facts={
                    "place_type": getattr(stop, "place_type", ""),
                    "address": getattr(stop, "address", ""),
                    "area_label": getattr(stop, "area_label", ""),
                    "opening_hours_weekly": getattr(stop, "opening_hours_weekly", []),
                    "rating": getattr(stop, "rating", 0.0),
                    "user_rating_count": getattr(stop, "user_rating_count", 0),
                    "price_level": getattr(stop, "price_level", ""),
                    "is_free": getattr(stop, "is_free", False),
                    "is_likely_paid": getattr(stop, "is_likely_paid", False),
                },
            )
