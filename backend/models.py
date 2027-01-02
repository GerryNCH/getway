"""
models.py — Shared Pydantic schemas used across all modules.
"""
from pydantic import BaseModel
from typing import Optional


class UnsplashAttribution(BaseModel):
    """
    Required by Unsplash's API guidelines whenever a photo they returned is
    displayed: the photographer's name + profile link, and a link to the
    photo's own Unsplash page. Only set when a photo actually came from
    Unsplash — Google Places photos use a different license and don't need
    this.
    """
    photographer_name: str = ""
    photographer_url: str = ""
    unsplash_url: str = ""


class Stop(BaseModel):
    name: str
    category: str        # hotel | sight | food | activity | beach | village
    description: str
    tip: str = ""  # legacy single-tip field — kept for backward compatibility
                    # with every itinerary saved before Dec 30 2026 (see
                    # `tips` below). Never written to by new admin edits;
                    # still read as a fallback when `tips` is empty.
    tips: list[str] = []  # Dec 30 2026 (Gerry: "2-3 съвета на спирка, не
                    # само един") — the admin editor's "+ Add tip" list.
                    # Effective tips for display = `tips` if non-empty,
                    # else `[tip]` if `tip` is set, else none — see
                    # index.html/admin.html's stopTipsEffective().
    photo_url: str = "" # Google Places photo or empty string
    photo_is_fallback: bool = False  # True when photo_url came from the
                                       # generic category search (e.g. "city
                                       # adventure activity") rather than a
                                       # confident name-based match — flagged
                                       # in the admin panel so it's clear
                                       # which photos most need a manual look.
    photo_attribution: Optional[UnsplashAttribution] = None  # set only when
                                                               # photo_url came from Unsplash
    is_specific_name: bool = True  # False = AI couldn't confirm a real named
                                    # property/place — `name` is a generic
                                    # description, not a specific match.
                                    # Defaults True so cached itineraries
                                    # generated before this field existed
                                    # keep their old (assumed-specific) behavior.
    is_sit_down_restaurant: bool = True  # "food" stops only (Oct 23 sprint
                                    # item 11): False = a market, food hall,
                                    # food stand/stall, or similar — there's
                                    # no table to reserve, so the frontend
                                    # shows "Open in Maps" instead of
                                    # "Reserve a table" for these. Defaults
                                    # True (restaurant/café/bar) so cached
                                    # itineraries from before this field
                                    # existed keep today's existing behavior.
                                    # Meaningless for any non-"food" category.
    booking_url: str = ""  # Affiliate/booking link generated server-side in
                            # ai_analyzer.py: Booking.com (via CJ affiliate)
                            # for hotel stops, Google Maps search for food
                            # stops. Empty string for itineraries cached
                            # before this field existed — frontend falls
                            # back to building its own (non-affiliate) link.
    expedia_url: str = ""  # Expedia affiliate link (Travel Creator Program),
                            # hotel stops only. Empty for non-hotel stops and
                            # for itineraries cached before this field existed.
    property_type: str = ""  # Hotel stops only, e.g. "Boutique Hotel",
                               # "Beach Resort", "Guesthouse" — the AI's own
                               # read of the property's style from what's
                               # visible. Deliberately NOT a numeric rating
                               # (e.g. "8.9 Excellent") — we have no access to
                               # real Booking.com review scores, and inventing
                               # one would be showing a fabricated number as
                               # if it were a genuine guest rating.
    area_label: str = ""  # Neighbourhood/area, e.g. "Old Town", "Beachfront"
                            # — Oct 2026 task 8: now sourced from Google
                            # Places' addressComponents (a neighborhood/
                            # sublocality component) for EVERY stop, not
                            # just hotels, and never AI-guessed. "" when
                            # Places has no such component.
    on_screen_name: str = ""  # Dec 21 2026 fix (Gerry) — the exact text as
                            # it visibly appears ON SCREEN for this stop: a
                            # Google Maps pin/card screenshot, an on-screen
                            # name caption/label, or similar — transcribed
                            # VERBATIM (spelling, punctuation, diacritics),
                            # never paraphrased. Empty unless something
                            # was actually visible on screen — never filled
                            # from spoken narration/transcript alone, and
                            # never guessed. Used in PLACE OF `name` for the
                            # Places search query when present (see
                            # places.enrich_itinerary_with_photos) — an
                            # on-screen name is a far more reliable search
                            # term than the AI's own reading of the name
                            # (real bug: "Mary - Microforno e Gelateria",
                            # clearly visible in Monti, got written up by
                            # the AI as "Mary Micro Bar" and the vaguer
                            # name led Places to the wrong branch).
                            # `name` itself is untouched by this — it's
                            # still whatever reads best to a traveler.
                            #
                            # Dec 21 2026: an earlier version of this field
                            # (neighborhood_hint) tried to verify a stop's
                            # neighbourhood against what the creator's
                            # transcript named — reverted same day: a
                            # transcript's spoken neighbourhood name proved
                            # less reliable than what Places itself
                            # resolves (a real case: transcript said
                            # "Testaccio", the correct match was actually
                            # in Trastevere, confirmed on screen) — see
                            # _stop_location_is_plausible in places.py,
                            # distance-only now.
    place_type: str = ""  # Google's own human-readable category for this
                            # place (Places' primaryTypeDisplayName, e.g.
                            # "Art museum", "Italian restaurant") — task 8.
                            # "" when Places has no confident match for the
                            # stop or no API key configured.
    address: str = ""  # Google's formattedAddress for the matched place —
                         # task 8. "" when unmatched.
    opening_hours_weekly: list[str] = []  # Google's own 7-line weekly
                                            # schedule text (Places'
                                            # regularOpeningHours.weekdayDescriptions,
                                            # e.g. "Monday: 9:00 AM – 6:00 PM"),
                                            # verbatim — never reformatted or
                                            # summarized by us. Deliberately
                                            # NOT "open now" or "today's
                                            # hours": those go stale the
                                            # moment they're cached, so the
                                            # frontend computes them from
                                            # this weekly schedule at render
                                            # time instead (task 8). Empty
                                            # list when Places has no hours
                                            # for this place.
    rating: float = 0.0  # Places' own rating (0 when unmatched/unknown —
                           # the frontend must treat 0 as "no rating", not
                           # display it as a real 0-star score). Task 8.
    user_rating_count: int = 0  # Places' userRatingCount, paired with
                                  # rating above — task 8.
    price_level: str = ""  # Places' priceLevel, task 8: "Free" when Places
                             # reports PRICE_LEVEL_FREE; otherwise shown as
                             # €/€€/€€€/€€€€ symbols for food stops only
                             # (Gerry's call — Places has no real admission-
                             # fee field for attractions/museums, so this is
                             # never shown as a price for non-food stops).
                             # "" when Places has no price signal.
    transfer_note: str = ""  # How to get here relative to the hotel/previous
                               # stop, e.g. "Short walk from Old Town", "Boat
                               # transfer needed" — kept qualitative rather
                               # than inventing precise minutes the AI can't
                               # actually know. Empty when not confidently
                               # inferable.
    maps_url_override: str = ""  # Admin-set fallback for when Google's own
                                   # search can't resolve the auto-built
                                   # name+city query (e.g. small streets,
                                   # region-biased accounts). Accepts either
                                   # a full Google Maps URL (pasted directly
                                   # from the address bar after manually
                                   # finding the place) or a plain address —
                                   # the frontend uses it as-is if it starts
                                   # with "http", otherwise wraps it in a
                                   # Maps search URL. Empty = auto-built as
                                   # before.
    similar_hotel_is_real: bool = False  # Hotel stops only, and only when
                                           # is_specific_name is False. True
                                           # when places.py upgraded an
                                           # AI-written description (e.g.
                                           # "Beachfront resort, Cala Sant
                                           # Vicenç area") to an actual real,
                                           # bookable hotel found via Google
                                           # Places — so stop.name is now a
                                           # real property name, not a
                                           # generic description, and a real
                                           # "Book this hotel" link is
                                           # possible even though it's still
                                           # not confirmed as the exact one
                                           # shown in the video.
    lat: Optional[float] = None  # Stop coordinates for the route Map view
    lng: Optional[float] = None  # (Leaflet, index.html). Populated from
                                   # Google Places' geometry.location when
                                   # available — see places.py. None for
                                   # itineraries cached before this field
                                   # existed, or when Places couldn't
                                   # resolve the stop; the frontend hides
                                   # the Map view entirely for a day with
                                   # no stop coordinates rather than
                                   # showing a broken/empty map.
    is_free: bool = False  # Build Your Own Trip stops: carried through
                             # from TripCandidate.is_free. Video-extracted
                             # stops (Nov 2026, task 13): set by
                             # places._is_free_by_type from the same
                             # matched Places result used for place_type/
                             # price_level — see places._facts_from_place.
                             # Still False whenever Places had no confident
                             # match (is_specific_name=False, or no API
                             # key) — no equivalent classification is
                             # possible without a matched place. Means
                             # "confident free" ONLY — False is NOT
                             # "confident paid", just "not confident free"
                             # (see is_likely_paid below for that). The
                             # frontend shows a green "Free" label when
                             # this is true.
    is_likely_paid: bool = False  # Task 13 follow-up (Nov 2026, "three
                                    # states" fix): set by
                                    # places._is_likely_paid_by_type —
                                    # True only for a REAL paid-attraction
                                    # signal (museum/zoo/aquarium/etc. type,
                                    # a real non-free priceLevel, or a named
                                    # known-paid place), never just "is_free
                                    # was False". Confirmed live bug this
                                    # fixes: Villa Borghese Gardens and
                                    # Upper Barrakka Gardens are genuinely
                                    # free, is_free is correctly False for
                                    # them (name matches the "garden" rule,
                                    # which only means "uncertain", not
                                    # "paid"), but the OLD frontend logic
                                    # (`!stop.is_free` ⇒ show "Get tickets")
                                    # wrongly put a ticket button on them
                                    # anyway. The frontend now shows: Free
                                    # when is_free, "Get tickets" when
                                    # is_likely_paid, and neither label nor
                                    # button when both are false (genuinely
                                    # unsure — Gerry's rule: don't assert
                                    # either way).
    match_uncertain: bool = False  # Dec 23 2026 fix (Gerry: "Villa Medici
                                     # missing coordinates" led to finding
                                     # places._search_candidates_for_query's
                                     # fallback — when NO Places result
                                     # plausibly name-matches the stop,
                                     # Google's own top-ranked raw result is
                                     # used anyway rather than dropping the
                                     # stop's coordinates entirely). True
                                     # whenever a stop's photo/coordinates/
                                     # facts came from THAT fallback path —
                                     # a real risk of a wrong business
                                     # (confirmed live: "Mary" -> "Mary Rome
                                     # Apartment", an unrelated listing).
                                     # Always False for a normal confident
                                     # name match, and for itineraries
                                     # generated before this field existed.
                                     # Surfaced in the admin editor (⚠️
                                     # "check this place") and as an AI
                                     # Check issue — never shown to the
                                     # public site visitor.
    matched_google_name: str = ""  # The actual Google displayName that was
                                     # used, ONLY set alongside
                                     # match_uncertain=True — lets the admin
                                     # see at a glance what Google actually
                                     # matched this stop to, without having
                                     # to open Google Maps themselves first.
                                     # "" whenever match_uncertain is False.
    estimated_price: str = ""  # Build Your Own Trip stops only — carried
                                 # through from TripCandidate.estimated_price
                                 # (e.g. "€16"). Empty for video-extracted
                                 # stops and whenever unknown/free.
    is_full_day: bool = False  # Build Your Own Trip stops only — carried
                                 # through from TripCandidate.is_full_day.
                                 # Always False for video-extracted stops.


class DayPlan(BaseModel):
    day: int
    label: str
    stops: list[Stop]


class Comment(BaseModel):
    text: str
    username: str = ""
    likes: int = 0
    reply_count: int = 0
    avatar_url: str = ""
    created_at: str = ""


class Itinerary(BaseModel):
    destination: str
    duration: str
    days: list[DayPlan]
    source_url: str = ""  # original TikTok/Instagram clip URL — populated from
                            # the DB's `url` column so the frontend can always
                            # link back to the source video, regardless of
                            # which endpoint loaded the route.
    extra_source_urls: list[str] = []  # Dec 24 2026 round 10 (Gerry: "Маршрут
                            # от няколко видеа") — URLs of any OTHER same-
                            # creator videos whose stops were merged into
                            # this route via the admin's "Add stops from
                            # another video" picker. Public-facing (unlike
                            # the merged videos' transcripts, kept
                            # admin-dict-only — see database.save_route_transcript)
                            # because index.html's byline needs it to show
                            # "Built by GetWay from @handle's videos" (plural)
                            # once this has 1+ entries. Empty for every
                            # single-video route, which is still the vast
                            # majority.
    summary: str = ""  # 2-3 sentence intro: what makes the destination
                        # special + what this particular route covers.
                        # Empty for itineraries cached before this field
                        # existed.
    creator_handle: str = ""  # TikTok @handle of the video's creator, e.g.
                               # "@username" — populated from yt-dlp's
                               # "uploader" field right after generation
                               # (see main.py), or set manually in the
                               # admin panel. Shown as a profile link on
                               # the route page so creators get credited.
    price_category: str = ""  # "€" | "€€" | "€€€" — the AI's own estimate
                                # (see ai_analyzer.py), shown as a pill next
                                # to the destination title, same as the
                                # static Mallorca demo route.
    generation_cost_usd: float = 0.0  # Real $ cost of generating this route
                                        # (troll filter + Sonnet analysis),
                                        # computed from Anthropic's actual
                                        # token usage — not an estimate.
    hotel_banner_photo_url: str = ""  # Admin-editable photo for the generic
                                        # "Hotels in [city]" fallback banner
                                        # shown when no real hotel stop was
                                        # found in the video. Falls back to
                                        # the last gallery photo if empty.
    car_rental_recommended: bool = False  # AI-set (and admin-overridable):
                                            # true when the video itself
                                            # shows/mentions driving, or the
                                            # itinerary covers multiple towns
                                            # best reached by car. Shows a
                                            # "Rent a car" box under the
                                            # hotel box when true.
    car_rental_note: str = ""  # Short reason shown alongside the car
                                 # rental box, e.g. "This itinerary covers
                                 # several towns best explored by car."
    car_rental_photo_url: str = ""  # Destination-specific driving/road
                                      # photo for the "Rent a car" banner —
                                      # see places.get_car_rental_photo_unsplash.
                                      # Empty falls back to the frontend's
                                      # plain icon+gradient placeholder.
    car_rental_attribution: Optional[UnsplashAttribution] = None
    destination_country: str = ""  # Task 13 (Nov 2026, visa-by-country):
                                      # real country name resolved from
                                      # `destination` via Google Places —
                                      # see places.resolve_destination_country.
                                      # Empty when Places had no confident
                                      # match (destination didn't resolve,
                                      # or no country component) — not
                                      # just on routes generated before
                                      # this field existed.
    destination_country_code: str = ""  # ISO-3166-1 alpha-2 (e.g. "AT").
                                           # The frontend uses this (not the
                                           # name, more stable) to pick a
                                           # real per-country iVisa link —
                                           # see index.html's iVisaUrl.
    creator_joined: bool = False  # Phase 1 (Dec 2026, Gerry's consent
                                    # requirement): True only once the
                                    # video's creator has actually agreed
                                    # to be credited as having made this
                                    # guide themselves. Drives index.html's
                                    # "Map guide by @handle" (True) vs.
                                    # "Built by GetWay from @handle's
                                    # video" (False) wording — see
                                    # renderAiRoute. DEFAULT False for
                                    # every route, old and new, until
                                    # Gerry flips it per-route from the
                                    # admin panel — see
                                    # database.set_creator_joined / POST
                                    # /admin/set-creator-joined.
    is_private: bool = False  # Fix 4 (Dec 2026): True means this route is
                                # reachable only via its own direct link —
                                # excluded from the public library/search
                                # (GET /routes) and given a noindex tag on
                                # the frontend. Every brand-new Magic Box
                                # route starts True (see
                                # database.save_itinerary); an admin
                                # switches it off via POST
                                # /admin/make-public/{video_id} when ready
                                # to publish it widely. False (default) for
                                # every route saved before this field
                                # existed, i.e. unchanged/public, same as
                                # today.
    pipeline_version: str = ""  # Task 15 (Nov 2026, "Generate again"): which
                                   # build of the extraction pipeline produced
                                   # this route's CURRENT content — see
                                   # main.py's PIPELINE_VERSION. Lets the admin
                                   # panel show "generated with an old pipeline"
                                   # so Gerry can decide which routes are worth
                                   # a "Generate again". Blank on routes saved
                                   # before this field existed — not a sign of
                                   # anything wrong, just unknown.
    view_count: int = 0            # Times the route page has been opened
    affiliate_click_count: int = 0  # Times a Booking/Expedia/Airbnb link
                                      # was clicked from this route
    hero_photo_url: str = ""  # Best single photo for the destination
    hero_attribution: Optional[UnsplashAttribution] = None
    gallery_photo_urls: list[str] = []  # 4-5 photos for the hero gallery
    # Optional per element, NOT just Optional at the field level (like
    # hero_attribution above) — parallel to gallery_photo_urls, and one
    # entry can legitimately be None: places._get_destination_gallery_unsplash
    # falls back to a Google Places photo when Unsplash has nothing for a
    # destination, and that photo has no Unsplash attribution to show.
    # Bug (found Nov 2026): this was `list[UnsplashAttribution]` with no
    # Optional, so database.get_itinerary() crashed with a Pydantic
    # ValidationError for any route whose gallery included that fallback
    # photo — database.save_itinerary() already wrote `null` for it
    # correctly (see database._attr_to_dict), only the read-side type was
    # too strict. The frontend's renderUnsplashCredit() already treats a
    # falsy attribution as "no credit to show", so no data or JS change
    # needed — this one-line type widening is the whole fix.
    gallery_attributions: list[Optional[UnsplashAttribution]] = []
    comments: list[Comment] = []  # Real TikTok comments, fetched via Apify
                                   # (clockworks/tiktok-comments-scraper).
                                   # Empty for itineraries cached before this
                                   # field existed, or if the fetch failed
                                   # (non-fatal — see extractor.py).
    fun_fact: str = ""  # RETIRED (task 8, Oct 2026) — "curious facts"
                          # were removed site-wide: an "AI"-labeled fact
                          # that happens to be wrong isn't made true by the
                          # label. Nothing populates this anymore (the old
                          # ai_analyzer.generate_fun_fact and the Sonnet
                          # SYSTEM_PROMPT field it came from are both gone,
                          # as is the startup backfill/POST
                          # /admin/backfill-fun-facts that used to fill it).
                          # Field kept, always "", only so existing stored
                          # rows/DB columns don't need a migration to drop
                          # it — if facts are ever reintroduced, task 8's
                          # spec requires a cited source (e.g. Wikipedia)
                          # and a link, which this field has no room for
                          # anyway, so a reintroduction should use a new
                          # field rather than reviving this one.
    fun_facts: list[str] = []  # RETIRED (task 8, Oct 2026) — same removal
                                 # as fun_fact above, just the former
                                 # multi-fact version (ai_analyzer.
                                 # generate_fun_facts, also removed). Kept,
                                 # always [], for the same backward-compat
                                 # reason.
    travel_tips: list[str] = []  # 3-5 short, practical, destination-specific
                                   # tips — e.g. "Cash is still king outside
                                   # Amsterdam's centre" or "Check in AND
                                   # check out your OV-chipkaart or you're
                                   # charged the maximum fare." New routes
                                   # get it free from the same Sonnet call
                                   # (ai_analyzer.py's SYSTEM_PROMPT) or
                                   # Build Your Own Trip's dedicated Haiku
                                   # call (ai_analyzer.generate_travel_tips);
                                   # older routes are backfilled the same
                                   # way (main.py's startup task / POST
                                   # /admin/backfill-travel-tips). Empty
                                   # list until filled — the itinerary
                                   # page's "Tips & Tricks" section just
                                   # doesn't render. NOT retired — unlike
                                   # fun_fact/fun_facts above, Gerry's task
                                   # 8 instructions only targeted "curious
                                   # facts", not practical tips.


class RouteMeta(BaseModel):
    price_category: str = "€€"   # "€" | "€€" | "€€€"
    tags: list[str] = []          # most_popular | luxury | budget_friendly |
                                   # exotic | mountain | city | beach
    creator_handle: str = ""      # e.g. "@username"


class VisibilityIn(BaseModel):
    """
    Dec 23 2026 (Gerry) — the admin panel's single "Чернова / Само с линк
    / Публикуван" select, replacing 4 separate buttons (Approve, Hide,
    Make public, Make private) with one state. Maps to the two existing,
    still-independent underlying fields (see main.admin_set_visibility):
      draft      -> status="pending"
      link_only  -> status="approved", is_private=True
      published  -> status="approved", is_private=False
    Reject is deliberately NOT one of these three — it's a separate,
    soft-delete action (POST /admin/reject/{video_id}), kept as its own
    button because it means something different from a visibility level.
    """
    state: str   # "draft" | "link_only" | "published"


class CoverPhotoIn(BaseModel):
    """Dec 24 2026 round 10 (Gerry) — the admin panel's "Change cover photo" picker: one of the 6 candidates GET /admin/cover-photo-candidates returned, picked and sent back as-is."""
    url: str
    attribution: Optional[UnsplashAttribution] = None
    download_location: str = ""


class SourceVideoIn(BaseModel):
    """Dec 24 2026 round 10 (Gerry: "Маршрут от няколко видеа") — POST /admin/add-source-video/{video_id}: the second video's own URL, recorded on the route so the public byline can say "from @handle's videos" (plural)."""
    url: str


class AppendTranscriptIn(BaseModel):
    """Dec 24 2026 round 10 (Gerry: "Пази и транскриптите им за AI Check") — POST /admin/append-transcript/{video_id}: the merged video's transcript, appended (not overwritten) onto the route's existing transcript_text."""
    transcript_text: str
    source_url: str = ""


class SiteSettings(BaseModel):
    hero_slides: list[str] = []          # Homepage rotating background images
    featured_route_ids: list[str] = []    # Ordered video_ids to show on the
                                            # homepage grid; empty = show all
                                            # approved routes automatically
                                            # (original default behavior)


class ExtractRequest(BaseModel):
    url: str
    max_frames: int = 8


class ExtractResponse(BaseModel):
    itinerary: Itinerary
    source: str          # "cache" | "ai_generated"
    video_id: str = ""
    cached: bool = False


class ReviewCreate(BaseModel):
    video_id: str
    name: str
    title: str
    rating: int
    text: str


class Review(BaseModel):
    id: int
    video_id: str
    name: str
    title: str
    rating: int
    text: str
    created_at: str


class CreatorRequestCreate(BaseModel):
    """Dec 29 2026 — the gogetway.com/creators form's submit body. See database.save_creator_request."""
    name: str
    handle: str  # TikTok/Instagram @handle, as typed — not validated/resolved against the real platform
    email: str
    video_urls: list[str]  # 1-3 links, enforced in main.py (not here, so a clearer 400 message can be given)
    agreed_ownership: bool  # must be True — the form's required "I own these videos..." checkbox
    website: str = ""  # Honeypot (Gerry, Dec 29, before push: "Скрито поле... ако е
                        # попълнено, заявката се отхвърля тихо") — a real visitor
                        # never sees or fills this field (off-screen in creators.html,
                        # not display:none — see that file's comment for why); a bot
                        # that blindly fills every form field does. Left non-empty on
                        # purpose: see main.py's submit_creator_request for the silent-
                        # success handling.
    comment: str = ""  # Dec 29 2026 (Gerry, same day — "незадължително поле за
                        # коментар... Коментарът да се вижда в admin → Creator
                        # requests и в имейла"): optional free-text note, capped at
                        # 500 chars in main.py (the form's own maxlength is the same).


class CreatorRequest(BaseModel):
    id: int
    name: str
    handle: str
    email: str
    video_urls: list[str]
    status: str  # new | in_progress | sent
    created_at: str
    comment: str = ""


class CreatorRequestStatusIn(BaseModel):
    """Dec 29 2026 — the admin panel's 'Creator requests' tab status dropdown."""
    status: str


class ReviewsResponse(BaseModel):
    reviews: list[Review]
    average_rating: float = 0.0
    count: int = 0


# ── Build Your Own Trip (Phase A: candidate search) ─────────────────────────

class TripCandidate(BaseModel):
    name: str
    description: str
    category: str  # sight | food | activity | beach | village — same values
                    # as Stop.category; never "hotel" (hotels are handled
                    # separately, by locked logic — see trip_builder.py).
    photo_url: str = ""
    photo_ref: str = ""  # Places photo `name` token, captured for free at
                           # candidate-listing time (places.best_photo_name)
                           # when photo_url is left empty on purpose — Dec
                           # 2026 cost fix: the picker shows every surviving
                           # candidate, so we no longer download a real
                           # Google photo for each one here. main.py's
                           # build_trip() resolves photo_url from this ref,
                           # ONLY for whichever candidates the traveler
                           # actually selects. Round-trips unchanged through
                           # TripBuildRequest.selected_attractions since
                           # that's the same TripCandidate model.
    rating: float = 0.0
    user_rating_count: int = 0
    price_level: str = ""  # Google's raw Places priceLevel enum, e.g.
                             # "PRICE_LEVEL_MODERATE" — empty if Google has
                             # no price signal for this place. NOTE: a
                             # free-by-type place (see is_free below) also
                             # has price_level="" — Google doesn't set
                             # PRICE_LEVEL_FREE for parks/plazas/monuments,
                             # so price_level alone can't distinguish "free"
                             # from "no price data available". Use is_free
                             # for that.
    is_free: bool = False  # True = classified free by place type (park,
                             # plaza, outdoor monument, etc. — see
                             # trip_builder._is_free_by_type), regardless of
                             # what price_level says.
    place_type: str = ""  # Google's primaryTypeDisplayName — task 8, same
                            # as Stop.place_type.
    address: str = ""  # Google's formattedAddress — task 8.
    area_label: str = ""  # Neighbourhood/area from addressComponents —
                            # task 8, same as Stop.area_label.
    opening_hours_weekly: list[str] = []  # Google's own weekly schedule
                                            # text, verbatim — task 8, same
                                            # as Stop.opening_hours_weekly.
    lat: Optional[float] = None
    lng: Optional[float] = None
    is_famous: bool = False  # True = included regardless of budget tier
                               # (see trip_builder.fits_budget) because it's
                               # a must-see by rating x review count.
    section: str = "attraction"  # "attraction" | "activity" — which search
                                   # this candidate came from: the plain
                                   # destination-wide attraction search, or
                                   # one of the traveler's requested activity
                                   # types (places._ACTIVITY_TYPE_QUERY_TERMS).
                                   # Lets the checklist UI group results
                                   # instead of showing one flat list.
    estimated_price: str = ""  # Short human string, e.g. "€16" or "€10-15" —
                                 # the AI curation pass's own ballpark price
                                 # estimate for paid attractions/activities/
                                 # tours it has reasonably confident general
                                 # knowledge of (see trip_builder's
                                 # _CURATION_SYSTEM). Empty when free or when
                                 # the AI isn't confident enough to avoid a
                                 # misleading guess — NOT the same as
                                 # price_level (Google's own signal).
    is_full_day: bool = False  # True = the AI curation pass judged this a
                                 # major attraction that typically takes most
                                 # or all of a day to properly visit (a theme
                                 # park, a day-trip island, a big safari/
                                 # wildlife park, a major hike, a full-day
                                 # fjord/boat cruise). trip_builder.
                                 # group_into_days gives each of these its
                                 # OWN day rather than packing other stops
                                 # alongside it — same rule
                                 # ai_analyzer.py's video-extraction prompt
                                 # already applies to AI-generated routes.
    city_label: str = ""  # The actual city/locality from Places'
                            # addressComponents (NOT area_label above, which
                            # is deliberately a neighbourhood) — Dec 2026
                            # fix: for a country-wide destination (e.g.
                            # "China") the picker's candidates can span
                            # several distant cities with nothing on the
                            # card showing which is which, so a traveler
                            # picking "one nearby region" has no way to
                            # tell. Shown on each candidate card in the
                            # picker UI; "" when Places has no locality
                            # component for this place.
    photo_attribution_url: str = ""  # Wikipedia page URL for this
                                       # candidate's photo_url, ONLY when
                                       # that photo came from the free
                                       # Wikipedia fallback (never set for a
                                       # real Google photo) — required by
                                       # Wikimedia's license: the frontend
                                       # shows a small "Photo: Wikimedia"
                                       # credit linking here. Empty when
                                       # photo_url is "" or came from
                                       # elsewhere.


class TripCandidatesRequest(BaseModel):
    destination: str
    budget: str  # cheap | mid | luxury
    activity_types: list[str] = []  # optional slugs from
                                      # places._ACTIVITY_TYPE_QUERY_TERMS
                                      # (e.g. "nightlife", "history") — empty
                                      # (the default) means the old
                                      # attractions-only behavior, unchanged.


class TripCandidatesResponse(BaseModel):
    destination: str
    budget: str
    candidates: list[TripCandidate]
    cached: bool = False


class VibeQuizAnswer(BaseModel):
    question: str
    answer: str


class VibeQuizMatchRequest(BaseModel):
    answers: list[VibeQuizAnswer]  # exactly 7, in quiz order — see
                                     # ai_analyzer._VIBE_MATCH_SYSTEM


class VibeQuizMatchResponse(BaseModel):
    destination: str = ""  # "" on failure — frontend falls back to its own
                             # static VIBE_DESTINATIONS matching (same
                             # non-fatal philosophy as everywhere else a
                             # Haiku call backs a response field)
    blurb: str = ""


class MonthDestination(BaseModel):
    name: str
    reason: str
    region: str = ""  # one of ai_analyzer._VALID_REGIONS — set from which
                       # per-region generate_month_calendar() call produced
                       # the entry, never parsed from the model's own
                       # output, so it's always populated for any row
                       # generated by the current code; "" only for a row
                       # cached under an older cache-key version (see
                       # database.py's versioned prefix), which a version
                       # bump already turns into a cache miss anyway
    photo_url: str = ""  # "" if Unsplash has nothing cached yet — frontend
                          # falls back to a gradient letter avatar


class MonthDestinationsResponse(BaseModel):
    month: str
    destinations: list[MonthDestination] = []  # empty on failure — the
                                                  # frontend section just
                                                  # doesn't render that month


# ── Build Your Own Trip (Phase B: hotel recommendation) ─────────────────────

class SelectedAttraction(BaseModel):
    """
    One attraction the traveler checked off from their TripCandidate list —
    just enough (name + coordinates) to anchor the hotel search
    geographically. See trip_builder.cluster_center().
    """
    name: str
    lat: float
    lng: float


class TripHotelRequest(BaseModel):
    destination: str
    budget: str  # cheap | mid | luxury
    selected_attractions: list[SelectedAttraction]  # anchors the hotel search — see trip_builder.cluster_center()


class TripHotelRecommendation(BaseModel):
    name: str
    description: str = ""
    photo_url: str = ""
    rating: float = 0.0
    user_rating_count: int = 0
    price_level: str = ""  # Google's raw Places priceLevel enum — empty if unset
    property_type: str = ""  # Not populated by Places directly in Phase B —
                               # left empty for now, same convention as
                               # Stop.property_type when not confidently known.
    area_label: str = ""  # Neighbourhood/area from addressComponents — task 8.
    place_type: str = ""  # Google's primaryTypeDisplayName — task 8.
    address: str = ""  # Google's formattedAddress — task 8.
    opening_hours_weekly: list[str] = []  # Google's own weekly schedule
                                            # text, verbatim — task 8.
    lat: Optional[float] = None
    lng: Optional[float] = None
    booking_url: str = ""  # Built via ai_analyzer._booking_affiliate_url — same
                             # affiliate link logic as video-extracted hotel stops.
    expedia_url: str = ""  # Built via ai_analyzer._expedia_affiliate_url.


class TripHotelResponse(BaseModel):
    destination: str
    budget: str
    hotel: Optional[TripHotelRecommendation] = None  # None = no open, 4.0+-rated
                                                        # hotel found near the
                                                        # selected attractions.
    cached: bool = False


# ── Build Your Own Trip (Phase C: itinerary assembly) ───────────────────────

class TripBuildRequest(BaseModel):
    destination: str
    days: int
    people: int = 1
    budget: str  # cheap | mid | luxury
    selected_attractions: list[TripCandidate]  # the candidates the traveler
                                                 # checked off from
                                                 # /trip/candidates — reused
                                                 # as-is (name/description/
                                                 # category/photo_url/lat/lng)
                                                 # so Phase C needs no extra
                                                 # Places lookups.
    activity_types: list[str] = []  # Dec 2026 — the SAME slugs the
                                      # traveler chose at /trip/candidates
                                      # (places._ACTIVITY_TYPE_QUERY_TERMS),
                                      # round-tripped here so build_trip can
                                      # look up that exact cached candidate
                                      # list again (database.
                                      # get_trip_candidates_cache) for the
                                      # guaranteed-food-stop fix below —
                                      # NOT used for any new Places search
                                      # of its own.


# ── Build Your Own Trip (Phase D: save + share) ──────────────────────────────

class TripSaveRequest(BaseModel):
    destination: str
    days: int
    people: int = 1
    budget: str  # cheap | mid | luxury
    selected_attractions: list[TripCandidate]  # kept alongside the built
                                                 # itinerary so the trip can
                                                 # later be reopened in the
                                                 # builder — see edit-state.
    itinerary: Itinerary  # the built snapshot, as returned by /trip/build
    slug: Optional[str] = None  # pass an existing slug to update that saved
                                  # trip in place (the edit-and-resave flow);
                                  # omit to save a brand-new trip.


class TripSaveResponse(BaseModel):
    slug: str


class TripEditStateResponse(BaseModel):
    slug: str
    destination: str
    days: int
    people: int
    budget: str
    selected_attractions: list[TripCandidate]


# ── Build Your Own Trip (manual search-and-add) ──────────────────────────────

class TripSearchRequest(BaseModel):
    destination: str
    query: str  # free-text, traveler-typed (e.g. "diving") — for something
                 # the curated candidate lists didn't surface. Not budget-
                 # filtered: the traveler explicitly asked for this, so
                 # trip_builder.fits_budget is deliberately not applied here.


class TripSearchResponse(BaseModel):
    destination: str
    query: str
    candidates: list[TripCandidate]
