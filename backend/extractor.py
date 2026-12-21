"""
extractor.py — Video download and frame extraction.
Zero system dependencies: uses yt-dlp (pip) + opencv-python (pip) only.
No ffmpeg, no ffprobe, no brew installs required.
"""

import json
import os
import re
import subprocess
from pathlib import Path

import cv2       # pip install opencv-python
import requests  # pip install requests


def _run_yt_dlp(base_args: list[str], url: str, timeout: int) -> subprocess.CompletedProcess:
    """
    Runs yt-dlp with --impersonate chrome first (see the Dec 20 2026 fix
    comments on fetch_metadata/download_video for why — TikTok appears to
    hand back a reduced response, missing things like subtitles, to a
    request that doesn't look like a real browser). Gerry's condition on
    that fix: this must NEVER be able to break a download/extraction that
    would otherwise have worked the old way — so any failure of the
    impersonated attempt (missing curl_cffi, any other yt-dlp error, or a
    timeout) transparently falls back to the exact plain call used before
    this fix, with nothing raised from this attempt. Only the fallback
    call's own outcome (including raising TimeoutExpired, same as always)
    is what callers actually see.
    """
    try:
        impersonated = subprocess.run(
            ["yt-dlp", *base_args, "--impersonate", "chrome", url],
            capture_output=True, text=True, timeout=timeout,
        )
        if impersonated.returncode == 0:
            return impersonated
        print(f"[yt-dlp] --impersonate chrome failed, falling back to a plain request: {impersonated.stderr.strip()[:300]}")
    except subprocess.TimeoutExpired:
        print("[yt-dlp] --impersonate chrome timed out, falling back to a plain request")
    return subprocess.run(
        ["yt-dlp", *base_args, url],
        capture_output=True, text=True, timeout=timeout,
    )


# ── Video ID normalisation ────────────────────────────────────────────────────

def resolve_canonical_url(url: str) -> str:
    """
    TikTok share links (vm.tiktok.com/XXXXX, tiktok.com/t/XXXXX) are short
    redirect links that don't contain the video's real numeric ID — and
    TikTok embeds a unique per-share tracking code in them, so tapping
    "Share" on the exact same video twice can produce two DIFFERENT short
    links. extract_video_id() would then hash those into two different
    IDs, so the same video misses the cache and gets (paid) re-generated
    instead of instantly returning the cached result.

    Resolving the redirect first gets the real canonical URL (containing
    /video/123.../), so the same video always maps to the same ID no
    matter how the link was copied or shared. Skipped entirely for URLs
    that don't look like a short link, to avoid an unnecessary network
    round-trip on every request.
    """
    if "vm.tiktok.com" not in url and "/t/" not in url:
        return url
    try:
        resp = requests.head(url, allow_redirects=True, timeout=8)
        if resp.url and resp.url != url:
            print(f"[URL Resolve] {url} → {resp.url}")
        return resp.url or url
    except requests.RequestException as e:
        print(f"[URL Resolve] Failed to resolve '{url}': {e} — using as-is")
        return url


def extract_video_id(url: str) -> str:
    """Stable, platform-agnostic video ID used as the database key."""
    m = re.search(r"/(?:video|photo)/(\d+)", url)
    if m:
        return f"tt_{m.group(1)}"
    m = re.search(r"instagram\.com/(?:[\w.]+/)?(?:reel|reels|p)/([A-Za-z0-9_-]+)", url)
    if m:
        return f"ig_{m.group(1)}"
    m = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", url)
    if m:
        return f"yt_{m.group(1)}"
    import hashlib
    return "u_" + hashlib.md5(url.encode()).hexdigest()[:16]


# ── Slideshow detection ───────────────────────────────────────────────────────

def is_slideshow(url: str) -> bool:
    """
    TikTok slideshow posts use /photo/ URLs (a series of images) instead of
    /video/ URLs. These need a different download path since there's no
    video stream to pull frames from.
    """
    return "/photo/" in url


def is_instagram_url(url: str) -> bool:
    """True for an Instagram Reel or post link (instagram.com/reel/, /reels/, or /p/)."""
    url = url.lower()
    return "instagram.com" in url and any(seg in url for seg in ("/reel/", "/reels/", "/p/"))


# ── Supported-platform gate ───────────────────────────────────────────────────
# GetWay only reliably supports TikTok and Instagram. YouTube used to be
# attempted too (see extract_video_id's yt_ prefix, kept for any old cached
# rows) but yt-dlp support for it is unreliable enough that it's not worth
# fixing — a YouTube (or any other) link should get a clean, friendly
# rejection here instead of silently falling through to download_video and
# failing with a confusing yt-dlp error, or worse, succeeding unreliably.
def is_supported_platform(url: str) -> bool:
    """True only for TikTok and Instagram links — the two platforms GetWay
    actually supports end-to-end."""
    u = url.lower()
    return "tiktok.com" in u or "instagram.com" in u


def is_profile_link(url: str) -> bool:
    """
    True for a TikTok or Instagram PROFILE link (tiktok.com/@username,
    instagram.com/username) rather than a link to one specific video or
    post. Nov 2026 fix (Gerry's test report, item 4) — these used to fall
    through to fetch_metadata/yt-dlp against a page with no single video
    on it and fail with a confusing generic error. Only called on URLs
    that already passed is_supported_platform, and only AFTER
    resolve_canonical_url has already turned any TikTok short share link
    (vm.tiktok.com/..., tiktok.com/t/...) into its real /video/... form —
    so a short link is never mistaken for a profile link here.

    This is backend defense-in-depth: index.html's startMagicBox() does
    the same check client-side (isProfileLink()) so the common case never
    even reaches the network, but a direct API call bypasses that.
    """
    u = url.lower()
    if "tiktok.com" in u:
        return not re.search(r"/(?:video|photo)/\d+", u)
    if "instagram.com" in u:
        return not any(seg in u for seg in ("/reel/", "/reels/", "/p/", "/tv/"))
    return False


# ── Metadata fetch (no download) ─────────────────────────────────────────────

def fetch_metadata(url: str) -> dict:
    """
    Calls yt-dlp --dump-json to get title + description without downloading.
    Fast (1-3 seconds). yt-dlp is a pure Python pip package.

    Dec 2026 fix (Gerry, live test — @skyytje's Rome "things I can't wait
    to do" video: 6 places named, only 2 ended up as stops): also surfaces
    `data["subtitles"]` here — yt-dlp's TikTok extractor already populates
    this with any available caption tracks (including TikTok's own
    auto-generated/ASR captions, confirmed live: TikTok exposes these as
    `subtitleInfos` with `Source: "ASR"` on the video's own page, and
    yt-dlp's tiktok.py maps that straight into its standard `subtitles`
    dict, keyed by language code e.g. "eng-US") WITHOUT needing
    --write-subs — dump-json alone already includes the URLs. Fetching
    that URL's actual text is a separate, explicit step (see
    fetch_video_transcript below) so this function's cost/behavior is
    unchanged for the common case of a caller that doesn't need it.

    Dec 20 2026 fix (Gerry, live /admin/debug-transcript proof: this call
    returned "subtitles": {} on Railway for a video that plainly has
    eng-US ASR captions in a normal browser) — added --impersonate chrome
    (needs the curl_cffi package, see requirements.txt): without it this
    call was hitting yt-dlp's own warning "attempting impersonation, but
    no impersonate target is available", meaning TikTok was very likely
    getting a plain, non-browser-like request from Railway's server and
    quietly handing back a reduced response with no subtitleInfos at all
    — not a code bug in how subtitles are read, but in what TikTok chose
    to send back in the first place. If the impersonated attempt itself
    fails for any reason (missing curl_cffi, a yt-dlp error, a timeout),
    _run_yt_dlp transparently falls back to the exact plain call used
    before this fix — this must never be able to break an extraction
    that would otherwise have worked.
    """
    result = _run_yt_dlp(
        ["--dump-json", "--no-download", "--no-playlist", "--quiet"],
        url, timeout=30,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Could not fetch video metadata: {result.stderr.strip()}"
        )
    data = json.loads(result.stdout)
    return {
        "title":       data.get("title", ""),
        "description": data.get("description", ""),
        "uploader":    data.get("uploader", ""),
        "duration":    data.get("duration", 0),
        "webpage_url": data.get("webpage_url", url),
        "subtitles":   data.get("subtitles") or {},
    }


# ── Spoken-narration transcript (TikTok ASR captions) ────────────────────────
#
# Dec 2026 fix (Gerry, live test): the AI itinerary extractor only ever saw
# sampled VIDEO FRAMES + the post's own written caption + top comments — it
# had NO way to catch a place the creator only ever SAYS out loud (never
# shown on-screen, never typed in the caption). Confirmed live on
# @skyytje's "things I can't wait to do in Rome" video: all 6 places are
# spoken in the narration (it's a recovery/wishlist video, not footage of
# her actually visiting each one), and only 2 happened to also be
# identifiable from frames/caption/comments.
#
# TikTok's own auto-generated ("ASR") captions are the fix — they're the
# literal speech-to-text transcript of the narration, already available on
# the video's own page (and surfaced by yt-dlp's dump-json, see
# fetch_metadata above) for free, no extra download/API call beyond one
# small text fetch of the WebVTT file itself (a few KB).

def fetch_video_transcript(subtitles: dict) -> str:
    """
    Takes the `subtitles` dict from fetch_metadata's return value, fetches
    the best available caption track's WebVTT file, and returns it as
    plain, readable text (no cue numbers/timestamps — just the spoken
    words, consecutive cue fragments joined into one running transcript,
    the same way a person would read the captions).

    Never raises — returns "" on no available subtitles, any network
    failure, or an unparseable file, exactly the same "best-effort, never
    blocks the rest of the pipeline" contract as fetch_top_comments.
    Prefers English ("en"/"eng-*") if more than one language is available
    (what the rest of this pipeline — troll filter, AI prompts — already
    assumes), otherwise just takes whatever single track exists.
    """
    if not subtitles:
        return ""
    try:
        lang = next((l for l in subtitles if l == "en" or l.startswith("eng")), None)
        lang = lang or next(iter(subtitles), None)
        if not lang or not subtitles[lang]:
            return ""
        track_url = subtitles[lang][0].get("url", "")
        if not track_url:
            return ""
        resp = requests.get(track_url, timeout=10)
        if resp.status_code != 200:
            return ""
        return _parse_webvtt_to_plain_text(resp.text)
    except Exception as e:
        print(f"[Transcript] Fetch/parse failed (non-fatal, falls back to frames-only): {type(e).__name__}: {e}")
        return ""


_WEBVTT_TIMESTAMP_RE = re.compile(r"^\d{2}:\d{2}:\d{2}[.,]\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}[.,]\d{3}")


def _parse_webvtt_to_plain_text(vtt_text: str) -> str:
    """
    Strips a WebVTT file down to its spoken words only — drops the
    "WEBVTT" header, blank lines, cue-number lines, and timestamp lines
    ("00:00:00.100 --> 00:00:02.060"), keeping just the caption text.

    TikTok's ASR captions break almost every half-sentence into its own
    short cue (confirmed live), so consecutive text lines are joined with
    a single space rather than kept as separate lines — the result reads
    as ordinary running prose, suitable to hand to Claude as a transcript
    rather than a choppy list of fragments.
    """
    lines = []
    for raw_line in vtt_text.splitlines():
        line = raw_line.strip()
        if not line or line == "WEBVTT":
            continue
        if _WEBVTT_TIMESTAMP_RE.match(line):
            continue
        if line.isdigit():  # bare cue-number line
            continue
        lines.append(line)
    return " ".join(lines).strip()


# ── Spoken-narration transcript, step 2: OpenAI fallback ─────────────────────
#
# Dec 21 2026 fix (Gerry) — step 1 (--impersonate chrome, above) did NOT fix
# it: confirmed live via /admin/debug-transcript that TikTok still hands
# Railway's server has_subtitles: false for a video that plainly has eng-US
# ASR captions in a normal browser. Step 2: transcribe the video's own
# audio ourselves, from the mp4 download_video() already fetches for frame
# extraction — no second download. Only used as a FALLBACK, and only by
# main.py's explicit call site (this function doesn't know or care whether
# TikTok's own captions succeeded — see that call site for the actual
# "only when TikTok gave nothing" gate).
#
# Model choice: gpt-transcribe, NOT whisper-1 or gpt-4o-mini-transcribe.
# OpenAI announced (Aug 2026) that whisper-1, gpt-4o-transcribe,
# gpt-4o-mini-transcribe, and gpt-4o-transcribe-diarize are all being
# removed from the API on Feb 26, 2027, with gpt-transcribe as the direct
# replacement for recorded-audio transcription — no reason to build this
# brand-new fallback on a model already scheduled for shutdown. Confirmed
# via OpenAI's own current docs: $0.0045/minute, accepts mp4 directly (no
# separate audio-extraction/ffmpeg step needed), 25 MB file size limit.

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
OPENAI_TRANSCRIBE_MODEL = "gpt-transcribe"
OPENAI_TRANSCRIBE_COST_PER_MINUTE_USD = 0.0045
OPENAI_TRANSCRIBE_MAX_DURATION_SEC = 300  # Gerry's condition: under 5 minutes only
OPENAI_TRANSCRIBE_MAX_FILE_BYTES = 25 * 1024 * 1024  # OpenAI's own hard limit


def transcribe_audio_openai(video_path: str, duration_sec: float) -> tuple[str, float]:
    """
    Sends the already-downloaded video file straight to OpenAI's
    gpt-transcribe model (mp4 is a supported input format) and returns its
    speech-to-text transcript as a plain string, same shape as
    fetch_video_transcript's return value so main.py can treat either
    source identically.

    Returns ("", 0.0) — never raises — on ANY reason this can't produce a
    transcript: no OPENAI_API_KEY configured yet, the video is over 5
    minutes (Gerry's explicit condition), the downloaded file is over
    OpenAI's 25 MB cap, or the API call itself fails for any reason
    (network error, non-200 response, timeout). This fallback must never
    be able to break route generation that would otherwise have worked —
    the caller always has the frames-only path as what happens today.

    Returns (transcript_text, cost_usd) on success — cost_usd is this one
    call's real cost (duration_sec/60 * $0.0045), for the caller to record
    via database.increment_openai_transcription_usage and add to the
    route's own generation_cost_usd. Nothing is recorded in here — this
    function only talks to OpenAI, it doesn't touch the database, so a
    caller (e.g. a test) can use it without side effects.
    """
    if not OPENAI_API_KEY:
        return "", 0.0
    if duration_sec <= 0 or duration_sec > OPENAI_TRANSCRIBE_MAX_DURATION_SEC:
        return "", 0.0
    try:
        file_size = os.path.getsize(video_path)
        if file_size > OPENAI_TRANSCRIBE_MAX_FILE_BYTES:
            print(f"[OpenAI Transcribe] Skipped — file is {file_size / 1_000_000:.1f} MB, over the 25 MB limit")
            return "", 0.0
        with open(video_path, "rb") as f:
            resp = requests.post(
                "https://api.openai.com/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
                files={"file": (os.path.basename(video_path), f, "video/mp4")},
                data={"model": OPENAI_TRANSCRIBE_MODEL},
                timeout=60,
            )
        if resp.status_code != 200:
            print(f"[OpenAI Transcribe] API error {resp.status_code}: {resp.text[:300]}")
            return "", 0.0
        text = (resp.json().get("text") or "").strip()
        if not text:
            return "", 0.0
        cost_usd = round((duration_sec / 60) * OPENAI_TRANSCRIBE_COST_PER_MINUTE_USD, 6)
        return text, cost_usd
    except Exception as e:
        print(f"[OpenAI Transcribe] Failed (non-fatal, falls back to frames-only): {type(e).__name__}: {e}")
        return "", 0.0


# ── Video download ────────────────────────────────────────────────────────────

def download_video(url: str, output_dir: str) -> str:
    """
    Downloads the video via yt-dlp at ≤720p as mp4.
    yt-dlp is a pure Python package — no system tools needed for this step.

    Dec 20 2026: added --impersonate chrome here too, same reasoning as
    fetch_metadata's own comment — keeps every yt-dlp call looking like
    the same ordinary browser request to TikTok, rather than having the
    metadata call impersonate a browser while this one doesn't. Same
    safety net: _run_yt_dlp falls back to the exact plain call used
    before this fix if the impersonated attempt fails for any reason —
    this must never be able to break a video download that would
    otherwise have worked.
    """
    output_template = os.path.join(output_dir, "video.%(ext)s")
    result = _run_yt_dlp(
        [
            "--format",
            # Request single-file formats only — no audio+video merging needed.
            # mp4 with video+audio in one file, no ffmpeg required.
            "best[ext=mp4][height<=720]/best[ext=mp4]/best[height<=720]/best",
            "--output", output_template,
            "--no-playlist",
            "--no-part",
            "--quiet",
        ],
        url, timeout=180,
    )
    if result.returncode != 0:
        raise RuntimeError(f"yt-dlp download failed: {result.stderr.strip()}")

    matches = list(Path(output_dir).glob("video.*"))
    if not matches:
        raise RuntimeError("Download completed but no video file was found.")
    return str(matches[0])


# ── Slideshow post fetch (metadata + images via Apify) ───────────────────────
#
# yt-dlp has NO support for TikTok /photo/ (slideshow) posts — confirmed by
# reading yt-dlp's own tiktok.py source (its URL regex only matches /video/)
# and by checking yt-dlp's GitHub issue tracker: "[TikTok] Support for
# Photos" (#9990) and "Add photo album download support" (#8360) were both
# closed by the maintainers as "wontfix". This isn't a version problem —
# no yt-dlp update will fix it.
#
# Instead, slideshow posts go through the Apify "TikTok Scraper" actor
# (clockworks/tiktok-scraper) — a well-established, actively maintained
# actor with a built-in "download slideshow images" option. One request
# returns both the post's caption (for the troll filter) and the slide
# image URLs, so we only call it once per slideshow.
#
# Requires APIFY_API_TOKEN set in the environment (Railway → Variables).

APIFY_API_TOKEN = os.environ.get("APIFY_API_TOKEN")
APIFY_TIKTOK_ACTOR = "clockworks~tiktok-scraper"


def fetch_slideshow_post(url: str) -> dict:
    """
    Single Apify call for a TikTok slideshow post. Returns everything the
    pipeline needs: title/description (for the troll filter), uploader
    (creator handle), and the ordered list of slide image URLs (for the
    AI analysis step).

    Field names below were confirmed against real run output (not
    guessed): each dataset item has `text` (the caption),
    `slideshowImageLinks` (list of {"tiktokLink", "downloadLink"} objects),
    and — with `scrapeAdditionalAuthorMeta: true` in the request —
    `authorMeta.name` (a flat key literally containing a dot, not a nested
    object). We use `downloadLink` for images — it's hosted on Apify's own
    storage and doesn't expire, unlike the raw signed `tiktokLink` CDN URL.
    """
    if not APIFY_API_TOKEN:
        raise RuntimeError(
            "APIFY_API_TOKEN is not set — add it in Railway → Variables."
        )

    endpoint = f"https://api.apify.com/v2/acts/{APIFY_TIKTOK_ACTOR}/run-sync-get-dataset-items"
    payload = {
        "postURLs": [url],
        "shouldDownloadSlideshowImages": True,
        "shouldDownloadVideos": False,
        "shouldDownloadCovers": False,
        "shouldDownloadSubtitles": False,
        "shouldDownloadAvatars": False,
        "shouldDownloadMusicCovers": False,
        "scrapeAdditionalAuthorMeta": True,  # needed for authorMeta.name (creator handle) —
                                               # confirmed field name from a real test run
    }

    try:
        resp = requests.post(
            endpoint, params={"token": APIFY_API_TOKEN}, json=payload, timeout=90,
        )
        resp.raise_for_status()
        items = resp.json()
    except requests.RequestException as e:
        raise RuntimeError(f"Apify request failed: {e}")

    if not items:
        raise RuntimeError(
            "Apify returned no data for this post — make sure the URL is public."
        )

    post = items[0]
    slideshow_links = post.get("slideshowImageLinks") or []
    image_urls = [
        link.get("downloadLink") or link.get("tiktokLink")
        for link in slideshow_links
        if link.get("downloadLink") or link.get("tiktokLink")
    ]

    if not image_urls:
        raise RuntimeError(
            "No slideshow images returned. Either this post isn't a slideshow, "
            "or Apify's output field name has changed — check the Actor's API "
            "tab on apify.com for the current field name."
        )

    caption = post.get("text", "")
    return {
        "title": caption,
        "description": caption,
        "uploader": post.get("authorMeta.name", ""),
        "webpage_url": post.get("webVideoUrl", url),
        "image_urls": image_urls,
    }


def download_slideshow_images(image_urls: list[str], output_dir: str) -> list[str]:
    """
    Downloads slide images whose URLs were already fetched by
    fetch_slideshow_post(). Kept separate so the Apify call only happens
    once even though we need the images after the troll filter check.

    Apify's key-value-store download links are normally public, but if a
    request comes back 401/403 we retry once with the API token attached
    (?token=...) in case the store needs auth.
    """
    headers = {"User-Agent": "Mozilla/5.0 (compatible; GetWayBot/1.0)"}
    image_paths: list[str] = []

    for i, img_url in enumerate(image_urls):
        try:
            resp = requests.get(img_url, headers=headers, timeout=20)
            if resp.status_code in (401, 403) and APIFY_API_TOKEN:
                resp = requests.get(
                    img_url, headers=headers, timeout=20,
                    params={"token": APIFY_API_TOKEN},
                )
            resp.raise_for_status()
        except requests.RequestException as e:
            print(f"[Slideshow] Skipping image {i} — download failed: {e}")
            continue

        out_path = os.path.join(output_dir, f"slide_{i:02d}.jpg")
        with open(out_path, "wb") as f:
            f.write(resp.content)
        image_paths.append(out_path)

    if not image_paths:
        raise RuntimeError("Slideshow images were found but none could be downloaded.")

    return image_paths


# ── Instagram Reels/posts (Apify) ─────────────────────────────────────────────
#
# Uses the official "Instagram Scraper" actor (apify/instagram-scraper) —
# a single call returns BOTH the video content (caption, direct videoUrl,
# owner) AND the post's top comments (latestComments), unlike TikTok which
# needs two separate actors for the same two things. Input and output
# fields below were confirmed against a real run (Apify Console → Runs →
# Input/Output → JSON), not guessed:
#
#   Input: {"directUrls": [url], "resultsType": "reels", "resultsLimit": 1,
#           "addParentData": false}
#
#   Output (one dataset item per post): caption, videoUrl, displayUrl,
#     ownerUsername, ownerFullName, shortCode, timestamp, likesCount,
#     videoViewCount, commentsCount, isCommentsDisabled, locationName,
#     latestComments (list of {text, ownerUsername, likesCount, timestamp,
#     ownerProfilePicUrl, repliesCount})
#
# Instagram's own bot detection is aggressive against datacenter IPs (the
# same problem that killed YouTube support), but this actor runs on
# Apify's managed residential proxies rather than Railway's own IP, so it
# sidesteps that specific issue — same pattern that already works for the
# TikTok slideshow scraper above.

APIFY_INSTAGRAM_ACTOR = "apify~instagram-scraper"


def fetch_instagram_post(url: str) -> dict:
    """
    Fetches one Instagram Reel/post's video + caption + top comments in a
    single Apify call.

    Returns a dict with keys: title, description (both used by the troll
    filter, same as fetch_metadata/fetch_slideshow_post), video_url,
    uploader, comments (list of dicts matching fetch_top_comments' shape:
    text, username, likes, reply_count, avatar_url, created_at).

    Raises RuntimeError on failure — no video (e.g. it's a photo-only
    post), private/deleted post, or the Apify call itself failing.
    """
    if not APIFY_API_TOKEN:
        raise RuntimeError(
            "APIFY_API_TOKEN is not set — add it in Railway → Variables."
        )

    endpoint = f"https://api.apify.com/v2/acts/{APIFY_INSTAGRAM_ACTOR}/run-sync-get-dataset-items"
    payload = {
        "directUrls": [url],
        "resultsType": "reels",
        "resultsLimit": 1,
        "addParentData": False,
    }

    try:
        resp = requests.post(
            endpoint, params={"token": APIFY_API_TOKEN}, json=payload, timeout=60,
        )
        resp.raise_for_status()
        items = resp.json()
    except requests.RequestException as e:
        raise RuntimeError(f"Apify Instagram request failed: {e}")

    if not items:
        raise RuntimeError(
            "No data returned for this Instagram post — it may be private, "
            "deleted, or the link isn't a public Reel."
        )

    post = items[0]

    video_url = post.get("videoUrl", "")
    if not video_url:
        # Nov 2026 fix (Gerry's test report): this used to be a hard
        # failure — "reels" mode has no video for a photo-carousel
        # ("Sidecar") post, which previously surfaced as a 422 with a
        # confusing message and no real support, exactly the gap TikTok's
        # slideshow path (is_slideshow/fetch_slideshow_post) already
        # closed for TikTok. _fetch_instagram_carousel makes one extra,
        # carousel-specific Apify call (only reached here, so a normal
        # working Reel never pays for it) to check for real carousel
        # images before giving up.
        carousel = _fetch_instagram_carousel(url)
        if carousel:
            return carousel
        raise RuntimeError(
            "This Instagram post has no video or images Apify could read "
            "— it may be private, deleted, or an unsupported post type."
        )

    caption = (post.get("caption") or "").strip()

    comments = []
    for c in (post.get("latestComments") or []):
        text = (c.get("text") or "").strip()
        if not text:
            continue
        comments.append({
            "text": text,
            "username": c.get("ownerUsername", ""),
            "likes": c.get("likesCount", 0) or 0,
            "reply_count": c.get("repliesCount") or 0,
            "avatar_url": c.get("ownerProfilePicUrl", ""),
            "created_at": c.get("timestamp", ""),
        })
    comments.sort(key=lambda c: c["likes"], reverse=True)

    return {
        "title": caption[:200],
        "description": caption,
        "video_url": video_url,
        "uploader": post.get("ownerUsername", ""),
        "comments": comments,
        "is_carousel": False,
    }


def _fetch_instagram_carousel(url: str) -> dict | None:
    """
    Second-chance Apify call for an Instagram photo-carousel ("Sidecar")
    post — only reached from fetch_instagram_post when its first,
    "reels"-mode call found no video, so a normal working Reel link never
    makes this extra call. Uses resultsType "posts" instead of "reels":
    confirmed from apify/instagram-scraper's own published output
    examples that a carousel post comes back with type="Sidecar",
    productType="carousel_container", and a carouselImages: [...] list of
    direct image URLs — "reels" mode is filtered to video content and
    won't surface these fields at all.

    Returns None (never raises) on anything short of a confirmed,
    non-empty carousel — fetch_instagram_post turns that into its own
    clean RuntimeError so the caller has one failure path to handle,
    not two.
    """
    endpoint = f"https://api.apify.com/v2/acts/{APIFY_INSTAGRAM_ACTOR}/run-sync-get-dataset-items"
    payload = {
        "directUrls": [url],
        "resultsType": "posts",
        "resultsLimit": 1,
        "addParentData": False,
    }
    try:
        resp = requests.post(
            endpoint, params={"token": APIFY_API_TOKEN}, json=payload, timeout=60,
        )
        resp.raise_for_status()
        items = resp.json()
    except requests.RequestException as e:
        print(f"[Instagram] Carousel lookup failed for '{url}': {e}")
        return None

    if not items:
        return None
    post = items[0]

    # 2026-12-01 fix: this originally read `carouselImages`, a field that
    # doesn't actually exist on apify/instagram-scraper's "posts"-mode
    # Sidecar output — confirmed live via a real carousel post that
    # `type == "Sidecar"` and `productType == "carousel_container"` were
    # both correctly set, but the real image list is under `images`
    # (plain CDN URL strings), so the old field name silently matched
    # nothing and every real carousel kept 422ing exactly like before
    # this whole fix existed. Defensively unwraps a dict shape too
    # (`{"url": ...}`) in case the actor's output ever nests these.
    raw_images = post.get("images") or post.get("carouselImages") or []
    image_urls = []
    for img in raw_images:
        if isinstance(img, str):
            image_urls.append(img)
        elif isinstance(img, dict):
            u = img.get("url") or img.get("src") or img.get("displayUrl")
            if u:
                image_urls.append(u)
    if post.get("type") != "Sidecar" or not image_urls:
        return None

    caption = (post.get("caption") or "").strip()
    comments = []
    for c in (post.get("latestComments") or []):
        text = (c.get("text") or "").strip()
        if not text:
            continue
        comments.append({
            "text": text,
            "username": c.get("ownerUsername", ""),
            "likes": c.get("likesCount", 0) or 0,
            "reply_count": c.get("repliesCount") or 0,
            "avatar_url": c.get("ownerProfilePicUrl", ""),
            "created_at": c.get("timestamp", ""),
        })
    comments.sort(key=lambda c: c["likes"], reverse=True)

    print(f"[Instagram] '{url}' is a carousel post — {len(image_urls)} images")
    return {
        "title": caption[:200],
        "description": caption,
        "uploader": post.get("ownerUsername", ""),
        "comments": comments,
        "is_carousel": True,
        "image_urls": image_urls,
    }


def download_instagram_carousel_images(image_urls: list[str], output_dir: str) -> list[str]:
    """
    Downloads an Instagram carousel post's images (from
    _fetch_instagram_carousel's image_urls) — these are direct Instagram
    CDN (scontent...) URLs, which need the same Referer header
    download_instagram_video already uses for Instagram's single-video
    CDN links, unlike TikTok's slideshow images (download_slideshow_images),
    which are Apify-storage-proxied and need no such header. A failed
    individual image is skipped (not fatal) — the route still works with
    however many images did download, same tolerance as
    download_slideshow_images.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; GetWayBot/1.0)",
        "Referer": "https://www.instagram.com/",
    }
    image_paths: list[str] = []
    for i, img_url in enumerate(image_urls):
        try:
            resp = requests.get(img_url, headers=headers, timeout=20)
            resp.raise_for_status()
        except requests.RequestException as e:
            print(f"[Instagram Carousel] Skipping image {i} — download failed: {e}")
            continue
        out_path = os.path.join(output_dir, f"ig_slide_{i:02d}.jpg")
        with open(out_path, "wb") as f:
            f.write(resp.content)
        image_paths.append(out_path)

    if not image_paths:
        raise RuntimeError("Carousel images were found but none could be downloaded.")
    return image_paths


def download_instagram_video(video_url: str, output_dir: str) -> str:
    """
    Downloads the direct Instagram CDN video URL from fetch_instagram_post().
    Unlike TikTok, no yt-dlp is needed here — Apify already resolved the
    real playable MP4 URL, so it's a plain HTTP download.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; GetWayBot/1.0)",
        "Referer": "https://www.instagram.com/",
    }
    try:
        resp = requests.get(video_url, headers=headers, timeout=30)
        resp.raise_for_status()
    except requests.RequestException as e:
        raise RuntimeError(f"Instagram video download failed: {e}")

    out_path = os.path.join(output_dir, "instagram_video.mp4")
    with open(out_path, "wb") as f:
        f.write(resp.content)
    return out_path


# ── Real TikTok comments (Apify) ──────────────────────────────────────────────
#
# Uses the "TikTok Comments Scraper" actor (clockworks/tiktok-comments-scraper)
# — same vendor as the slideshow scraper above. Both the input parameter
# names and the output field names below were confirmed against a real run
# (Apify Console → Runs → Output → JSON), not guessed:
#
#   Input (apify.com/clockworks/tiktok-comments-scraper/input-schema):
#     postURLs, commentsPerPost, topLevelCommentsPerPost, maxRepliesPerComment
#
#   Output (one dataset item per comment):
#     text, diggCount, replyCommentTotal, createTimeISO, uniqueId, avatarThumbnail
#
# Comments are a nice-to-have, not core to the itinerary — callers should
# treat failures here as non-fatal and just skip the comments section
# rather than blocking route generation.

APIFY_COMMENTS_ACTOR = "clockworks~tiktok-comments-scraper"


def fetch_top_comments(url: str, max_comments: int = 15) -> list[dict]:
    """
    Fetches up to `max_comments` top-level comments for a TikTok post,
    sorted by like count (most-liked first). Returns a list of dicts with
    keys: text, username, likes, reply_count, avatar_url, created_at.
    """
    if not APIFY_API_TOKEN:
        raise RuntimeError(
            "APIFY_API_TOKEN is not set — add it in Railway → Variables."
        )

    endpoint = f"https://api.apify.com/v2/acts/{APIFY_COMMENTS_ACTOR}/run-sync-get-dataset-items"
    payload = {
        "postURLs": [url],
        "commentsPerPost": max_comments,
        "topLevelCommentsPerPost": max_comments,
        "maxRepliesPerComment": 0,  # replies aren't shown in the UI — skip them to save cost
    }

    try:
        resp = requests.post(
            endpoint, params={"token": APIFY_API_TOKEN}, json=payload, timeout=60,
        )
        resp.raise_for_status()
        items = resp.json()
    except requests.RequestException as e:
        raise RuntimeError(f"Apify comments request failed: {e}")

    comments = []
    for item in items:
        text = (item.get("text") or "").strip()
        if not text:
            continue
        comments.append({
            "text": text,
            "username": item.get("uniqueId", ""),
            "likes": item.get("diggCount", 0) or 0,
            "reply_count": item.get("replyCommentTotal", 0) or 0,
            "avatar_url": item.get("avatarThumbnail", ""),
            "created_at": item.get("createTimeISO", ""),
        })

    # Most-liked first — surfaces the comments people actually cared about.
    comments.sort(key=lambda c: c["likes"], reverse=True)
    return comments[:max_comments]


# ── Frame extraction — OpenCV only, zero system deps ─────────────────────────

def extract_frames(video_path: str, output_dir: str, n_frames: int = 8) -> list[str]:
    """
    Extracts evenly-spaced JPEG screenshots using OpenCV (cv2).

    `n_frames` is a MINIMUM/baseline, not the final count — actual frame
    count scales with video duration (see below) so longer, content-dense
    videos (e.g. a multi-day itinerary compilation) get proportionally
    more coverage instead of the same fixed sample count as a short clip.

    Why cv2 instead of ffmpeg:
      - Pure pip install, no system packages, works on Mac/Linux/Windows
      - cv2.VideoCapture reads mp4 natively via its own bundled decoder
      - Produces identical quality output to ffmpeg for JPEG frames

    Skips first 3% and last 3% to avoid intro/outro cards.
    Resizes to 960px wide to balance quality vs Claude API token cost.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(
            f"OpenCV could not open the video file: {video_path}\n"
            "Make sure the video downloaded correctly and is a valid mp4."
        )

    # Get video properties via cv2 (no ffprobe needed)
    fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps

    if duration_sec < 3:
        cap.release()
        raise RuntimeError("Video is too short to extract meaningful frames.")

    # A fixed frame count regardless of video length badly under-samples
    # longer, content-dense videos — e.g. a 7-day itinerary compilation
    # running ~100s only got 8 frames (one every ~14s) with the old fixed
    # count, so entire "Day 6" / "Day 7" caption cards that were only on
    # screen for a few seconds could fall between samples and never reach
    # the AI at all. Scale roughly 1 frame per 4 seconds of content instead,
    # but never go below the caller's requested n_frames (short videos
    # don't need more than what was asked), and cap at 40 to keep the
    # Sonnet call's image-token cost bounded.
    n_frames = max(n_frames, min(40, round(duration_sec / 4)))

    # Build evenly-spaced timestamps, skipping 3% intro + 3% outro
    start_sec = duration_sec * 0.03
    end_sec   = duration_sec * 0.97
    span      = end_sec - start_sec
    step      = span / max(n_frames - 1, 1)
    timestamps = [start_sec + i * step for i in range(n_frames)]

    frame_paths: list[str] = []

    for i, ts in enumerate(timestamps):
        # Seek to the exact timestamp (milliseconds for cv2)
        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000)
        ret, frame = cap.read()

        if not ret or frame is None:
            # Some encodings miss a frame near the end — skip silently
            continue

        # Resize to 960px wide, preserving aspect ratio
        h, w = frame.shape[:2]
        if w > 960:
            scale  = 960 / w
            new_w  = 960
            new_h  = int(h * scale)
            frame  = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

        out_path = os.path.join(output_dir, f"frame_{i:02d}.jpg")
        # JPEG quality 85 — good visual clarity without excess token cost
        cv2.imwrite(out_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        frame_paths.append(out_path)

    cap.release()

    if not frame_paths:
        raise RuntimeError(
            "OpenCV extracted zero frames. The video may be corrupted or "
            "in a format cv2 cannot decode on this system."
        )

    return frame_paths
