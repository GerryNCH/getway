"""
Dec 29 2026 (Gerry: new /creators request form — "Технически: ... + имейл
до getway.smart@gmail.com") — the first outbound-email feature this
codebase has needed. Everything else so far only ever showed a
mailto:getway.smart@gmail.com link for a VISITOR to click (index.html);
this is the first time the SERVER itself has to send mail.

Uses Gmail's own SMTP relay with an "App Password" rather than a new
third-party transactional-email service (SendGrid/Resend/Postmark/etc.) —
getway.smart@gmail.com already exists and is already the account Gerry
reads support/creator mail from, so there's no new account to create, no
new API key to manage, and no cost at this volume (Gmail's free sending
limit is ~500/day, far more than creator-request volume). The one-time
setup this needs from Gerry: in the Google Account that owns
getway.smart@gmail.com, create an "App Password" (Google Account →
Security → 2-Step Verification → App passwords) and set it as the
GMAIL_APP_PASSWORD environment variable on Railway. Nothing else reads or
writes this account.

Every function here is non-fatal by design: a creator request must always
be saved to the database even if email sending fails or isn't configured
yet (missing env var, wrong app password, Gmail outage, network issue) —
see main.py's submit_creator_request, which calls this AFTER the database
save and only logs a failure here, never raises it to the visitor.
"""
import os
import smtplib
from email.mime.text import MIMEText

GMAIL_SENDER_ADDRESS = os.getenv("GMAIL_SENDER_ADDRESS", "getway.smart@gmail.com")
GMAIL_APP_PASSWORD = os.getenv("GMAIL_APP_PASSWORD", "")
GMAIL_NOTIFY_TO = os.getenv("GMAIL_NOTIFY_TO", "getway.smart@gmail.com")


def send_creator_request_email(request: dict) -> bool:
    """
    Notifies Gerry (getway.smart@gmail.com, or GMAIL_NOTIFY_TO if ever
    changed) that a creator submitted the new /creators request form.
    `request` is the same shape database.save_creator_request persists:
    name, handle, email, video_urls (list[str]).

    Returns True only if the email was actually sent. Returns False
    (never raises) if GMAIL_APP_PASSWORD isn't set yet, or on any SMTP/
    network failure — see module docstring for why this must never block
    saving the request itself.
    """
    if not GMAIL_APP_PASSWORD:
        print("[Email] GMAIL_APP_PASSWORD not set — skipping creator-request notification (request was still saved)")
        return False

    video_lines = "\n".join(f"  {i + 1}. {u}" for i, u in enumerate(request.get("video_urls", [])))
    # Dec 29 2026, same day (Gerry): "Коментарът да се вижда ... в имейла" —
    # the form's optional note, when the creator left one.
    comment = (request.get("comment") or "").strip()
    comment_block = f"Comment: {comment}\n\n" if comment else ""
    body = (
        f"New creator map request from GetWay (gogetway.com/creators):\n\n"
        f"Name: {request.get('name', '')}\n"
        f"TikTok/Instagram: {request.get('handle', '')}\n"
        f"Email: {request.get('email', '')}\n"
        f"Video(s):\n{video_lines}\n\n"
        f"{comment_block}"
        f"Reply to this creator within 48 hours — see the admin panel's "
        f"\"Creator requests\" tab to mark it in progress / sent."
    )
    msg = MIMEText(body, "plain", "utf-8")
    msg["Subject"] = f"New creator map request — {request.get('handle', request.get('name', 'unknown'))}"
    msg["From"] = GMAIL_SENDER_ADDRESS
    msg["To"] = GMAIL_NOTIFY_TO
    # Visitor's email is given as Reply-To, not From — From must stay the
    # authenticated Gmail account (Gmail's SMTP relay only accepts
    # sending "as" an address it has verified) but replying should go
    # straight to the creator, not bounce back to Gerry's own inbox.
    if request.get("email"):
        msg["Reply-To"] = request["email"]

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=10) as server:
            server.login(GMAIL_SENDER_ADDRESS, GMAIL_APP_PASSWORD)
            server.sendmail(GMAIL_SENDER_ADDRESS, [GMAIL_NOTIFY_TO], msg.as_string())
        print(f"[Email] Creator-request notification sent for {request.get('handle', '')}")
        return True
    except Exception as e:
        print(f"[Email] Failed to send creator-request notification (non-fatal): {e}")
        return False
