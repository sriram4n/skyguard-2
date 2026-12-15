# notify.py
# Email the evidence when a drone is detected.
#
# Standard library only - smtplib and email.message are enough, and this project
# installs into a fresh venv on first run, so every dependency avoided is one
# less way that install can fail.
#
# The cadence is an armed one-shot rather than a cooldown: arm it, the next alert
# sends one email, and it disarms itself. Nothing more goes out until you arm it
# again. Spam is structurally impossible, and you always know whether mail can be
# sent.

import json
import smtplib
import threading
import time
from email.message import EmailMessage
from email.utils import make_msgid
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "notify.json"
LOGS_DIR = BASE_DIR / "logs"
MASK = "•" * 8          # what the browser sees instead of the password

# One lock guards both the file and the armed flag: detections can arrive from
# the phone loop and a webcam socket at the same moment.
_lock = threading.RLock()

DEFAULTS: Dict[str, Any] = {
    "enabled": False,
    "armed": False,
    "recipients": [],
    "smtp_host": "smtp.gmail.com",
    "smtp_port": 587,
    "smtp_user": "",
    "smtp_password": "",
    "from_name": "SkyGuard",
    "last_error": "",
    "last_sent": "",
}


# --------------------------------------------------------------- config ----
def load() -> Dict[str, Any]:
    """Current settings, with defaults filled in for anything missing."""
    cfg = dict(DEFAULTS)
    try:
        if CONFIG_PATH.exists():
            stored = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(stored, dict):
                cfg.update({k: v for k, v in stored.items() if k in DEFAULTS})
    except (OSError, ValueError):
        pass                     # a corrupt file must not stop detection
    cfg["recipients"] = [r for r in cfg.get("recipients") or []
                         if isinstance(r, str) and r.strip()]
    return cfg


def save(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Write settings out, keeping only known keys."""
    clean = {k: cfg.get(k, DEFAULTS[k]) for k in DEFAULTS}
    try:
        CONFIG_PATH.write_text(json.dumps(clean, indent=2), encoding="utf-8")
    except OSError:
        pass
    return clean


def is_configured(cfg: Optional[Dict[str, Any]] = None) -> bool:
    cfg = cfg or load()
    return bool(cfg.get("smtp_user") and cfg.get("smtp_password") and cfg.get("recipients"))


def public_config() -> Dict[str, Any]:
    """Settings safe to hand to a browser.

    The password never leaves this process - the dashboard is told whether one
    is set, not what it is.
    """
    cfg = load()
    has_password = bool(cfg.get("smtp_password"))
    cfg["smtp_password"] = MASK if has_password else ""
    cfg["has_password"] = has_password
    cfg["configured"] = is_configured()
    return cfg


def update(changes: Dict[str, Any]) -> Dict[str, Any]:
    """Apply a partial update from the dashboard.

    A password that comes back as the mask means the field was never edited, so
    the stored one is kept rather than overwritten with bullet characters.
    """
    with _lock:
        cfg = load()
        for key, value in changes.items():
            if key not in DEFAULTS or value is None:
                continue
            if key == "smtp_password":
                if value in (MASK, ""):
                    continue
                cfg[key] = str(value)
            elif key == "recipients":
                if isinstance(value, list):
                    cfg[key] = [str(v).strip() for v in value if str(v).strip()]
            elif key == "smtp_port":
                try:
                    cfg[key] = int(value)
                except (TypeError, ValueError):
                    pass
            elif key in ("enabled", "armed"):
                cfg[key] = bool(value)
            else:
                cfg[key] = str(value)
        save(cfg)
    return public_config()


# ---------------------------------------------------------------- arming ----
def set_armed(value: bool) -> Dict[str, Any]:
    with _lock:
        cfg = load()
        cfg["armed"] = bool(value)
        if value:
            cfg["last_error"] = ""
        save(cfg)
    return public_config()


def claim() -> bool:
    """Take the arming, if there is one. True at most once per arm.

    Disarms *before* the email is sent, not after: the phone loop and a webcam
    socket can both reach an alert at the same instant, and a check that cleared
    the flag afterwards would let both of them through.
    """
    with _lock:
        cfg = load()
        if not cfg.get("enabled") or not cfg.get("armed") or not is_configured(cfg):
            return False
        cfg["armed"] = False
        save(cfg)
        return True


def rearm(error: str = "") -> None:
    """Give the arming back after a failed send.

    Without this, a failure would silently consume the arming and leave you
    believing you were still covered.
    """
    with _lock:
        cfg = load()
        cfg["armed"] = True
        cfg["last_error"] = str(error)[:500]
        save(cfg)


def note_sent() -> None:
    with _lock:
        cfg = load()
        cfg["last_sent"] = time.strftime("%Y-%m-%d %H:%M:%S")
        cfg["last_error"] = ""
        save(cfg)


# ----------------------------------------------------------------- send ----
def _html_body(subject: str, lines: List[str], cid: Optional[str]) -> str:
    rows = "".join(
        "<tr><td style=\"padding:4px 16px 4px 0;color:#8a8a8a\">{}</td>"
        "<td style=\"padding:4px 0;font-weight:600\">{}</td></tr>".format(key, value)
        for key, value in (ln.split(": ", 1) for ln in lines if ": " in ln)
    )
    picture = (
        "<img src=\"cid:{}\" alt=\"detection snapshot\" "
        "style=\"max-width:100%;border-radius:8px;border:1px solid #333\">".format(cid)
        if cid else
        "<p style=\"color:#8a8a8a\">(no snapshot was saved for this alert)</p>"
    )
    return (
        "<div style=\"font-family:Arial,Helvetica,sans-serif;background:#111;"
        "color:#eee;padding:24px\">"
        "<h2 style=\"margin:0 0 4px\">SkyGuard</h2>"
        "<p style=\"color:#aaa;margin:0 0 18px\">" + subject + "</p>"
        "<table style=\"font-size:14px;margin-bottom:18px\">" + rows + "</table>"
        + picture +
        "<p style=\"color:#666;font-size:12px;margin-top:22px\">"
        "Sent by SkyGuard running on your machine. Email alerts disarm themselves "
        "after one message - re-arm them in the dashboard.</p></div>"
    )


def _build(cfg: Dict[str, Any], subject: str, lines: List[str],
           image_path: Optional[Path]) -> EmailMessage:
    """text/plain + text/html, with the snapshot inline in the HTML part."""
    image_bytes = None
    cid_header = None
    if image_path and image_path.is_file():
        try:
            image_bytes = image_path.read_bytes()
            cid_header = make_msgid()
        except OSError:
            image_bytes = None

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = "{} <{}>".format(cfg.get("from_name") or "SkyGuard", cfg["smtp_user"])
    msg["To"] = ", ".join(cfg["recipients"])

    msg.set_content("\n".join(lines))
    # cid goes into the HTML before the part exists, so strip the angle brackets
    msg.add_alternative(
        _html_body(subject, lines, cid_header[1:-1] if cid_header else None),
        subtype="html",
    )

    if image_bytes and cid_header:
        # add_related turns the HTML part into multipart/related and links the
        # image by Content-ID, so it renders in the body and is savable.
        msg.get_payload()[1].add_related(
            image_bytes, maintype="image", subtype="jpeg",
            cid=cid_header, filename=image_path.name,
        )
    return msg


def _deliver(cfg: Dict[str, Any], msg: EmailMessage, timeout: float = 20.0) -> None:
    host = cfg.get("smtp_host") or "smtp.gmail.com"
    port = int(cfg.get("smtp_port") or 587)
    if port == 465:
        with smtplib.SMTP_SSL(host, port, timeout=timeout) as smtp:
            smtp.login(cfg["smtp_user"], cfg["smtp_password"])
            smtp.send_message(msg)
        return
    with smtplib.SMTP(host, port, timeout=timeout) as smtp:
        smtp.ehlo()
        try:
            smtp.starttls()
            smtp.ehlo()
        except smtplib.SMTPNotSupportedError:
            pass                 # plain SMTP: a local relay, or the test server
        if cfg.get("smtp_password"):
            smtp.login(cfg["smtp_user"], cfg["smtp_password"])
        smtp.send_message(msg)


def send_alert(alert: Dict[str, Any], snapshot: Optional[str] = None) -> None:
    """Send one detection email. Raises on failure so the caller can re-arm."""
    cfg = load()
    if not cfg.get("recipients"):
        raise RuntimeError("no recipients configured")

    conf = float(alert.get("max_conf") or 0.0)
    source = alert.get("source") or "unknown"
    subject = "SkyGuard: drone detected ({:.0%}) - {}".format(conf, source)
    lines = [
        "Confidence: {:.1%}".format(conf),
        "Source: {}".format(source),
        "Detected at: {}".format(alert.get("timestamp")
                                 or time.strftime("%Y-%m-%d %H:%M:%S")),
        "Objects in frame: {}".format(alert.get("num_boxes") or 0),
    ]

    image_path = None
    if snapshot:
        candidate = LOGS_DIR / snapshot
        if candidate.is_file():
            image_path = candidate

    _deliver(cfg, _build(cfg, subject, lines, image_path))
    note_sent()


def send_test() -> None:
    """Prove the settings work, without waiting for a drone."""
    cfg = load()
    if not cfg.get("recipients"):
        raise RuntimeError("Add at least one recipient first.")
    if not cfg.get("smtp_user") or not cfg.get("smtp_password"):
        raise RuntimeError("Enter the SMTP username and app password first.")
    lines = [
        "Status: SMTP settings are working",
        "Sent at: {}".format(time.strftime("%Y-%m-%d %H:%M:%S")),
        "Recipients: {}".format(", ".join(cfg["recipients"])),
    ]
    _deliver(cfg, _build(cfg, "SkyGuard: test email", lines, None))
    note_sent()
