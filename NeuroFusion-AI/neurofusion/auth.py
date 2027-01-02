"""Persistent email/password authentication for the Streamlit dashboard."""
from __future__ import annotations

import hashlib
import re
import secrets
import sqlite3
import time
import uuid
from pathlib import Path

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from email_validator import EmailNotValidError, validate_email

AUTH_DB = Path(__file__).resolve().parents[1] / "data" / "accounts.db"
_hasher = PasswordHasher(time_cost=3, memory_cost=65536, parallelism=2)
# Brute-force protection: after MAX_FAILURES wrong passwords the account is locked for LOCKOUT_SECONDS.
MAX_FAILURES = 5
LOCKOUT_SECONDS = 15 * 60
_DUMMY_HASH = _hasher.hash("timing-equalisation-dummy")  # verified when the email is unknown
_EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")

def _connect():
    AUTH_DB.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(AUTH_DB, timeout=15)
    db.row_factory = sqlite3.Row
    db.execute("""CREATE TABLE IF NOT EXISTS users (
        user_id TEXT PRIMARY KEY, email TEXT NOT NULL UNIQUE COLLATE NOCASE,
        password_hash TEXT NOT NULL, created_at REAL NOT NULL)""")
    # Lightweight migration: profile columns added for Google sign-in / details page.
    have = {r["name"] for r in db.execute("PRAGMA table_info(users)")}
    for col, ddl in (("name", "TEXT"), ("picture", "TEXT"),
                     ("provider", "TEXT NOT NULL DEFAULT 'password'"), ("last_login", "REAL")):
        if col not in have:
            db.execute(f"ALTER TABLE users ADD COLUMN {col} {ddl}")
    db.execute("""CREATE TABLE IF NOT EXISTS login_attempts (
        email TEXT PRIMARY KEY COLLATE NOCASE, failures INTEGER NOT NULL DEFAULT 0,
        locked_until REAL NOT NULL DEFAULT 0, last_failure REAL NOT NULL DEFAULT 0)""")
    db.execute("""CREATE TABLE IF NOT EXISTS sessions (
        token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL, created_at REAL NOT NULL,
        expires_at REAL NOT NULL)""")
    db.commit()
    return db

# Google accounts have no password; this value can never match an Argon2 hash.
_NO_PASSWORD = "!google"

def normalize_email(email: str) -> str:
    value = (email or "").strip()
    if len(value) > 254 or not _EMAIL_RE.match(value):
        raise ValueError("Enter a valid email address.")
    try:
        return validate_email(value, check_deliverability=False).normalized.lower()
    except EmailNotValidError:
        raise ValueError("Enter a valid email address.") from None

def register(email: str, password: str):
    email = normalize_email(email)
    if len(password or "") < 8:
        raise ValueError("Password must contain at least 8 characters.")
    if len(password) > 1024:
        raise ValueError("Password is too long.")
    uid = str(uuid.uuid4())
    digest = _hasher.hash(password)
    db = _connect()
    try:
        with db:
            db.execute("INSERT INTO users(user_id,email,password_hash,created_at) VALUES(?,?,?,?)",
                       (uid, email, digest, time.time()))
    except sqlite3.IntegrityError:
        raise ValueError("An account with this email address already exists.") from None
    finally:
        db.close()
    return {"user_id": uid, "email": email}

class LockedOut(ValueError):
    """Raised when too many failed logins were made for an email."""


def _lock_remaining(db, email):
    row = db.execute("SELECT locked_until FROM login_attempts WHERE email=?", (email,)).fetchone()
    return max(0.0, row["locked_until"] - time.time()) if row else 0.0


def _record_failure(db, email):
    now = time.time()
    with db:
        row = db.execute("SELECT failures,last_failure FROM login_attempts WHERE email=?", (email,)).fetchone()
        failures = 1 if not row or now - row["last_failure"] > LOCKOUT_SECONDS else row["failures"] + 1
        locked = now + LOCKOUT_SECONDS if failures >= MAX_FAILURES else 0
        db.execute("INSERT INTO login_attempts(email,failures,locked_until,last_failure) VALUES(?,?,?,?) "
                   "ON CONFLICT(email) DO UPDATE SET failures=excluded.failures, locked_until=excluded.locked_until, "
                   "last_failure=excluded.last_failure", (email, failures, locked, now))


def authenticate(email: str, password: str):
    """Return the account on success, None on failure; raises LockedOut after repeated failures."""
    try:
        email = normalize_email(email)
    except ValueError:
        return None
    db = _connect()
    try:
        remaining = _lock_remaining(db, email)
        if remaining > 0:
            raise LockedOut(f"Too many failed attempts. Try again in {int(remaining // 60) + 1} minute(s).")
        row = db.execute("SELECT user_id,email,password_hash FROM users WHERE email=?", (email,)).fetchone()
        stored = row["password_hash"] if row else _DUMMY_HASH  # same work whether or not the email exists
        try:
            _hasher.verify(stored, password or "")
            ok = row is not None
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            ok = False
        if not ok:
            _record_failure(db, email)
            return None
        with db:
            db.execute("DELETE FROM login_attempts WHERE email=?", (email,))
    finally:
        db.close()
    if _hasher.check_needs_rehash(row["password_hash"]):
        db = _connect()
        try:
            with db:
                db.execute("UPDATE users SET password_hash=? WHERE user_id=?",
                           (_hasher.hash(password), row["user_id"]))
        finally:
            db.close()
    record_login(row["user_id"])
    return {"user_id": row["user_id"], "email": row["email"]}


# ---------------------------------------------------------------- profile / Google

def record_login(user_id: str):
    db = _connect()
    try:
        with db:
            db.execute("UPDATE users SET last_login=? WHERE user_id=?", (time.time(), user_id))
    finally:
        db.close()

def get_user(user_id: str):
    """Return the stored account details (never the password hash) or None."""
    db = _connect()
    try:
        row = db.execute("SELECT user_id,email,name,picture,provider,created_at,last_login "
                         "FROM users WHERE user_id=?", (user_id,)).fetchone()
    finally:
        db.close()
    return dict(row) if row else None

def upsert_google_user(email: str, name: str = "", picture: str = ""):
    """Create (first visit) or update (later visits) the account for a Google identity.

    The same email always maps to the same user_id, so cameras, alerts and history
    stay attached to the account whichever way the person signs in.
    """
    email = normalize_email(email)
    name = (name or "").strip()[:200] or None
    picture = (picture or "").strip()[:1000] or None
    db = _connect()
    try:
        with db:
            row = db.execute("SELECT user_id FROM users WHERE email=?", (email,)).fetchone()
            if row:
                uid = row["user_id"]
                db.execute("UPDATE users SET name=COALESCE(?,name), picture=COALESCE(?,picture), "
                           "last_login=? WHERE user_id=?", (name, picture, time.time(), uid))
            else:
                uid = str(uuid.uuid4())
                now = time.time()
                db.execute("INSERT INTO users(user_id,email,password_hash,created_at,name,picture,"
                           "provider,last_login) VALUES(?,?,?,?,?,?,?,?)",
                           (uid, email, _NO_PASSWORD, now, name, picture, "google", now))
    finally:
        db.close()
    return {"user_id": uid, "email": email}

def update_name(user_id: str, name: str):
    db = _connect()
    try:
        with db:
            db.execute("UPDATE users SET name=? WHERE user_id=?", ((name or "").strip()[:200] or None, user_id))
    finally:
        db.close()

# ------------------------------------------------------- persistent ("remember me")

def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()

def create_session(user_id: str, ttl_seconds: float = 30 * 24 * 3600) -> str:
    """Issue a random token; only its SHA-256 is stored, so a DB leak cannot be replayed."""
    token = secrets.token_urlsafe(32)
    now = time.time()
    db = _connect()
    try:
        with db:
            db.execute("DELETE FROM sessions WHERE expires_at<?", (now,))
            db.execute("INSERT INTO sessions(token_hash,user_id,created_at,expires_at) VALUES(?,?,?,?)",
                       (_hash_token(token), user_id, now, now + ttl_seconds))
    finally:
        db.close()
    return token

def validate_session(token: str):
    if not isinstance(token, str) or not token or len(token) > 200:
        return None
    db = _connect()
    try:
        row = db.execute("SELECT u.user_id,u.email FROM sessions s JOIN users u ON u.user_id=s.user_id "
                         "WHERE s.token_hash=? AND s.expires_at>?", (_hash_token(token), time.time())).fetchone()
    finally:
        db.close()
    return {"user_id": row["user_id"], "email": row["email"]} if row else None

def revoke_session(token: str):
    if not token:
        return
    db = _connect()
    try:
        with db:
            db.execute("DELETE FROM sessions WHERE token_hash=?", (_hash_token(token),))
    finally:
        db.close()


def revoke_user_sessions(user_id: str) -> int:
    """Sign a user out on every device (deletes all their remember-me tokens). Returns how many were removed."""
    db = _connect()
    try:
        with db:
            return db.execute("DELETE FROM sessions WHERE user_id=?", (user_id,)).rowcount
    finally:
        db.close()
