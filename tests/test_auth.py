import pytest

import neurofusion.auth as auth


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "AUTH_DB", tmp_path / "accounts.db")


def test_register_login_and_duplicate_email():
    account = auth.register("Person@example.com", "a-very-long-password")
    assert account["email"] == "person@example.com"
    assert auth.authenticate("PERSON@example.com", "a-very-long-password")["user_id"] == account["user_id"]
    db = auth._connect()
    try:
        stored = db.execute("SELECT password_hash FROM users WHERE user_id=?", (account["user_id"],)).fetchone()[0]
        assert stored != "a-very-long-password"
        assert stored.startswith("$argon2")
    finally:
        db.close()
    assert auth.authenticate("person@example.com", "wrong-password") is None
    with pytest.raises(ValueError, match="already exists"):
        auth.register("person@example.com", "another-long-password")


def test_password_and_email_validation():
    with pytest.raises(ValueError, match="valid email"):
        auth.register("not-an-email", "a-very-long-password")
    with pytest.raises(ValueError, match="8 characters"):
        auth.register("person@example.com", "short")


def test_google_user_is_stable_and_has_profile():
    a = auth.upsert_google_user("Student@College.edu", "Ravi", "http://x/p.png")
    b = auth.upsert_google_user("student@college.edu", "Ravi K", "")
    assert a["user_id"] == b["user_id"]
    u = auth.get_user(a["user_id"])
    assert u["name"] == "Ravi K" and u["picture"] == "http://x/p.png"
    assert u["provider"] == "google" and u["last_login"]
    assert auth.authenticate("student@college.edu", "!google") is None
    assert auth.authenticate("student@college.edu", "") is None


def test_persistent_session_roundtrip_and_revoke():
    acct = auth.register("keep@example.com", "a-very-long-password")
    token = auth.create_session(acct["user_id"])
    assert auth.validate_session(token)["email"] == "keep@example.com"
    db = auth._connect()
    try:
        assert db.execute("SELECT COUNT(*) FROM sessions WHERE token_hash=?", (token,)).fetchone()[0] == 0
    finally:
        db.close()
    assert auth.validate_session("bogus") is None
    auth.revoke_session(token)
    assert auth.validate_session(token) is None
    expired = auth.create_session(acct["user_id"], ttl_seconds=-1)
    assert auth.validate_session(expired) is None


def test_password_login_records_last_login():
    acct = auth.register("t@example.com", "a-very-long-password")
    assert auth.get_user(acct["user_id"])["last_login"] is None
    auth.authenticate("t@example.com", "a-very-long-password")
    assert auth.get_user(acct["user_id"])["last_login"]
