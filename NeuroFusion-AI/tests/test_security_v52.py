"""v5.2: stream-token expiry, safe API session fallback, session revocation, data retention."""
import time
from types import SimpleNamespace as NS

from neurofusion import auth
from neurofusion.backend import stream
from neurofusion.backend.context import Context
from neurofusion.fusion import EvidenceStore, FusionConfig, FusionRunner
from tests.test_fusion import T, crowd, src, vision


def test_stream_token_expires(monkeypatch):
    monkeypatch.setattr(stream, "TOKEN_TTL_S", 0.05)
    token = stream.register(NS(), None)
    assert stream.lookup(token) is not None
    time.sleep(0.08)
    assert stream.lookup(token) is None and token not in stream._REG and token not in stream._EXP


def test_stream_registry_cap_also_drops_expiry_entries(monkeypatch):
    monkeypatch.setattr(stream, "MAX_STREAMS", 3)
    tokens = [stream.register(NS(), None) for _ in range(6)]
    assert stream.lookup(tokens[0]) is None and stream.lookup(tokens[-1]) is not None
    assert set(stream._REG) == set(stream._EXP)


def _attach(ctx, monkeypatch, key):
    from neurofusion.backend import context as c
    monkeypatch.setattr(c, "_session_key", lambda: key)
    ctx.open_store(":memory:")
    ctx.attach("m-" + key, "e-" + key, type("R", (), {"recorder": None})())


def test_api_thread_gets_no_data_when_several_users_are_live(monkeypatch):
    from neurofusion.backend import context as c
    ctx = Context()
    _attach(ctx, monkeypatch, "alice")
    monkeypatch.setattr(c, "_session_key", lambda: "default")
    assert ctx.manager is None                 # no login: never borrow, even with one live session
    _attach(ctx, monkeypatch, "bob")
    monkeypatch.setattr(c, "_session_key", lambda: "default")
    assert ctx.manager is None and not ctx.live  # two live sessions: never guess whose data to show


def test_sign_out_everywhere_revokes_all_tokens(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "AUTH_DB", tmp_path / "accounts.db")
    acct = auth.register("multi@example.com", "a-very-long-password")
    other = auth.register("other@example.com", "a-very-long-password")
    t1, t2, t3 = auth.create_session(acct["user_id"]), auth.create_session(acct["user_id"]), auth.create_session(other["user_id"])
    assert auth.revoke_user_sessions(acct["user_id"]) == 2
    assert auth.validate_session(t1) is None and auth.validate_session(t2) is None
    assert auth.validate_session(t3)  # other users are untouched


def test_retention_purges_old_rows_but_keeps_open_alert_events():
    store = EvidenceStore(":memory:")
    from neurofusion.backend.repository import Repository
    repo = Repository(store)
    runner = FusionRunner(FusionConfig(medium=0.1), lambda: src(vision(t=T), crowd(cong=True, unusual=True, t=T)), store)
    runner.recorder = repo.record
    runner.tick(now=T)
    assert repo.detections() and repo.alerts(status="open")
    day = 86400
    assert store.purge_older_than(30, now=T + 5 * day) == 0           # still inside retention
    assert store.purge_older_than(0, now=T + 999 * day) == 0           # 0 disables purging
    store.purge_older_than(30, now=T + 40 * day)
    assert not repo.detections() and not repo.crowd()                  # raw observations removed
    assert repo.alerts(status="open") and repo.history()               # event behind an OPEN alert is kept
    repo.set_alert_status(repo.alerts()[0]["alert_id"], "resolved")
    store.purge_older_than(30, now=T + 40 * day)
    assert not repo.alerts() and not repo.history()                    # handled alerts age out too


def test_retention_runs_when_a_store_is_opened(tmp_path, monkeypatch):
    path = tmp_path / "u.db"
    s = EvidenceStore(str(path))
    s.execute("INSERT INTO cameras VALUES ('c','c','webcam',NULL,'registered',1)")
    s.execute("INSERT INTO detections (camera_id, ts, person_count, mean_confidence, boxes) VALUES ('c', 1.0, 1, 0.9, '[]')")
    s.close()
    monkeypatch.setenv("NF_RETENTION_DAYS", "30")
    ctx = Context()
    store = ctx.open_store(str(path))
    assert store.rows("SELECT COUNT(*) AS n FROM detections")[0]["n"] == 0
    store.close()
