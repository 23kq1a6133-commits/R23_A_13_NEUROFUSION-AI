from fastapi.testclient import TestClient

from neurofusion import auth
from neurofusion.backend import context
from neurofusion.backend.app import create_app


def test_each_login_reaches_only_its_own_data(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "AUTH_DB", tmp_path / "accounts.db")
    monkeypatch.setattr(context, "PROJECT_ROOT", tmp_path)
    client = TestClient(create_app())

    def login(email):
        auth.register(email, "password-123")
        r = client.post("/api/login", json={"email": email, "password": "password-123"})
        return {"Authorization": "Bearer " + r.json()["token"]}

    a, b = login("a@example.com"), login("b@example.com")
    body = {"camera_id": "CAM_A", "name": "Gate", "type": "webcam"}
    assert client.post("/api/cameras", json=body, headers=a).status_code == 201
    assert [c["camera_id"] for c in client.get("/api/cameras", headers=a).json()] == ["CAM_A"]
    assert client.get("/api/cameras", headers=b).json() == []
    assert client.get("/api/cameras", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.post("/api/logout", headers=a).status_code == 204
    assert client.get("/api/cameras", headers=a).status_code == 401
