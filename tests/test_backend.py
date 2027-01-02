import os
import unittest
import unittest.mock

from neurofusion.backend.repository import Conflict, Repository
from neurofusion.fusion import EvidenceStore, FusionConfig, FusionRunner
from tests.test_fusion import T, audio, crowd, src, vision


def make():
    store = EvidenceStore(":memory:")
    repo = Repository(store)
    runner = FusionRunner(FusionConfig(medium=0.1), lambda: src(vision(t=T), crowd(cong=True, unusual=True, t=T), audio(0.02, T), alive=False), store)
    runner.recorder = repo.record
    return repo, runner


class BackendTests(unittest.TestCase):
    def test_camera_crud_and_validation(self):
        repo, _ = make()
        cam = repo.add_camera("CAM_01", "Gate", "rtsp", "rtsp://admin:secret@10.0.0.5:554/stream")
        self.assertNotIn("secret", cam["url_ref"])
        self.assertEqual(cam["status"], "idle")
        with self.assertRaises(Conflict):
            repo.add_camera("CAM_01", "Dup", "rtsp")
        for bad in (("bad id", "x", "rtsp"), ("C2", "x", "ftp"), ("C3", "x", "rtsp", "file:///etc/passwd")):
            with self.assertRaises(ValueError):
                repo.add_camera(*bad)
        repo.delete_camera("CAM_01")
        with self.assertRaises(KeyError):
            repo.delete_camera("CAM_01")

    def test_recorder_persists_real_module_outputs(self):
        repo, runner = make()
        runner.tick(now=T)
        runner.tick(now=T)  # same timestamp: no duplicate rows
        self.assertEqual(len(repo.detections("CAM_01")), 1)
        self.assertEqual(repo.detections("CAM_01")[0]["person_count"], 8)
        self.assertEqual(repo.crowd("CAM_01")[0]["congestion"], 1)
        self.assertEqual(repo.cameras(now=T)[0]["status"], "active")
        self.assertEqual(repo.cameras(now=T + 60)[0]["status"], "idle")
        self.assertIn("fusion", [c["name"] for c in repo.components()])

    def test_alert_lifecycle(self):
        repo, runner = make()
        runner.tick(now=T)
        alert = repo.alerts()[0]
        self.assertEqual(alert["status"], "open")
        self.assertEqual(repo.set_alert_status(alert["alert_id"], "acknowledged")["status"], "acknowledged")
        self.assertEqual(repo.set_alert_status(alert["alert_id"], "resolved")["status"], "resolved")
        with self.assertRaises(Conflict):
            repo.set_alert_status(alert["alert_id"], "acknowledged")
        with self.assertRaises(ValueError):
            repo.set_alert_status(alert["alert_id"], "deleted")
        with self.assertRaises(KeyError):
            repo.alert("nope")

    def test_human_review_records_correct_or_false_alarm(self):
        repo, runner = make()
        runner.tick(now=T)
        alert = repo.alerts()[0]
        self.assertIsNone(alert["human_review"])
        review = repo.review_alert(alert["alert_id"], "incorrect", "operator@example.com", "Sports activity")
        self.assertEqual(review["decision"], "incorrect")
        self.assertEqual(repo.alert(alert["alert_id"])["human_review"]["note"], "Sports activity")
        updated = repo.review_alert(alert["alert_id"], "correct", "supervisor@example.com")
        self.assertEqual(updated["decision"], "correct")
        with self.assertRaises(ValueError):
            repo.review_alert(alert["alert_id"], "maybe", "operator")
        with self.assertRaises(KeyError):
            repo.review_alert("MISSING", "correct", "operator")

    def test_history_filters_and_evidence(self):
        repo, runner = make()
        runner.tick(now=T)
        ev = repo.history(camera_id="CAM_01")[0]
        self.assertEqual(len(repo.history(camera_id="OTHER")), 0)
        self.assertEqual(len(repo.history(since=T + 10)), 0)
        self.assertEqual(len(repo.history(risk=ev["risk_level"], since=T - 1, until=T + 1)), 1)
        bundle = repo.evidence(ev["event_id"])
        self.assertEqual(len(bundle["modalities"]), 5)
        self.assertIn("summary", bundle["event"]["explanation"])
        with self.assertRaises(KeyError):
            repo.evidence("EVT_NONE")

    def test_sql_injection_is_inert(self):
        repo, _ = make()
        self.assertEqual(repo.alerts(status="open'; DROP TABLE cameras;--"), [])
        self.assertEqual(repo.cameras(), [])


try:
    from fastapi.testclient import TestClient

    from neurofusion.backend.app import create_app
    from neurofusion.backend.context import CTX
except ImportError:
    TestClient = None


@unittest.skipIf(TestClient is None, "fastapi/httpx not installed")
class ApiTests(unittest.TestCase):
    def setUp(self):
        CTX.store = CTX.repo = CTX.runner = CTX.engine = None
        CTX.open_store(":memory:")
        self.key = "test-key-0123456789abcdef"
        patcher = unittest.mock.patch.dict(os.environ, {"NF_API_KEY": self.key})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = TestClient(create_app(), headers={"X-API-Key": self.key})

    def test_health_cameras_and_errors(self):
        self.assertEqual(self.client.get("/api/health").json()["status"], "ok")
        body = {"camera_id": "CAM_01", "name": "Gate", "type": "rtsp"}
        self.assertEqual(self.client.post("/api/cameras", json=body).status_code, 201)
        self.assertEqual(self.client.post("/api/cameras", json=body).status_code, 409)
        self.assertEqual(self.client.post("/api/cameras", json={**body, "camera_id": "bad id"}).status_code, 422)
        self.assertEqual(self.client.get("/api/cameras/NOPE/status").status_code, 404)
        self.assertEqual(self.client.delete("/api/cameras/CAM_01").status_code, 204)

    def test_alert_patch_and_websocket(self):
        runner = FusionRunner(FusionConfig(medium=0.1), lambda: src(vision(t=T), crowd(cong=True, unusual=True, t=T)), CTX.store)
        runner.recorder = CTX.repo.record
        runner.tick(now=T)
        aid = self.client.get("/api/alerts").json()[0]["alert_id"]
        self.assertEqual(self.client.patch(f"/api/alerts/{aid}/status", json={"status": "acknowledged"}).json()["status"], "acknowledged")
        self.assertEqual(self.client.patch(f"/api/alerts/{aid}/status", json={"status": "bogus"}).status_code, 422)
        with self.client.websocket_connect("/ws/monitoring", headers={"X-API-Key": self.key}) as ws:
            self.assertIn("open_alerts", ws.receive_json())

    def test_api_is_locked_without_a_key_and_rejects_wrong_keys(self):
        anon = TestClient(create_app())
        self.assertEqual(anon.get("/api/health").status_code, 401)  # key configured, none supplied
        self.assertEqual(anon.get("/api/health", headers={"X-API-Key": "wrong"}).status_code, 401)
        with self.assertRaises(Exception):
            with anon.websocket_connect("/ws/monitoring"):
                pass
        with unittest.mock.patch.dict(os.environ, {"NF_API_KEY": ""}):  # no key configured at all -> fail closed
            self.assertEqual(anon.get("/api/health").status_code, 503)
            with unittest.mock.patch.dict(os.environ, {"NF_API_ALLOW_ANON": "true"}):  # explicit local-dev opt-in
                self.assertEqual(anon.get("/api/health").status_code, 200)


if __name__ == "__main__":
    unittest.main()
