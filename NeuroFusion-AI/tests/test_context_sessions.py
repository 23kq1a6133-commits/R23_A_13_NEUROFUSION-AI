from neurofusion.backend import context as context_module


def test_context_store_is_separate_per_session(tmp_path, monkeypatch):
    monkeypatch.setattr(context_module, "_session_key", lambda: "account-a")
    store_a = context_module.CTX.open_store(str(tmp_path / "a.db"))
    context_module.CTX.repo.add_camera("cam-a", "Camera A", "webcam")
    assert [c["camera_id"] for c in context_module.CTX.repo.cameras()] == ["cam-a"]

    monkeypatch.setattr(context_module, "_session_key", lambda: "account-b")
    store_b = context_module.CTX.open_store(str(tmp_path / "b.db"))
    assert [c["camera_id"] for c in context_module.CTX.repo.cameras()] == []
    context_module.CTX.repo.add_camera("cam-b", "Camera B", "webcam")
    assert [c["camera_id"] for c in context_module.CTX.repo.cameras()] == ["cam-b"]
    assert store_a is not store_b
    store_a.close()
    store_b.close()
