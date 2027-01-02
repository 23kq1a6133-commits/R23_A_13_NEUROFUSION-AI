import csv
from pathlib import Path
import pytest
from tools.train_violence_videomae import LABELS, read_rows


def test_violence_training_labels_are_binary():
    assert LABELS == {'non-violent': 0, 'violent': 1}


def test_read_rows_resolves_relative_video_paths_and_groups(tmp_path):
    video = tmp_path / 'clip.mp4'
    video.write_bytes(b'placeholder')
    csv_path = tmp_path / 'labels.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['video_path', 'label', 'group'])
        w.writeheader()
        w.writerow({'video_path': 'clip.mp4', 'label': 'violent', 'group': 'session-a'})
        w.writerow({'video_path': 'clip.mp4', 'label': 'non-violent', 'group': 'session-b'})
    rows = read_rows(str(csv_path))
    assert all(Path(r['video_path']).is_absolute() for r in rows)
    assert [r['group'] for r in rows] == ['session-a', 'session-b']


def test_read_rows_rejects_unknown_label(tmp_path):
    video = tmp_path / 'clip.mp4'; video.write_bytes(b'x')
    csv_path = tmp_path / 'labels.csv'
    csv_path.write_text('video_path,label\nclip.mp4,maybe\n', encoding='utf-8')
    with pytest.raises(ValueError, match='label must be'):
        read_rows(str(csv_path))


def test_violence_setup_is_honest_about_checkpoint_and_dataset():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    guide = (root / "VIOLENCE_MODEL_SETUP.md").read_text(encoding="utf-8").lower()
    assert "not included" in guide
    assert "labelled video dataset" in guide
    assert "training_metrics.json" in guide


def test_action_adapter_documents_videomae_and_onnx():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    source = (root / "neurofusion/behaviour/action_recognition.py").read_text(encoding="utf-8")
    assert "VideoMAE and ONNX" in source
    assert "class VideoMAEViolenceClassifier" in source
