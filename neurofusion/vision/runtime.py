"""CPU thread limits so PyTorch leaves cores free for the camera thread and the dashboard."""
import logging
import os

log = logging.getLogger("neurofusion.detection")
_done = False


def limit_torch_threads():
    """NF_TORCH_THREADS overrides; default is (CPU cores - 2), at least 1. Idempotent."""
    global _done
    if _done:
        return
    _done = True
    try:
        import torch
        want = os.environ.get("NF_TORCH_THREADS", "").strip()
        n = int(want) if want.isdigit() and int(want) > 0 else max(1, (os.cpu_count() or 4) - 2)
        torch.set_num_threads(n)
        log.info("PyTorch limited to %d CPU threads", n)
    except Exception:  # torch missing (tests) or already running parallel work
        log.debug("Could not limit torch threads", exc_info=True)
