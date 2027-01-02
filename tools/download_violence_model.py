"""Download/cache the configured Hugging Face video-classification model.

Example: python -m tools.download_violence_model --model HappyGook/videomae-violence-detector --out models/violence
"""
import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='HappyGook/videomae-violence-detector')
    parser.add_argument('--out', default='models/violence')
    args = parser.parse_args(argv)
    try:
        from transformers import AutoModelForVideoClassification, AutoProcessor
    except ImportError as exc:
        parser.error('Install optional dependencies first: pip install -r requirements-violence.txt')
    target = Path(args.out).resolve()
    target.mkdir(parents=True, exist_ok=True)
    AutoProcessor.from_pretrained(args.model).save_pretrained(target)
    AutoModelForVideoClassification.from_pretrained(args.model).save_pretrained(target, safe_serialization=True)
    print(f'Model and processor saved to {target}')
    print('Set NF_ACTION_MODEL_ID to this directory and NF_ACTION_LOCAL_FILES_ONLY=true for offline use.')
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
