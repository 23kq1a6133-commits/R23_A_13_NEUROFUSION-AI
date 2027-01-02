"""Fine-tune a VideoMAE binary classifier from labelled video clips.

CSV format: video_path,label[,group]
Labels must be exactly non-violent or violent. group should identify a source video,
site, or recording session to prevent related clips crossing the train/test split.
Example: python -m tools.train_violence_videomae data/violence/labels.csv --out models/violence-finetuned
"""
import argparse, csv, json, random
from pathlib import Path
import cv2
import numpy as np

LABELS = {'non-violent': 0, 'violent': 1}


def read_rows(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError('CSV contains no labelled videos')
    for i, r in enumerate(rows, 2):
        r['label'] = r.get('label', '').strip().lower()
        if r['label'] not in LABELS:
            raise ValueError(f'Row {i}: label must be one of {list(LABELS)}')
        p = Path(r['video_path'])
        if not p.is_absolute(): p = Path(path).resolve().parent / p
        if not p.is_file(): raise FileNotFoundError(f'Row {i}: {p}')
        r['video_path'] = str(p)
        r['group'] = (r.get('group') or p.stem).strip()
    if set(r['label'] for r in rows) != set(LABELS):
        raise ValueError('Training data must contain both classes: non-violent and violent')
    return rows


def decode(path, n_frames):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened(): raise RuntimeError(f'Cannot open video: {path}')
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 2: cap.release(); raise RuntimeError(f'Video has fewer than 2 frames: {path}')
    frames=[]
    for pos in np.linspace(0, total-1, n_frames).round().astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(pos)); ok, frame=cap.read()
        if ok: frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) < 2: raise RuntimeError(f'Could not decode enough frames: {path}')
    while len(frames) < n_frames: frames.append(frames[-1])
    return frames[:n_frames]


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('csv'); ap.add_argument('--base-model', default='MCG-NJU/videomae-base-finetuned-kinetics')
    ap.add_argument('--out', default='models/violence-finetuned'); ap.add_argument('--epochs',type=int,default=4)
    ap.add_argument('--batch-size',type=int,default=2); ap.add_argument('--learning-rate',type=float,default=2e-5)
    ap.add_argument('--frames',type=int,default=16); ap.add_argument('--test-fraction',type=float,default=.2); ap.add_argument('--seed',type=int,default=42)
    a=ap.parse_args(argv)
    if a.epochs<1 or a.batch_size<1 or not 0<a.test_fraction<.5: ap.error('invalid training parameters')
    try:
        import torch
        from transformers import AutoModelForVideoClassification, AutoProcessor
    except ImportError: ap.error('Install requirements-violence.txt and requirements-dev.txt first')
    rows=read_rows(a.csv)
    # Split by group, never by individual clip.
    rng=random.Random(a.seed); groups=list({r['group'] for r in rows}); rng.shuffle(groups)
    if len(groups)<2: ap.error('Need at least two distinct groups for a leakage-resistant holdout split')
    test_groups=set(groups[:max(1,round(len(groups)*a.test_fraction))])
    train=[r for r in rows if r['group'] not in test_groups]; test=[r for r in rows if r['group'] in test_groups]
    if {r['label'] for r in train}!={'violent','non-violent'} or {r['label'] for r in test}!={'violent','non-violent'}:
        ap.error('Both classes must appear in both train and test groups; add more labelled groups')
    processor=AutoProcessor.from_pretrained(a.base_model)
    model=AutoModelForVideoClassification.from_pretrained(a.base_model, num_labels=2,
        id2label={0:'non-violent',1:'violent'}, label2id=LABELS, ignore_mismatched_sizes=True)
    device='cuda' if torch.cuda.is_available() else 'cpu'; model.to(device)
    def batch(items):
        clips=[decode(r['video_path'],a.frames) for r in items]
        encoded=processor(clips, return_tensors='pt')
        encoded={k:v.to(device) for k,v in encoded.items()}
        encoded['labels']=torch.tensor([LABELS[r['label']] for r in items],device=device)
        return encoded
    optimizer=torch.optim.AdamW(model.parameters(),lr=a.learning_rate)
    for epoch in range(a.epochs):
        rng.shuffle(train); model.train(); losses=[]
        for start in range(0,len(train),a.batch_size):
            data=batch(train[start:start+a.batch_size]); optimizer.zero_grad()
            out=model(**data); out.loss.backward(); optimizer.step(); losses.append(float(out.loss.detach().cpu()))
        print(f'Epoch {epoch+1}/{a.epochs}: train_loss={np.mean(losses):.4f}')
    model.eval(); y_true=[]; y_pred=[]
    with torch.inference_mode():
        for start in range(0,len(test),a.batch_size):
            items=test[start:start+a.batch_size]; logits=model(**{k:v for k,v in batch(items).items() if k!='labels'}).logits
            y_pred.extend(logits.argmax(-1).cpu().tolist()); y_true.extend(LABELS[r['label']] for r in items)
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    metrics={'base_model':a.base_model,'epochs':a.epochs,'train_clips':len(train),'test_clips':len(test),
      'train_groups':len({r['group'] for r in train}),'test_groups':len(test_groups),'device':device,
      'accuracy':float(accuracy_score(y_true,y_pred)),
      'confusion_matrix':confusion_matrix(y_true,y_pred,labels=[0,1]).tolist(),
      'classification_report':classification_report(y_true,y_pred,labels=[0,1],target_names=['non-violent','violent'],output_dict=True,zero_division=0)}
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True); model.save_pretrained(out,safe_serialization=True); processor.save_pretrained(out)
    (out/'training_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in metrics.items() if k not in ('classification_report',)},indent=2))
    print(f'Saved trained model to {out.resolve()}')
    return 0

if __name__=='__main__': raise SystemExit(main())
