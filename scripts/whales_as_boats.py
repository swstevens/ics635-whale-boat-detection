"""Test whales that Faster R-CNN (frcnn_main) detects only as a boat, at the 'find' cutoffs.

Prints each case (chip, location group, date, certainty, scores) and writes
reports/figures/appendix_whales_as_boats.png. Predictions are cached in
checkpoints/executed/frcnn_main_preds.pkl (delete it to recompute; needs the GPU, ~2 min).
Run: uv run python scripts/whales_as_boats.py
"""

import json
import pickle
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, 'src')
from whaleboat.data import read_chip
from whaleboat.detection import (
    PIXEL_M,
    ChipCache,
    evaluate_detections,
    load_detection_chips,
    make_det_loader,
    stretch_to_uint8,
    threshold_fbeta,
)
from whaleboat.detectors import build_detector, predict_loader

R = 10 / PIXEL_M
chips = load_detection_chips(
    ['original', 'skysat'], Path('data/whale/data'), Path('data/skysat_chips_500')
)
by = {c['name']: c for c in chips}
run = json.load(open('checkpoints/frcnn_main/run.json'))
parts = {k: [by[n] for n in run['split'][k]] for k in ['val', 'test']}
pk = Path('checkpoints/executed/frcnn_main_preds.pkl')
if pk.exists():
    P = pickle.load(open(pk, 'rb'))
else:
    ck = torch.load('checkpoints/frcnn_main/detector.pt', map_location='cpu', weights_only=True)
    det = build_detector('faster_rcnn', 500, run['params'], pretrained=False)
    det.load_state_dict(ck['model_state_dict'])
    det = det.cuda().eval()
    cache = ChipCache(parts['val'] + parts['test'], run['band_lo'], run['band_hi'])
    P = {
        k: predict_loader(
            det, make_det_loader(cs, cache, 4, 1.0), 1.0, torch.device('cuda'), amp=True
        )
        for k, cs in parts.items()
    }
    pickle.dump(P, open(pk, 'wb'))
thr = {
    k: threshold_fbeta(evaluate_detections(P['val'], parts['val'], R)[k], 2.0)
    for k in ['whale', 'boat']
}
cases = []
for c in parts['test']:
    dets = P['test'].get(c['name'], [])
    for p in c['points']:
        if p['cls'] != 'whale' or p['ignore']:
            continue
        near = [d for d in dets if np.hypot(d['x'] - p['x'], d['y'] - p['y']) <= R]
        w = [d for d in near if d['cls'] == 'whale' and d['score'] >= thr['whale']]
        b = [d for d in near if d['cls'] == 'boat' and d['score'] >= thr['boat']]
        if not w and b:
            bw = max([d['score'] for d in near if d['cls'] == 'whale'], default=0)
            cases.append((c, p, max(b, key=lambda d: d['score']), bw))
print(
    f'{len(cases)} test whales found only as boat '
    f'(cutoffs whale {thr["whale"]:.3f}, boat {thr["boat"]:.3f})'
)
whale_groups = {
    c['group']
    for c in parts['test']
    if any(q['cls'] == 'whale' and not q['ignore'] for q in c['points'])
}
print(f'test groups with any whale: {len(whale_groups)}')
for c, p, b, bw in cases:
    others = sum(1 for q in c['points'] if q['cls'] == 'whale' and not q['ignore'])
    print(
        f'{c["name"]:<45} group={c["group"]:<28} date={c["date"]:<22} certainty={p["certainty"]} '
        f'boat score={b["score"]:.2f} best whale score={bw:.2f} whales on chip={others}'
    )
H = 40  # half-size in px (20 m)
fig, axes = plt.subplots(2, len(cases), figsize=(2.3 * len(cases), 4.8), squeeze=False)
for i, (c, p, b, bw) in enumerate(cases):
    img = stretch_to_uint8(read_chip(c['path']), run['band_lo'], run['band_hi']).transpose(1, 2, 0)
    for row, h in [(0, H), (1, 125)]:
        ax = axes[row, i]
        x0, y0 = int(p['x']) - h, int(p['y']) - h
        pad = np.pad(img, ((h, h), (h, h), (0, 0)))
        ax.imshow(pad[y0 + h : y0 + 3 * h, x0 + h : x0 + 3 * h])
        ax.plot(p['x'] - x0, p['y'] - y0, '+', color='cyan', ms=12, mew=1.5)
        ax.plot(
            b['x'] - x0, b['y'] - y0, 's', mfc='none', mec='red', ms=12 if row == 0 else 6, mew=1.5
        )
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0, i].set_title(
        f'{i + 1}: cert {p["certainty"]}\nboat {b["score"]:.2f} / whale {bw:.2f}', fontsize=8
    )
axes[1, 0].set_ylabel('125 m context', fontsize=8)
axes[0, 0].set_ylabel('40 m crop', fontsize=8)
fig.suptitle(
    'Test whales Faster R-CNN detected only as boat '
    '(cyan + = whale label, red box = boat detection)',
    fontsize=9,
)
fig.tight_layout()
fig.savefig('reports/figures/appendix_whales_as_boats.png', dpi=200)
