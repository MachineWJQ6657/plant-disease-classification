"""Exploratory diagnostic: what makes the PlantVillage-trained models call most PlantDoc photos late blight?

Uses the saved checkpoints of every seed (no retraining) and writes results/diagnostics.json:
  1. PlantVillage test photos with only the background changed (via PlantVillage's segmented images):
     black background, PlantDoc healthy-foliage background, and the leaf removed (background only).
  2. PlantDoc photos with lesion detail removed (blur), color removed (grayscale) or cropped to the centre.
  3. The 1024-d features before the last linear layer: spread of each PlantVillage training class and which
     class centre each PlantDoc photo is nearest to.
Needs the segmented PlantVillage images, which data.py extracts next to the color images.
"""
import argparse
import json
import random
from collections import OrderedDict
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image, ImageFilter
from scipy import ndimage

import train
from data import NAMES, disk_path, read_csv

LATE = NAMES.index('Late blight')
MEAN = torch.tensor(train.MEAN).view(1, 3, 1, 1)
STD = torch.tensor(train.STD).view(1, 3, 1, 1)


def rgb(root, canonical):
    return train.load_rgb(disk_path(root, canonical).read_bytes())


def segmented_path(canonical):
    p = PurePosixPath(canonical)
    return str(p.parent.parent.parent / 'segmented' / p.parent.name / (p.stem + '_final_masked.jpg'))


def leaf_and_mask(root, canonical):
    """128x128 color photo and a filled leaf mask from the matching segmented image (None if missing)."""
    seg_path = segmented_path(canonical)
    if not disk_path(root, seg_path).exists():
        return None
    seg = rgb(root, seg_path)
    mask = ndimage.binary_fill_holes(ndimage.binary_opening(seg.max(2) > 25, iterations=1))
    return rgb(root, canonical), mask


@torch.inference_mode()
def run(nets, images):
    """Per model: softmax probabilities and penultimate features."""
    x = (torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD
    out = {}
    for key, net in nets.items():
        probs, feats = [], []
        for xb in x.split(256):
            h = net.classifier[:-1](net.avgpool(net.features(xb)).flatten(1))
            feats.append(h.numpy()); probs.append(net.classifier[-1](h).softmax(1).numpy())
        out[key] = (np.concatenate(probs), np.concatenate(feats))
    return out


def score(out, y):
    acc = [float((p.argmax(1) == y).mean() * 100) for p, _ in out.values()]
    late = [float((p.argmax(1) == LATE).mean() * 100) for p, _ in out.values()]
    return dict(n=int(len(y)), accuracy=float(np.mean(acc)), late_blight_share=float(np.mean(late)),
                accuracy_per_model=acc, late_blight_share_per_model=late)


def main(data, results, threads):
    torch.set_num_threads(threads)
    protocol = json.loads((results / 'protocol.json').read_text(encoding='utf-8'))
    nets = OrderedDict()
    for seed in protocol['seeds']:
        for condition in protocol['conditions']:
            net = train.model(False)
            ckpt = torch.load(results / f'seed_{seed}' / f'{condition}.pt', map_location='cpu', weights_only=True)
            net.load_state_dict(ckpt['model'])
            nets[f'{seed}_{condition}'] = net.eval()
    rows = read_csv(results / 'manifest.csv')
    report = dict(models=list(nets), note='exploratory, run after the main study; no retraining')

    # 1. Same lab leaf, different background.
    pairs, y, missing = [], [], 0
    for r in (r for r in rows if r['split'] == 'pv_test'):
        lm = leaf_and_mask(data, r['path'])
        if lm is None:
            missing += 1
            continue
        pairs.append(lm); y.append(int(r['label']))
    y = np.array(y)
    pd_rows = [r for r in rows if r['split'] == 'pd_test']
    pd_imgs = [rgb(data, r['path']) for r in pd_rows]
    pd_y = np.array([int(r['label']) for r in pd_rows])
    foliage = [im for im, k in zip(pd_imgs, pd_y) if k == NAMES.index('Healthy')]
    rng = random.Random(0)

    def compose(color, mask, background):
        return np.where(mask[..., None], color, background).astype(np.uint8)

    pv = {
        'original': [c for c, _ in pairs],
        'black_background': [compose(c, m, 0) for c, m in pairs],
        'field_foliage_background': [compose(c, m, rng.choice(foliage)) for c, m in pairs],
        'leaf_removed': [compose(c, ~m, c[~m].mean(0).astype(np.uint8) if (~m).any() else 0) for c, m in pairs],
    }
    report['pv_test'] = {k: score(run(nets, v), y) for k, v in pv.items()}
    report['pv_test_missing_segmented'] = missing

    # 2. Field photos without lesion detail, without color, or cropped.
    pdv = {
        'original': pd_imgs,
        'blurred': [np.asarray(Image.fromarray(im).filter(ImageFilter.GaussianBlur(4))) for im in pd_imgs],
        'grayscale': [np.repeat(np.asarray(Image.fromarray(im).convert('L'))[..., None], 3, 2) for im in pd_imgs],
        'center_crop': [np.asarray(Image.fromarray(im).crop((32, 32, 96, 96)).resize((128, 128), Image.BILINEAR))
                        for im in pd_imgs],
    }
    pd_out = {}
    for k, v in pdv.items():
        out = run(nets, v)
        report.setdefault('pd_test', {})[k] = score(out, pd_y)
        if k == 'original':
            pd_out = out

    # 3. Feature space: class spread on a fixed training sample, nearest class centre of each field photo.
    by_class = OrderedDict()
    for r in (r for r in rows if r['split'] == 'pv_train'):
        by_class.setdefault(r['category'], []).append(r)
    rng = random.Random(0)
    sample = [r for v in by_class.values() for r in rng.sample(v, min(150, len(v)))]
    tr_imgs, tr_y = [], []
    for r in sample:
        lm = leaf_and_mask(data, r['path'])
        if lm is not None:
            tr_imgs.append(lm[0]); tr_y.append(int(r['label']))
    tr_y = np.array(tr_y)
    tr_out = run(nets, tr_imgs)
    spread, nearest, d_pd, d_pv = [], [], [], []
    for key in nets:
        f, fd = tr_out[key][1], pd_out[key][1]
        centres = np.stack([f[tr_y == c].mean(0) for c in range(len(NAMES))])
        spread.append([np.linalg.norm(f[tr_y == c] - centres[c], axis=1).mean() for c in range(len(NAMES))])
        dist = np.linalg.norm(fd[:, None] - centres[None], axis=2)
        nearest.append(np.bincount(dist.argmin(1), minlength=len(NAMES)) / len(fd) * 100)
        d_pd.append(dist.min(1).mean()); d_pv.append(np.linalg.norm(f - centres[tr_y], axis=1).mean())
    report['features'] = dict(
        train_sample=int(len(tr_y)),
        class_spread=dict(zip(NAMES, np.mean(spread, 0).round(3).tolist())),
        pd_nearest_centre_share=dict(zip(NAMES, np.mean(nearest, 0).round(2).tolist())),
        pd_distance_to_nearest_centre=float(np.mean(d_pd)), pv_distance_to_own_centre=float(np.mean(d_pv)))
    (results / 'diagnostics.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    for part in ('pv_test', 'pd_test'):
        for k, v in report[part].items():
            print(f"{part:8s} {k:26s} accuracy {v['accuracy']:5.1f}%  predicted late blight {v['late_blight_share']:5.1f}%")
    print(json.dumps(report['features'], indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--results', type=Path, default=Path('results'))
    p.add_argument('--threads', type=int, default=4)
    a = p.parse_args()
    main(a.data, a.results, a.threads)
