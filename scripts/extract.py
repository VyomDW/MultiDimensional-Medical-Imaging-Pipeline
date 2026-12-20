"""Frozen BrainIAC extraction on already registered, skull-stripped NIfTI scans."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from monai.transforms import Compose, EnsureChannelFirst, Resize, NormalizeIntensity


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def prepare(row, margin_mm):
    image = nib.load(row.image_path)
    array = image.get_fdata(dtype=np.float32)
    if array.ndim != 3 or not np.isfinite(array).all():
        raise ValueError('Expected finite 3D MRI.')
    if row.region != 'whole_brain':
        mask = nib.load(row.mask_path)
        if mask.shape != image.shape or not np.allclose(mask.affine, image.affine, atol=1e-4):
            raise ValueError('Mask and image must share shape and affine.')
        labels = [int(x) for x in str(row.mask_labels).split('|')]
        coords = np.where(np.isin(mask.get_fdata(), labels))
        if not len(coords[0]):
            raise ValueError('Selected region is empty.')
        margin = np.ceil(margin_mm / np.array(image.header.get_zooms()[:3])).astype(int)
        slices = tuple(slice(max(0, int(c.min())-int(m)), min(n, int(c.max())+int(m)+1))
                       for c, m, n in zip(coords, margin, array.shape))
        # Context-preserving bounding box, not a zeroed/masked image.
        array = array[slices]
    if not np.any(array != 0):
        raise ValueError('Image/crop is all zero.')
    transform = Compose([EnsureChannelFirst(channel_dim='no_channel'),
                         Resize((96, 96, 96), mode='trilinear'),
                         NormalizeIntensity(nonzero=True, channel_wise=True)])
    return transform(array).as_tensor().unsqueeze(0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--brainiac-src', default='vendor/BrainIAC/src')
    p.add_argument('--output', required=True)
    p.add_argument('--device', choices=['cpu', 'cuda', 'mps'], default='cpu')
    p.add_argument('--margin-mm', type=float, default=5)
    p.add_argument('--pooling', choices=['official_first_token', 'mean_tokens', 'both'],
                   default='official_first_token')
    args = p.parse_args()
    if args.margin_mm < 0:
        raise ValueError('Margin must be nonnegative.')
    manifest = pd.read_csv(args.manifest, dtype=str).fillna('')
    keys = ['patient_id', 'region', 'sequence']
    required = keys + ['image_path', 'mask_path', 'mask_labels']
    if not set(required) <= set(manifest) or manifest.duplicated(keys).any():
        raise ValueError('Manifest requires unique patient/region/sequence rows and template columns.')
    sys.path.insert(0, str(Path(args.brainiac_src).resolve()))
    from load_brainiac import load_brainiac
    torch.manual_seed(42)
    model = load_brainiac(args.checkpoint, args.device).eval()
    model.requires_grad_(False)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    signature = {'checkpoint_sha256': digest(args.checkpoint), 'margin_mm': args.margin_mm,
                 'encoding': 'context_bbox_resize96_nonzero_zscore_official_forward',
                 'device': args.device, 'torch': torch.__version__,
                 'pooling': args.pooling, 'extractor_sha256': digest(__file__)}
    metadata = out / 'extraction.json'
    if metadata.exists() and json.loads(metadata.read_text()) != signature:
        raise ValueError('Existing cache uses different settings. Use a new output directory.')
    metadata.write_text(json.dumps(signature, indent=2))
    rows, failures = [], []
    started = time.monotonic()
    for index, row in enumerate(manifest.itertuples(index=False), 1):
        try:
            source = dict(signature, image_sha256=digest(row.image_path),
                          mask_sha256=digest(row.mask_path) if row.region != 'whole_brain' else '',
                          patient_id=row.patient_id, region=row.region, sequence=row.sequence,
                          mask_labels=row.mask_labels)
            key = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
            cache = out / (key + '.npy')
            if cache.exists():
                vectors = np.load(cache, allow_pickle=False)
            else:
                with torch.inference_mode():
                    tokens = model.backbone(prepare(row, args.margin_mm).to(args.device))[0]
                    first = tokens[:, 0].cpu().numpy().reshape(-1)
                    mean = tokens.mean(dim=1).cpu().numpy().reshape(-1)
                    vectors = np.stack([first, mean])
                np.save(cache, vectors)
            if vectors.shape != (2, 768) or not np.isfinite(vectors).all():
                raise ValueError('Expected two finite 768-dimensional features.')
            for pooling, vector in zip(['official_first_token', 'mean_tokens'], vectors):
                if args.pooling not in ['both', pooling]:
                    continue
                rows.append(dict(patient_id=row.patient_id, region=row.region, sequence=row.sequence,
                                 pooling=pooling,
                                 **{f'feature_{i}': float(v) for i, v in enumerate(vector)}))
        except Exception as error:
            failures.append(dict(patient_id=row.patient_id, region=row.region, sequence=row.sequence,
                                 error=str(error)))
        if index % 25 == 0 or index == len(manifest):
            print(f'{index}/{len(manifest)} scans; failures={len(failures)}; '
                  f'elapsed={time.monotonic()-started:.1f}s', flush=True)
    pd.DataFrame(rows).to_csv(out / 'features.csv', index=False)
    (out / 'failures.json').write_text(json.dumps(failures, indent=2))
    print(f'Extracted {len(rows)} rows; {len(failures)} failures. See {out}.')
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
