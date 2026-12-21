"""Exploratory frozen 2D ImageNet CNN baseline; same 29 development patients."""
import argparse
import copy
import hashlib
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from monai.networks.nets import resnet18
from sklearn.metrics import roc_auc_score

import enhancement_pilot as pilot

BASE = pilot.ROOT/'outputs/enhancement_crop_v1'
OUT = pilot.ROOT/'outputs/enhancement_cnn_v1'
WEIGHTS = pilot.ROOT/'checkpoints/resnet18-f37072fd.pth'
# Verify the exact official ImageNet checkpoint, not a randomly initialized CNN.
EXPECTED_SHA = 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'
PROTOCOL = copy.deepcopy(pilot.PROTOCOL)
PROTOCOL.update(region='whole_tumor', pooling='mean_slices', feature_dim=512,
                extractor_script='scripts/enhancement_cnn.py', encoder='ImageNet1K ResNet18 frozen',
                slices=5, slice_fractions=[0.1, 0.3, 0.5, 0.7, 0.9], margin_mm=5,
                image_size=224, intensity='per-volume nonzero percentiles 1 and 99, clip 0..1',
                normalization='replicated grayscale; ImageNet mean/std',
                comparison='Secondary 2D baseline after inspecting BrainIAC results')
PROTOCOL['limitations'].extend(['Expert-mask-assisted localization',
    'Natural-image pretraining domain mismatch',
    '2D slices, image resolution and preprocessing differ from the 3D BrainIAC baseline'])


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def slices_from_volume(image_path, mask_path):
    # Canonical orientation makes axis 2 axial for all inputs. No cohort-wide
    # intensity statistics are learned: each scan determines its own percentiles.
    image = nib.as_closest_canonical(nib.load(image_path))
    mask = nib.as_closest_canonical(nib.load(mask_path))
    array = image.get_fdata(dtype=np.float32)
    labels = mask.get_fdata(dtype=np.float32)
    if array.shape != labels.shape or not np.allclose(image.affine, mask.affine, atol=1e-4):
        raise ValueError('Image/mask geometry mismatch')
    if array.ndim != 3 or not np.isfinite(array).all() or not np.isfinite(labels).all():
        raise ValueError('Expected finite 3D inputs')
    if not set(np.unique(labels)) <= {0, 1, 2, 3}:
        raise ValueError('Unexpected mask codes')
    coords = np.where(np.isin(labels, [1, 2, 3]))
    if not len(coords[0]):
        raise ValueError('Empty tumor mask')
    values = array[array != 0]
    low, high = np.percentile(values, [1, 99])
    if high <= low:
        raise ValueError('Degenerate intensity range')
    normalized = np.clip((array-low)/(high-low), 0, 1)
    margin = np.ceil(5/np.array(image.header.get_zooms()[:3])).astype(int)
    bounds = [(max(0, int(c.min())-int(m)), min(n, int(c.max())+int(m)+1))
              for c, m, n in zip(coords, margin, array.shape)]
    # Select five positions through the tumor's axial extent, without using the
    # enhancement label or choosing the best-looking slices after scoring.
    z = np.rint(coords[2].min()+np.array(PROTOCOL['slice_fractions'])*np.ptp(coords[2])).astype(int)
    planes = np.stack([normalized[bounds[0][0]:bounds[0][1], bounds[1][0]:bounds[1][1], k]
                       for k in z]).copy()
    batch = F.interpolate(torch.from_numpy(planes).float().unsqueeze(1), size=(224, 224),
                          mode='bilinear', align_corners=False, antialias=True).repeat(1, 3, 1, 1)
    # Three identical channels adapt grayscale MRI to the pretrained RGB input.
    mean = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
    return (batch-mean)/std


def extract():
    for name, expected in json.loads((BASE/'prepared_hashes.json').read_text()).items():
        if digest(BASE/name) != expected:
            raise ValueError('Crop input changed: ' + name)
    if digest(WEIGHTS) != EXPECTED_SHA:
        raise ValueError('Checkpoint fingerprint mismatch')
    OUT.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(PROTOCOL, indent=2)
    if (OUT/'protocol.json').exists() and (OUT/'protocol.json').read_text() != serialized:
        raise ValueError('Existing protocol differs')
    (OUT/'protocol.json').write_text(serialized)
    for name in ['cohort.csv', 'manifest.csv', 'duplicate_audit.csv', 'leakage_checks.json']:
        shutil.copyfile(BASE/name, OUT/name)
    (OUT/'prepared_hashes.json').write_text(json.dumps({name: digest(OUT/name) for name in
        ['cohort.csv', 'manifest.csv', 'duplicate_audit.csv', 'leakage_checks.json']}, indent=2))
    (OUT/'baseline_hashes.json').write_text(json.dumps({name: digest(BASE/name) for name in
        ['predictions.csv', 'fold_membership.csv', 'results.json']}, indent=2))
    manifest = pd.read_csv(OUT/'manifest.csv')
    cohort = pd.read_csv(OUT/'cohort.csv')
    registry = pd.read_csv(pilot.ROOT/'data/phase1_necrosis_reviewed/patients.csv')
    if not set(cohort.case_id) <= set(registry.loc[registry.split.eq('development'), 'patient_id']):
        raise ValueError('Nondevelopment patient')
    if len(manifest) != 58 or set(manifest.patient_id) != set(cohort.case_id):
        raise ValueError('Manifest mismatch')
    # This MONAI 2D ResNet18 configuration matches the official checkpoint keys.
    # Strict loading prevents silently leaving layers randomly initialized.
    torch.set_num_threads(4)
    model = resnet18(spatial_dims=2, n_input_channels=3, conv1_t_stride=2,
                     num_classes=1000, bias_downsample=False)
    model.load_state_dict(torch.load(WEIGHTS, map_location='cpu', weights_only=True), strict=True)
    model.fc = torch.nn.Identity()  # remove the 1,000 natural-object classification head
    model.eval().requires_grad_(False)  # also freeze BatchNorm running statistics
    rows, sources = [], []
    for i, row in enumerate(manifest.itertuples(index=False), 1):
        with torch.inference_mode():
            features = model(slices_from_volume(row.image_path, row.mask_path)).mean(dim=0).numpy()
        if features.shape != (512,) or not np.isfinite(features).all():
            raise ValueError('Invalid CNN features')
        rows.append(dict(patient_id=row.patient_id, region='whole_tumor', sequence=row.sequence,
                         pooling='mean_slices', **{f'feature_{j}': float(v) for j, v in enumerate(features)}))
        sources.append(dict(patient_id=row.patient_id, sequence=row.sequence,
                            image_sha256=digest(row.image_path), mask_sha256=digest(row.mask_path)))
        if i % 10 == 0 or i == len(manifest):
            print(f'{i}/58 CNN inputs processed', flush=True)
    folder = OUT/'features'
    folder.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(folder/'features.csv', index=False)
    pd.DataFrame(sources).to_csv(folder/'sources.csv', index=False)
    (folder/'failures.json').write_text('[]')
    (folder/'extraction.json').write_text(json.dumps(dict(checkpoint_sha256=digest(WEIGHTS),
        extractor_sha256=digest(__file__), monai='1.3.2', torch=torch.__version__,
        source_url='https://download.pytorch.org/models/resnet18-f37072fd.pth',
        protocol=PROTOCOL), indent=2))


def run():
    for name, expected in json.loads((OUT/'baseline_hashes.json').read_text()).items():
        if digest(BASE/name) != expected:
            raise ValueError('BrainIAC baseline changed: ' + name)
    # The same fitting code and seeds preserve all original inner/outer splits.
    pilot.OUT, pilot.PROTOCOL = OUT, PROTOCOL
    pilot.run()
    crop = pd.read_csv(BASE/'predictions.csv')
    cnn = pd.read_csv(OUT/'predictions.csv')
    columns = ['oof_probability', 'site_oof_probability']
    pd.testing.assert_frame_equal(crop.drop(columns=columns), cnn.drop(columns=columns))
    pd.testing.assert_frame_equal(pd.read_csv(BASE/'fold_membership.csv'), pd.read_csv(OUT/'fold_membership.csv'))
    comparison = {'same_patients_and_folds': True, 'comparisons': {}}
    y = cnn.y.to_numpy()
    for column in columns:
        a, b = crop[column].to_numpy(), cnn[column].to_numpy()
        rng = np.random.default_rng(42)
        differences = []
        for _ in range(2000):
            i = rng.integers(0, len(y), len(y))
            if len(np.unique(y[i])) == 2:
                differences.append(roc_auc_score(y[i], b[i])-roc_auc_score(y[i], a[i]))
        comparison['comparisons'][column] = dict(brainiac_crop_auroc=roc_auc_score(y, a),
            cnn_auroc=roc_auc_score(y, b), difference=roc_auc_score(y, b)-roc_auc_score(y, a),
            paired_bootstrap_95_ci=np.quantile(differences, [.025, .975]).tolist())
    (OUT/'comparison.json').write_text(json.dumps(comparison, indent=2))
    print(json.dumps(comparison, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['extract', 'run'])
    args = parser.parse_args()
    extract() if args.stage == 'extract' else run()
