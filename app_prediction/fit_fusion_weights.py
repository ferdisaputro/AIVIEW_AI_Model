"""Fit per-trait late-fusion weights from a labelled feature split.

Usage:
    venv/bin/python app_prediction/fit_fusion_weights.py \
        --split val --eval-split test --alpha 1

The fitted coefficients are written to models/fusion_weights.json and are picked
up automatically by personality_detector.PersonalityPredictor.
"""

import argparse
import json
import os
import pickle

import numpy as np

from personality_detector import FUSION_WEIGHTS_PATH, OCEAN, PersonalityPredictor, fuse_scores

APP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASETS_DIR = os.path.join(APP_ROOT, "datasets")
DEFAULT_FEATURES_ROOT = os.path.join(APP_ROOT, "output")
DEFAULT_ANNOTATIONS_DIR = os.path.join(DATASETS_DIR, "first-impressions", "annotations")
ANNOTATION_FILES = {
    "train": "annotation_training.pkl",
    "val": "annotation_validation.pkl",
    "test": "annotation_test.pkl",
}


def load_labels(annotations_dir, split):
    """Load {clip_id: float32(OCEAN)} from a First Impressions annotation pkl."""
    path = os.path.join(annotations_dir, f"{split}-annotation", ANNOTATION_FILES[split])
    with open(path, "rb") as f:
        ann = pickle.load(f, encoding="latin1")

    mapping = {}
    for trait in OCEAN:
        for clip, score in ann[trait].items():
            stem = clip[:-4] if clip.endswith(".mp4") else clip
            mapping.setdefault(stem, {})[trait] = float(score)
    return {
        stem: np.asarray([m[t] for t in OCEAN], dtype=np.float32)
        for stem, m in mapping.items()
        if all(t in m for t in OCEAN)
    }


def split_ids(features_root, split, labels):
    """Keep clips that have labels and both modalities present on disk."""
    sets = []
    for mod in ("audio", "visual"):
        d = os.path.join(features_root, mod, split)
        sets.append({os.path.splitext(p)[0] for p in os.listdir(d) if p.endswith(".npy")})
    return sorted(labels.keys() & sets[0] & sets[1])


def predict_split(predictor, features_root, split, ids, batch_size):
    """Return (n, 5) audio and visual score matrices for the given clip ids."""
    audio = np.empty((len(ids), len(OCEAN)), dtype=np.float32)
    visual = np.empty_like(audio)
    for start in range(0, len(ids), batch_size):
        chunk = ids[start:start + batch_size]
        xa = np.stack([
            np.load(os.path.join(features_root, "audio", split, f"{i}.npy")).astype(np.float32)
            for i in chunk
        ])
        xv = np.stack([
            np.load(os.path.join(features_root, "visual", split, f"{i}.npy")).astype(np.float32)
            for i in chunk
        ])
        end = start + len(chunk)
        audio[start:end] = predictor.audio_model.predict(xa, batch_size=batch_size, verbose=0)
        visual[start:end] = predictor.visual_model.predict(xv, batch_size=batch_size, verbose=0)
    return audio, visual


def fit_ridge(y, audio, visual, alpha):
    """Least-squares fit of y ~ audio * wa + visual * wv + bias."""
    x = np.column_stack([audio, visual, np.ones(len(y))]).astype(np.float64)
    penalty = np.diag([alpha, alpha, 0.0])
    return np.linalg.solve(x.T @ x + penalty, x.T @ y.astype(np.float64))


def r2_score(y, pred):
    y = np.asarray(y, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    ss_tot = np.sum((y - y.mean()) ** 2)
    if ss_tot <= 0:
        return float("nan")
    return float(1.0 - np.sum((y - pred) ** 2) / ss_tot)


def score_table(y, audio, visual, weights):
    before_pred = fuse_scores(audio, visual)
    after_pred = fuse_scores(audio, visual, weights)
    before, after = {}, {}
    for j, trait in enumerate(OCEAN):
        before[trait] = r2_score(y[:, j], before_pred[:, j])
        after[trait] = r2_score(y[:, j], after_pred[:, j])
    return before, after


def print_r2(title, scores):
    print(f"\n{title}:")
    for trait in OCEAN:
        print(f"  {trait:<18} {scores[trait]:+.4f}")
    print(f"  {'MEAN':<18} {np.mean(list(scores.values())):+.4f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="val", choices=sorted(ANNOTATION_FILES))
    parser.add_argument("--eval-split", default=None, choices=sorted(ANNOTATION_FILES),
                        help="optional second split to report R2 without fitting on it")
    parser.add_argument("--features-root", default=DEFAULT_FEATURES_ROOT)
    parser.add_argument("--annotations-dir", default=DEFAULT_ANNOTATIONS_DIR)
    parser.add_argument("--output", default=FUSION_WEIGHTS_PATH)
    parser.add_argument("--alpha", type=float, default=1.0, help="ridge penalty on the two weights")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args(argv)

    if args.alpha < 0:
        parser.error("--alpha must be non-negative")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    predictor = PersonalityPredictor()
    labels = load_labels(args.annotations_dir, args.split)
    ids = split_ids(args.features_root, args.split, labels)
    if len(ids) < 2:
        raise RuntimeError(f"not enough labelled clips in {args.split}: {len(ids)}")
    print(f"fitting on {len(ids)} clips from {args.split}")

    audio, visual = predict_split(predictor, args.features_root, args.split, ids, args.batch_size)
    y = np.stack([labels[i] for i in ids]).astype(np.float64)

    coefficients = {}
    for j, trait in enumerate(OCEAN):
        coef = fit_ridge(y[:, j], audio[:, j], visual[:, j], args.alpha)
        coefficients[trait] = tuple(float(v) for v in coef)
    weights = {
        trait: {"audio": c[0], "visual": c[1], "bias": c[2]}
        for trait, c in coefficients.items()
    }
    before, after = score_table(y, audio, visual, coefficients)
    print_r2(f"R2 before fusion ({args.split})", before)
    print_r2(f"R2 after weighted fusion ({args.split})", after)

    meta = {
        "fit_split": args.split,
        "alpha": args.alpha,
        "n": len(ids),
        "r2_before": before,
        "r2_after": after,
    }
    if args.eval_split:
        eval_labels = load_labels(args.annotations_dir, args.eval_split)
        eval_ids = split_ids(args.features_root, args.eval_split, eval_labels)
        ea, ev = predict_split(predictor, args.features_root, args.eval_split,
                               eval_ids, args.batch_size)
        ey = np.stack([eval_labels[i] for i in eval_ids]).astype(np.float64)
        eb, ef = score_table(ey, ea, ev, coefficients)
        print_r2(f"R2 before fusion ({args.eval_split})", eb)
        print_r2(f"R2 after weighted fusion ({args.eval_split})", ef)
        meta.update({
            "eval_split": args.eval_split,
            "eval_n": len(eval_ids),
            "eval_r2_before": eb,
            "eval_r2_after": ef,
        })

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({"weights": weights, "meta": meta}, f, indent=2)
    print(f"\nsaved {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
