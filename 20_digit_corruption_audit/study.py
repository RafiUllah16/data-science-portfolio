"""A reproducible study of image corruption and model confidence on handwritten digits.

Only the training split is used to fit models. The validation split sets the
confidence threshold; all final measurements use untouched test labels.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.stats import binomtest
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 2026


def split_data(seed: int = SEED):
    ds = load_digits()
    x_train, x_rest, y_train, y_rest = train_test_split(
        ds.images.astype(np.float64), ds.target, test_size=0.4,
        random_state=seed, stratify=ds.target,
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_rest, y_rest, test_size=0.5, random_state=seed,
        stratify=y_rest,
    )
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def corrupt(images: np.ndarray, kind: str, level: float, seed: int = SEED) -> np.ndarray:
    """Apply one deterministic, label-independent corruption to every image."""
    images = np.asarray(images, dtype=np.float64)
    if images.ndim != 3 or images.shape[1:] != (8, 8):
        raise ValueError('Expected images of shape (n, 8, 8)')
    if not np.all(np.isfinite(images)):
        raise ValueError('Non-finite image values')
    rng = np.random.default_rng(seed)
    out = images.copy()
    if kind == 'clean':
        return out
    if kind == 'pixel_dropout':
        if not (0 <= level <= 1):
            raise ValueError('Dropout fraction must be in [0, 1]')
        out[rng.random(size=out.shape) < level] = 0
    elif kind == 'gaussian_noise':
        if level < 0:
            raise ValueError('Noise scale must be nonnegative')
        out += rng.normal(loc=0, scale=level, size=out.shape)
    elif kind == 'central_occlusion':
        side = int(level)
        if side < 1 or side > 8 or side != level:
            raise ValueError('Occlusion side must be an integer from 1 to 8')
        start = (8 - side) // 2
        out[:, start:start + side, start:start + side] = 0
    elif kind == 'gaussian_blur':
        if level <= 0:
            raise ValueError('Blur sigma must be positive')
        out = gaussian_filter(out, sigma=(0, level, level), mode='nearest')
    else:
        raise ValueError(f'Unknown corruption: {kind}')
    return np.clip(out, 0, 16)


def model_set():
    return {
        'Logistic regression': make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1500, C=0.3, random_state=SEED)
        ),
        'RBF SVM': make_pipeline(
            StandardScaler(), SVC(C=5, gamma='scale', probability=True, random_state=SEED)
        ),
        'Random forest': RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=SEED
        ),
    }


def ece(y: np.ndarray, proba: np.ndarray, bins: int = 10) -> float:
    """Top-label expected calibration error, using ten equally spaced bins."""
    conf = np.max(proba, axis=1)
    pred = np.argmax(proba, axis=1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for i in range(bins):
        mask = (conf >= edges[i]) & ((conf < edges[i + 1]) if i < bins - 1 else (conf <= edges[i + 1]))
        if mask.any():
            total += mask.mean() * abs(np.mean(pred[mask] == y[mask]) - conf[mask].mean())
    return float(total)


def summarize(y: np.ndarray, proba: np.ndarray, cutoff: float) -> dict:
    pred = np.argmax(proba, axis=1)
    conf = proba.max(axis=1)
    accepted = conf >= cutoff
    onehot = np.eye(10)[y]
    ci = binomtest(int(np.sum(pred == y)), len(y)).proportion_ci(confidence_level=0.95, method='wilson')
    return {
        'accuracy': float(accuracy_score(y, pred)),
        'accuracy_ci_low': float(ci.low),
        'accuracy_ci_high': float(ci.high),
        'macro_f1': float(f1_score(y, pred, average='macro')),
        'brier': float(np.mean(np.sum((proba - onehot) ** 2, axis=1))),
        'ece_10bin': ece(y, proba),
        'coverage': float(accepted.mean()),
        'accepted_n': int(accepted.sum()),
        'accepted_accuracy': float(np.mean(pred[accepted] == y[accepted])) if accepted.any() else None,
        'high_confidence_errors': int(np.sum((pred != y) & (conf >= 0.9))),
    }


def make_figures(records: pd.DataFrame, test_images, test_y, best_model, output_dir: Path):
    examples = test_images[:5]
    variants = [
        ('Original', 'clean', 0),
        ('30% pixel dropout', 'pixel_dropout', 0.3),
        ('3x3 central occlusion', 'central_occlusion', 3),
        ('Noise (σ=3)', 'gaussian_noise', 3),
    ]
    fig, axes = plt.subplots(len(variants), len(examples), figsize=(8.5, 6.2))
    for r, (label, kind, lvl) in enumerate(variants):
        changed = corrupt(examples, kind, lvl, seed=SEED)
        for c, ax in enumerate(axes[r]):
            ax.imshow(changed[c], cmap='gray_r', vmin=0, vmax=16, interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(label, fontsize=9)
            if r == 0:
                ax.set_title(f'Digit {test_y[c]}', fontsize=10)
    fig.tight_layout()
    fig.savefig(output_dir / 'corruption_examples.png', dpi=140)
    plt.close(fig)

    main = records[records['corruption'].isin(['clean', 'pixel_dropout'])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name in records['model'].unique():
        d = main[main['model'] == name].sort_values('severity')
        axes[0].plot(d['severity'], d['accuracy'], marker='o', label=name)
        axes[1].plot(d['severity'], d['coverage'], marker='o', label=name)
    axes[0].set_ylabel('Accuracy on all test images')
    axes[1].set_ylabel('Fraction of predictions accepted')
    for ax in axes:
        ax.set_xlabel('Fraction of pixels erased')
        ax.set_ylim(0, 1.04)
        ax.grid(alpha=0.2)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle('How missing pixels change accuracy')
    fig.tight_layout()
    fig.savefig(output_dir / 'robustness.png', dpi=140)
    plt.close(fig)

    probs = best_model.predict_proba(test_images.reshape(len(test_images), -1))
    cm = confusion_matrix(test_y, np.argmax(probs, axis=1), labels=np.arange(10))
    fig, ax = plt.subplots(figsize=(5.2, 4.5))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xlabel('Predicted digit'); ax.set_ylabel('True digit')
    fig.colorbar(im, ax=ax, shrink=.8)
    fig.tight_layout()
    fig.savefig(output_dir / 'clean_confusion_matrix.png', dpi=140)
    plt.close(fig)


def run_experiment(output_dir: Path | str = 'results'):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train, val, test = split_data()
    x_train, y_train = train
    x_val, y_val = val
    x_test, y_test = test
    conditions = [('clean', 0.0)]
    conditions += [('pixel_dropout', x) for x in [0.1, 0.2, 0.3, 0.4]]
    conditions += [('gaussian_noise', x) for x in [1.5, 3.0, 4.5]]
    conditions += [('central_occlusion', x) for x in [2, 3]]
    conditions += [('gaussian_blur', x) for x in [0.5, 1.0]]

    # The same corrupted test images are used for each model, avoiding differences from RNG state.
    test_variants = {
        (kind, level): corrupt(x_test, kind, level).reshape(len(x_test), -1)
        for kind, level in conditions
    }
    rows = []
    cutoffs = {}
    trained = {}
    validation = []
    for name, model in model_set().items():
        model.fit(x_train.reshape(len(x_train), -1), y_train)
        trained[name] = model
        val_probs = model.predict_proba(x_val.reshape(len(x_val), -1))
        cutoff = float(np.quantile(val_probs.max(axis=1), 0.2))
        cutoffs[name] = cutoff
        validation.append({'model': name, 'validation_accuracy': accuracy_score(y_val, np.argmax(val_probs, axis=1)), 'confidence_cutoff': cutoff})
        for kind, level in conditions:
            p = model.predict_proba(test_variants[(kind, level)])
            metrics = summarize(y_test, p, cutoff)
            rows.append({'model': name, 'corruption': kind, 'severity': level, **metrics})

    frame = pd.DataFrame(rows)
    valid = pd.DataFrame(validation)
    winner = valid.sort_values('validation_accuracy', ascending=False).iloc[0]['model']
    frame.round(5).to_csv(output_dir / 'metrics.csv', index=False)
    valid.round(5).to_csv(output_dir / 'validation.csv', index=False)
    make_figures(frame, x_test, y_test, trained[winner], output_dir)
    summary = {
        'seed': SEED,
        'dataset': 'sklearn.datasets.load_digits; 1797 images, 8x8 grayscale, ten classes',
        'train_n': len(y_train), 'validation_n': len(y_val), 'test_n': len(y_test),
        'best_validation_model': winner,
        'selection_criterion': 'highest clean validation accuracy',
        'selective_rule': 'accept if predicted top-class probability is >= the 20th percentile on clean validation data, for each model',
        'results': frame.loc[(frame['model'] == winner) & (frame['corruption'].isin(['clean', 'pixel_dropout']))].to_dict(orient='records'),
    }
    (output_dir / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    return frame, valid, summary


if __name__ == '__main__':
    df, validation, summary = run_experiment()
    print('Train/val/test:', summary['train_n'], summary['validation_n'], summary['test_n'])
    print('Validation:')
    print(validation.to_string(index=False))
    print('Clean performance:')
    print(df.query("corruption == 'clean'")[['model', 'accuracy', 'macro_f1', 'ece_10bin', 'coverage', 'accepted_accuracy']].round(4).to_string(index=False))
    print('Best model dropout stress test:')
    print(df[(df.model == summary['best_validation_model']) & (df.corruption.isin(['clean','pixel_dropout']))][['corruption','severity','accuracy','coverage','accepted_accuracy','high_confidence_errors']].round(4).to_string(index=False))