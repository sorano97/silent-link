"""Evaluate 46-kana MuscleBIT recordings with a whole set held out."""

import argparse
import json
import os
import traceback
import warnings
from importlib.metadata import version
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PRIOR_REPORT = ROOT / 'reports/model_benchmark_20261105'
PRIOR_RUNS = PRIOR_REPORT / 'runs'
TOP_FIVE = ('SL032', 'SL117', 'SL021', 'SL210', 'SL178')


def prior_vowel_results():
    """Load aggregate scores, preferring full results when available locally."""
    summary = PRIOR_REPORT / 'prior_vowel_scores.json'
    results = json.loads(summary.read_text()) if summary.is_file() else {}
    for history in results.values():
        params = history['model']['params']
        for key in ('model_path', 'checkpoint'):
            path = params.get(key)
            if isinstance(path, str) and path.startswith('.benchmark-model-cache/'):
                params[key] = str(ROOT / path)
    for path in PRIOR_RUNS.glob('*_vowels.json'):
        model_id = path.name.removesuffix('_vowels.json')
        results[model_id] = json.loads(path.read_text())
    return results


def candidate_models():
    prior = prior_vowel_results()
    models = []
    for model_id in (*TOP_FIVE, 'SL001', 'SL077'):
        previous = prior[model_id]
        models.append({
            'spec': previous['model'],
            'selection': 'prior_top_five' if model_id in TOP_FIVE else 'additional',
            'prior_vowel_accuracy': previous['cv']['accuracy'],
        })
    models.extend([
        {'selection': 'additional', 'spec': {
            'id': 'DTW-1NN', 'name': '多変量DTW＋1近傍', 'kind': 'aeon',
            'cls': 'aeon.classification.distance_based.KNeighborsTimeSeriesClassifier',
            'view': 'env', 'params': {'distance': 'dtw', 'n_neighbors': 1,
                                       'distance_params': {'window': .1}},
        }},
        {'selection': 'additional', 'spec': {
            'id': 'RBF-SVM', 'name': 'RBF-SVM＋時間帯別の筋電特徴', 'kind': 'sklearn',
            'cls': 'sklearn.svm.SVC', 'view': 'pooled',
            'params': {'C': 1, 'kernel': 'rbf', 'gamma': 'scale'},
        }},
    ])
    return models


def prepare(run, *, min_rounds=3, all_views=False):
    import numpy as np
    import pandas as pd
    from scipy.signal import resample_poly, stft
    from analyze_pilot import digest, extract
    from prepare_model_benchmark import window_inputs
    from record_lsl import load_vocab

    hashes = {name: digest(run / name) for name in ('signals.csv.gz', 'metadata.json')}
    rows, audit = extract(run, require_raw_segment_bounds=True)
    if audit['targets'] != load_vocab('gojuon')[0] or audit['speak_seconds'] != 2:
        raise ValueError('Expected the 46-kana vocabulary and two-second SPEAK windows')
    if len({row['round_index'] for row in rows}) < min_rounds:
        raise ValueError(f'At least {min_rounds} valid sets are required')

    raw = pd.read_csv(run / 'signals.csv.gz', usecols=['A1', 'A2', 'A3', 'A4']).to_numpy(float)
    strict, envelope, covariance, windows, waveforms, spectra = [], [], [], [], [], []
    for row in rows:
        start, end = row['source_windows']['SPEAK']
        if end - start != 2000:
            raise ValueError('Unexpected SPEAK window length')
        filtered, feature_row, env, cov = window_inputs(raw[start:end])
        strict.append(feature_row)
        envelope.append(env)
        covariance.append(cov)
        if all_views:
            waveforms.append(resample_poly(filtered, 1, 4, axis=0).T)
            _, _, spectrum = stft(filtered.T, fs=1000, nperseg=128, noverlap=88,
                                   axis=-1, boundary=None)
            spectra.append(np.log1p(np.abs(spectrum)))
        windows.append(dict(trial=row['trial_index'], round=row['round_index'],
                            kana=row['target'], start=start, end=end))
    ordered = sorted(windows, key=lambda window: window['start'])
    if any(first['end'] > second['start'] for first, second in zip(ordered, ordered[1:])):
        raise ValueError('SPEAK windows overlap')
    if any(digest(run / name) != expected for name, expected in hashes.items()):
        raise ValueError('Source data changed during preparation')

    strict, envelope = np.asarray(strict), np.asarray(envelope)
    time_bins = envelope.reshape(len(envelope), 4, 5, 20).mean(axis=-1)
    data = dict(main_strict=strict, main_env=envelope, main_cov=np.asarray(covariance),
                main_pooled=np.column_stack([strict, time_bins.reshape(len(envelope), -1)]))
    if all_views:
        data.update(main_wave=np.asarray(waveforms), main_stft=np.asarray(spectra))
    return data, audit, windows, hashes


def evaluate(candidate, data, labels, windows):
    import numpy as np
    from run_model_benchmark import build, make_view, score, standardize_sequence

    spec = candidate['spec']
    label_ids = {label: i for i, label in enumerate(labels)}
    truth = np.array([label_ids[window['kana']] for window in windows])
    groups = np.array([window['round'] for window in windows])
    trial_ids = np.array([window['trial'] for window in windows])
    view = spec['view']
    X = data['main_pooled'] if view == 'pooled' else make_view(data, 'main', view)
    predictions = np.full(len(truth), -1, dtype=int)
    folds = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for group in np.unique(groups):
            test = groups == group
            train = ~test
            if set(truth[train]) != set(label_ids.values()):
                raise ValueError(f'Training sets lack one or more kana for held-out set {group}')
            train_X, test_X = standardize_sequence(X[train], X[test], view)
            model = build(spec).fit(train_X, truth[train])
            predicted = np.asarray(model.predict(test_X), dtype=int).reshape(-1)
            if len(predicted) != test.sum() or not np.isin(predicted, list(label_ids.values())).all():
                raise ValueError('Invalid predictions')
            predictions[test] = predicted
            folds.append(dict(round=int(group), train_n=int(train.sum()), test_n=int(test.sum()),
                              correct=int((predicted == truth[test]).sum()),
                              test_trials=trial_ids[test].tolist()))
    if (predictions < 0).any():
        raise ValueError('Incomplete predictions')
    metrics = score(truth, predictions)
    metrics['labels'] = labels
    return dict(status='ok', metrics=metrics, folds=folds,
                predictions=[labels[index] for index in predictions],
                warnings=sorted({str(item.message) for item in caught})[:15])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--only', nargs='+', help='Optional model IDs to run again')
    args = parser.parse_args()
    run, output = args.run.resolve(), args.output.resolve()
    os.environ['SL_BENCH_OUT'] = str(output)
    os.environ['SL_BENCH_SEED'] = '20261105'
    from run_model_benchmark import atomic_json

    candidates = candidate_models()
    if args.only and not set(args.only) <= {candidate['spec']['id'] for candidate in candidates}:
        parser.error('Unknown model ID in --only')
    output.mkdir(parents=True, exist_ok=bool(args.only))
    data, audit, windows, hashes = prepare(run)
    manifest = dict(source=str(run), sha256=hashes, seed=20261105, candidates=candidates,
                    labels=audit['targets'], windows=windows, timing=audit,
                    split='leave-one-round-out; SPEAK segments only; training-fold scaling',
                    software={name: version(name) for name in
                              ['numpy', 'pandas', 'scipy', 'scikit-learn', 'aeon', 'torch']})
    path = output / 'manifest.json'
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError('Existing analysis output has a different source or settings')
    atomic_json(path, manifest)
    results_path = output / 'results.json'
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    print(f"Evaluating {len(windows)} trials, {len(audit['targets'])} kana", flush=True)
    for candidate in candidates:
        model_id = candidate['spec']['id']
        if args.only and model_id not in args.only:
            continue
        try:
            result = evaluate(candidate, data, audit['targets'], windows)
        except Exception as exc:
            result = dict(status='error', error=str(exc), traceback=traceback.format_exc())
        results[model_id] = candidate | result
        atomic_json(results_path, results)
        print(model_id, result['status'], result.get('metrics', {}).get('correct', result.get('error')),
              flush=True)
    return int(any(result['status'] != 'ok' for result in results.values()))


if __name__ == '__main__':
    raise SystemExit(main())
