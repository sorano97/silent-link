"""Fit each registered model on one kana set, then score three untouched sets."""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
import traceback
import warnings
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

from benchmark_gojuon import ROOT, TOP_FIVE, candidate_models, prepare, prior_vowel_results


def freeze(train_path, test_path, output):
    import numpy as np
    from model_benchmark_registry import registry
    from run_model_benchmark import atomic_json

    histories = {model_id: history for model_id, history in prior_vowel_results().items()
                 if history['status'] == 'ok'}
    models = json.loads(json.dumps(list(registry().values())))
    for model in models:
        if model['id'] in histories and histories[model['id']]['model'] != model:
            raise ValueError(f'Saved configuration differs from registry: {model["id"]}')
    models.extend(
        candidate['spec'] for candidate in candidate_models()
        if candidate['spec']['id'] not in {model['id'] for model in models}
    )
    schedules = {model_id: history.get('elapsed_seconds', 0)
                 for model_id, history in histories.items()}
    models.sort(key=lambda model: (model['id'] not in TOP_FIVE, -schedules.get(model['id'], 0), model['id']))

    sources, arrays = {}, {}
    labels = None
    if train_path == test_path:
        raise ValueError('Training and test runs must be different')
    for role, path, expected in [('train', train_path, 1), ('test', test_path, 3)]:
        metadata = json.loads((path / 'metadata.json').read_text())
        if metadata['status'] != 'pilot_complete' or metadata['protocol']['repetitions'] != expected:
            raise ValueError(f'Expected a completed {expected}-set {role} run')
        inputs, audit, windows, hashes = prepare(path, min_rounds=expected, all_views=True)
        if labels is not None and labels != audit['targets']:
            raise ValueError('Train and test vocabularies differ')
        labels = audit['targets']
        if role == 'train' and Counter(x['kana'] for x in windows) != Counter(labels):
            raise ValueError('Training must contain exactly one valid trial per kana')
        if role == 'test' and set(x['kana'] for x in windows) != set(labels):
            raise ValueError('Test data lacks one or more kana')
        arrays.update({key.replace('main_', f'{role}_', 1): value for key, value in inputs.items()})
        arrays[f'{role}_y'] = np.array([labels.index(x['kana']) for x in windows])
        arrays[f'{role}_groups'] = np.array([x['round'] for x in windows])
        sources[role] = dict(path=str(path), sha256=hashes, timing=audit, windows=windows)
    if sources['train']['sha256']['signals.csv.gz'] == sources['test']['sha256']['signals.csv.gz']:
        raise ValueError('Train and test source signals are identical')
    manifest = dict(train_n=len(arrays['train_y']), test_n=len(arrays['test_y']), labels=labels,
                    sources=sources, models=models, seed=20261105,
                    split='fit once on first complete set; predict on subsequent three sets',
                    preprocessing='SPEAK 2s; independent order-4 20–450 Hz filtering; fit scalers on train',
                    software={name: version(name) for name in
                              ['numpy', 'pandas', 'scipy', 'scikit-learn', 'aeon', 'torch']})
    output.mkdir(parents=True, exist_ok=False)
    for folder in ('runs', 'logs', 'scratch', 'feature_cache'):
        (output / folder).mkdir()
    np.savez_compressed(output / 'inputs.npz', **arrays)
    atomic_json(output / 'manifest.json', manifest)
    return manifest


def timee_episode_probabilities(model, train, label_ids, test, device, query_step=4, class_step=8):
    """Batch independent one-query episodes along the model's batch axis."""
    import numpy as np
    import torch

    classes = np.unique(label_ids)
    support = torch.as_tensor(train[:, 0], dtype=torch.float32, device=device)
    queries = torch.as_tensor(test[:, 0], dtype=torch.float32, device=device)
    labels = torch.as_tensor(label_ids, device=device)
    batches = []
    with torch.inference_mode():
        for first in range(0, len(test), query_step):
            query = queries[first:first + query_step]
            n_query = len(query)
            episodes = torch.cat((support[None].expand(n_query, -1, -1), query[:, None]), dim=1)
            results = []
            for start in range(0, len(classes), class_step):
                group = torch.as_tensor(classes[start:start + class_step], device=device)
                targets = (labels[None] == group[:, None]).long()
                targets = torch.nn.functional.pad(targets, (0, 1))
                inputs = episodes.repeat_interleave(len(group), dim=0)
                logits = model(x=inputs, y=targets.repeat(n_query, 1), eval_pos=len(train))
                probabilities = logits[:, 0, :2].softmax(-1)[:, 1].reshape(n_query, len(group))
                results.append(probabilities)
            probabilities = torch.cat(results, dim=1)
            batches.append((probabilities / probabilities.sum(dim=1, keepdim=True)).cpu().numpy())
    return np.concatenate(batches)


def timee_accelerated(fitted, test):
    import numpy as np
    import torch

    official = fitted.model
    label_ids = fitted.y_
    train = fitted.train_
    test = test.astype('float32')
    transformed_train, transformed_test = official.transforms[0](train[:, :1], test[:2, :1])
    with torch.inference_mode():
        reference = np.concatenate([
            official._forward_ovr(transformed_train, label_ids, trial[None], len(np.unique(label_ids)))
            for trial in transformed_test
        ])
    model = official._model.to('mps').eval()
    accelerated = timee_episode_probabilities(model, transformed_train, label_ids, transformed_test, 'mps')
    np.testing.assert_allclose(accelerated, reference, rtol=.005, atol=.0005)
    np.testing.assert_array_equal(accelerated.argmax(axis=1), reference.argmax(axis=1))
    print('TimEE independent-episode GPU check passed', flush=True)
    result = np.zeros((len(test), len(np.unique(label_ids))))
    for channel in range(train.shape[1]):
        for index, transform in enumerate(official.transforms, 1):
            train_ch, test_ch = transform(train[:, channel:channel + 1], test[:, channel:channel + 1])
            result += timee_episode_probabilities(model, train_ch, label_ids, test_ch, 'mps')
            print(f'TimEE GPU channel {channel + 1}/{train.shape[1]}, transform {index}/{len(official.transforms)}',
                  flush=True)
    if not np.isfinite(result).all():
        raise ValueError('TimEE GPU returned invalid probabilities')
    return np.unique(label_ids)[result.argmax(axis=1)], float(np.max(np.abs(reference - accelerated)))


def evaluate(model_id, output, *, accelerate_timee=False):
    import numpy as np
    from run_model_benchmark import atomic_json, build, make_view, score, standardize_sequence

    manifest = json.loads((output / 'manifest.json').read_text())
    model = next(spec for spec in manifest['models'] if spec['id'] == model_id)
    started = time.monotonic()
    result = dict(model=model)
    try:
        if model['params'].get('conformal'):
            raise ValueError('Stratified calibration requires two or more training examples per class')
        if model['cls'] == 'prototypical':
            raise ValueError('This implementation needs three support examples and at least one query per class')
        with np.load(output / 'inputs.npz', allow_pickle=False) as data, warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            train_y, test_y = data['train_y'], data['test_y']
            if model_id == 'SL129' and len(train_y) == len(np.unique(train_y)):
                raise ValueError('TDMVDC ANOVA has zero within-class degrees of freedom with one example per class')
            groups = data['test_groups']
            view = model['view']
            if view == 'pooled':
                train, test = data['train_pooled'], data['test_pooled']
            else:
                train, test = make_view(data, 'train', view), make_view(data, 'test', view)
            train, test = standardize_sequence(train, test, view)
            fitted = build(model).fit(train, train_y)
            if model['cls'] == 'timee' and accelerate_timee:
                predicted, max_difference = timee_accelerated(fitted, test)
                result['inference'] = dict(device='mps', independent_query_episodes=True,
                                           max_abs_difference_in_cpu_check=max_difference)
            elif model['cls'] == 'timee':
                predictions = []
                for start in range(0, len(test), 8):
                    predictions.append(fitted.predict(test[start:start + 8]))
                    print(f'TimEE predicted {min(start + 8, len(test))}/{len(test)}', flush=True)
                predicted = np.concatenate(predictions)
            else:
                predicted = np.asarray(fitted.predict(test)).reshape(-1)
        if predicted.shape != test_y.shape or not np.isin(predicted, np.unique(train_y)).all():
            raise ValueError('Prediction shape or classes are invalid')
        metrics = score(test_y, predicted)
        metrics['labels'] = manifest['labels']
        set_scores = [
            dict(set=int(group), n=int(sum(groups == group)),
                 correct=int(sum((groups == group) & (test_y == predicted))))
            for group in np.unique(groups)
        ]
        result.update(status='ok', metrics=metrics, sets=set_scores,
                      predictions=[manifest['labels'][int(index)] for index in predicted],
                      warnings=sorted({str(item.message) for item in caught})[:20])
    except Exception as exc:
        result.update(status='error', reason=str(exc), traceback=traceback.format_exc())
    result['elapsed_seconds'] = time.monotonic() - started
    path = output / 'timee_mps.json' if accelerate_timee else output / 'runs' / f'{model_id}.json'
    atomic_json(path, result)


def run_one(model, output, limit):
    from run_model_benchmark import atomic_json

    model_id = model['id']
    path = output / 'runs' / f'{model_id}.json'
    if model['kind'] == 'unavailable':
        result = dict(model=model, status=model['status'],
                      reason=model['reason'].replace('孤立5母音', '46音単音').replace('5母音ラベル', '46音の単音ラベル'))
        atomic_json(path, result)
        return result
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               VECLIB_MAXIMUM_THREADS='1', NUMBA_NUM_THREADS='1')
    if model['kind'] == 'mambular':
        env['PYTHONPATH'] = str(ROOT / '.benchmark-legacy-libs')
    if model['kind'] == 's5_jax':
        env.update(PYTHONPATH=str(ROOT / '.benchmark-jax-libs'), JAX_PLATFORMS='cpu',
                   XLA_FLAGS='--xla_cpu_multi_thread_eigen=false')
    if model['kind'] in ('frozen_probe', 'tabstar_author'):
        env.update(PYTHONPATH=str(ROOT / '.benchmark-foundation-libs'), USE_TF='0')
    if model['kind'] == 'xception_bilstm':
        env['KERAS_BACKEND'] = 'tensorflow'
    command = [sys.executable, '-B', str(Path(__file__).resolve()), '--output', str(output),
               '--worker', model_id]
    with (output / 'logs' / f'{model_id}.log').open('w') as log:
        try:
            child = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=limit)
        except subprocess.TimeoutExpired:
            result = dict(model=model, status='timeout', reason=f'Time limit: {limit} seconds')
            atomic_json(path, result)
            return result
    if child.returncode or not path.exists():
        result = dict(model=model, status='process_error', reason=f'Worker exit code {child.returncode}')
        atomic_json(path, result)
        return result
    return json.loads(path.read_text())


def summarize(output, manifest):
    from run_model_benchmark import atomic_json

    results = [json.loads(path.read_text()) for path in sorted((output / 'runs').glob('*.json'))]
    entries = []
    for result in results:
        model = result['model']
        row = dict(id=model['id'], name=model['name'], status=result['status'])
        if result['status'] == 'ok':
            row.update({k: result['metrics'][k] for k in ('correct', 'n', 'accuracy', 'balanced_accuracy', 'macro_f1')})
            row['sets'] = [f"{entry['correct']}/{entry['n']}" for entry in result['sets']]
        else:
            row['reason'] = result['reason']
        entries.append(row)
    entries.sort(key=lambda row: (-row.get('accuracy', -1), row['id']))
    counts = Counter(row['status'] for row in entries)
    atomic_json(output / 'summary.json',
                dict(registered=len(manifest['models']), outcomes=dict(counts), ranking=entries))
    fields = ['id', 'name', 'status', 'correct', 'n', 'accuracy', 'balanced_accuracy', 'macro_f1', 'sets', 'reason']
    with (output / 'ranking.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in entries:
            writer.writerow(row | {'sets': ' / '.join(row.get('sets', []))})
    print(dict(counts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path)
    parser.add_argument('--test', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worker')
    parser.add_argument('--accelerate-timee', action='store_true')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--limit', type=int, default=360)
    parser.add_argument('--retry', nargs='+', help='Retry the specified model IDs in an existing result')
    args = parser.parse_args()
    output = args.output.resolve()
    os.environ.update(SL_BENCH_OUT=str(output), SL_BENCH_SEED='20261105')
    if args.worker:
        if args.accelerate_timee and args.worker != 'SL215':
            parser.error('--accelerate-timee is specific to SL215')
        evaluate(args.worker, output, accelerate_timee=args.accelerate_timee)
        return
    if args.jobs < 1 or args.limit < 1:
        parser.error('--jobs and --limit must be positive')
    if args.retry:
        manifest = json.loads((output / 'manifest.json').read_text())
        if not set(args.retry) <= {model['id'] for model in manifest['models']}:
            parser.error('Unknown model ID in --retry')
        models = [model for model in manifest['models'] if model['id'] in args.retry]
    else:
        if args.train is None or args.test is None:
            parser.error('--train and --test are required')
        manifest = freeze(args.train.resolve(), args.test.resolve(), output)
        models = manifest['models']
    print(f"Train: {manifest['train_n']} / Test: {manifest['test_n']} / Candidates: {len(models)}", flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_one, model, output, args.limit) for model in models]
        for index, future in enumerate(as_completed(futures), 1):
            result = future.result()
            print(f"{index}/{len(models)}", result['model']['id'], result['status'],
                  result.get('metrics', {}).get('correct', result.get('reason')), flush=True)
    summarize(output, manifest)


if __name__ == '__main__':
    main()
