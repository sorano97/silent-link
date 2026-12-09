"""Reproduce the exploratory pilot scores from raw signals and cue metadata.

This is deliberately separate from the approved formal evaluator. It never edits
source runs or promotes evaluation_ready. Filtering is offline and acausal.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.signal import butter, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hiragana_common import atomic_json
from record_formal_lsl import segmentation_timeline

METHOD = 'pilot_offline_v1_20-450Hz_order4_full2s_RMS_MAV_SD_DIFF_LDA_shrinkage_auto'
VOWELS = list('あいうえお')


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def features(z):
    if z.ndim != 2 or z.shape[1] != 4 or len(z) < 2 or not np.isfinite(z).all():
        raise ValueError('features require finite multichannel samples')
    return np.r_[np.sqrt(np.mean(z*z, axis=0)), np.mean(np.abs(z), axis=0),
                 np.std(z, axis=0), np.mean(np.abs(np.diff(z, axis=0)), axis=0)]


def pilot_attempts(meta):
    attempts = meta['attempts']
    if all('trial_index' in a and 'round_index' in a for a in attempts):
        return attempts, False
    # The recorder before repeated sets stored only the target. Accept that
    # single-set fixed-order schema explicitly; never guess IDs for repeated sets.
    if (any('trial_index' in a or 'round_index' in a for a in attempts)
            or meta.get('protocol', {}).get('repetitions', 1) != 1
            or meta.get('presentation_order', 'fixed') != 'fixed'
            or any(a.get('target') not in VOWELS for a in attempts)):
        raise ValueError('missing or ambiguous trial IDs')
    completed = [a['target'] for a in attempts if a['status'] == 'complete']
    if completed != sorted(set(completed), key=VOWELS.index):
        raise ValueError('legacy single-set targets must be unique and in fixed order')
    return [dict(a, trial_index=VOWELS.index(a['target'])+1, round_index=1) for a in attempts], True


def run_protocol(meta):
    """(targets, speak_seconds). 旧runはprotocolに語彙が無い場合があり、5母音・2秒として扱う。"""
    p = meta.get('protocol', {})
    targets, speak = list(p.get('targets', VOWELS)), p.get('speak', 2)
    if len(targets) != len(set(targets)) or len(targets) < 2 or 'REST' in targets:
        raise ValueError('invalid protocol targets')
    if not isinstance(speak, (int, float)) or not 1 <= speak <= 6 or speak*1000 != int(speak*1000):
        raise ValueError('invalid SPEAK duration')
    return targets, speak


def extract(run, *, require_raw_segment_bounds=False):
    run = Path(run)
    meta = json.loads((run/'metadata.json').read_text())
    targets, speak = run_protocol(meta)
    if meta.get('data_source') != 'musclebit' or meta.get('purpose') != 'connection_and_cue_pilot':
        raise ValueError('this exploratory tool only accepts explicitly identified MuscleBIT pilots')
    rate = meta['sampling_rate']
    if rate != 1000:
        raise ValueError('this fixed method requires 1000 Hz')
    sig = pd.read_csv(run/'signals.csv.gz')
    raw = sig['lsl_timestamp'].to_numpy(float)
    seq = sig['sequence'].to_numpy(float)
    analog = sig[['A1','A2','A3','A4']].to_numpy(float)
    if (not len(raw) or not np.array_equal(sig['sample_index'], np.arange(len(sig)))
            or not np.isfinite(raw).all() or np.any(np.diff(raw) <= 0)
            or not np.isfinite(seq).all() or np.any(seq != np.floor(seq))
            or np.any((seq < 0) | (seq > 15)) or np.any(np.diff(seq) % 16 != 1)
            or not np.isfinite(analog).all() or np.any((analog < 0) | (analog > 1023))
            or np.any(analog != np.floor(analog))):
        raise ValueError('invalid raw signal, sample index or sequence')
    edges = np.r_[0, np.flatnonzero(np.diff(raw) > .5)+1, len(raw)]
    sos = butter(4, [20,450], btype='bandpass', fs=rate, output='sos')
    valid, timing, invalid = [], [], []
    for start, end in zip(edges[:-1], edges[1:]):
        try:
            times, _, detail = segmentation_timeline(sig.iloc[start:end], rate, 'linear')
            filtered = sosfiltfilt(sos, analog[start:end], axis=0)
            if not require_raw_segment_bounds and valid and times[0] <= valid[-1]['times'][-1]:
                raise ValueError('valid fitted timeline segments overlap')
            lower, upper = times[0], times[-1]
            if require_raw_segment_bounds:
                # Linear fits can extend across a raw clock gap. Require each
                # trial to be within both the original and fitted time bounds.
                lower = max(lower, sig['local_timestamp'].iloc[start])
                upper = min(upper, sig['local_timestamp'].iloc[end-1])
            valid.append(dict(start=int(start), end=int(end), times=times,
                              bounds=(lower, upper), filtered=filtered))
            timing.append(dict(start=int(start), end=int(end), timing=detail))
        except ValueError as exc:
            if 'overlap' in str(exc):
                raise
            invalid.append(dict(start=int(start), end=int(end), reason=str(exc)))
    rows, rejected = [], []
    attempts, legacy = pilot_attempts(meta)
    complete = [a for a in attempts if a['status'] == 'complete']
    if any(a['target'] not in targets for a in complete):
        raise ValueError('attempt target is not in the protocol vocabulary')
    ids = [a['trial_index'] for a in complete]
    if len(set(ids)) != len(ids):
        raise ValueError('multiple complete attempts for one trial')
    for a in complete:
        try:
            events = meta['events'][a['event_start']:a['event_end']]
            if [e['phase'] for e in events] != ['READY','SPEAK','REST']:
                raise ValueError('incomplete cue phases')
            bounds = [e[k] for e in events for k in ('ack_local','phase_end_local')]
            if not np.isfinite(bounds).all() or np.any(np.diff(bounds) < 0):
                raise ValueError('invalid cue chronology')
            matches = [v for v in valid if v['bounds'][0] <= bounds[0] and v['bounds'][1] >= bounds[-1]]
            if len(matches) != 1:
                raise ValueError('trial is not wholly contained in one validated timing segment')
            v = matches[0]
            windows = {}
            for j, (phase, duration) in enumerate([('READY',1),('SPEAK',speak),('REST',2)]):
                e = events[j]
                i0 = int(np.searchsorted(v['times'], e['ack_local']))
                i1 = i0 + int(round(duration * rate))
                boundary = events[j+1]['ack_local'] if j < 2 else e['phase_end_local']
                if (i1 > len(v['times']) or v['times'][i0]-e['ack_local'] > 2/rate
                        or v['times'][i1-1] > boundary + .002
                        or abs(v['times'][i1-1]-v['times'][i0]-(i1-i0-1)/rate) > .02):
                    raise ValueError(f'{phase}: invalid or overrun window')
                windows[phase] = [v['start']+i0, v['start']+i1]
            row = {k:a[k] for k in ('target','round_index','trial_index')}
            row['source_windows'] = windows
            # Old fixed-order runs lack rest_example. Use planned first trial,
            # never the first surviving trial or a vowel chosen after scoring.
            planned_first = (a['round_index']-1)*len(targets)+1
            row['rest_example'] = a.get('rest_example', a['trial_index'] == planned_first)
            for phase in ('SPEAK','REST'):
                i0, i1 = windows[phase]
                row[phase] = features(v['filtered'][i0-v['start']:i1-v['start']]).tolist()
            rows.append(row)
        except (ValueError, KeyError) as exc:
            rejected.append(dict(trial_index=a['trial_index'], target=a['target'], reason=str(exc)))
    return rows, dict(valid_timing_segments=timing, excluded_timing_segments=invalid,
                      rejected_trials=rejected, completed_trials=len(complete), analysed_trials=len(rows),
                      legacy_single_set_ids_inferred=legacy,
                      targets=targets, speak_seconds=speak)


def examples(rows, with_rest=False):
    result = []
    for r in rows:
        result.append(dict(id=f"{r['trial_index']}:SPEAK", trial_index=r['trial_index'],
                           round_index=r['round_index'], target=r['target'], x=r['SPEAK']))
        if with_rest and r['rest_example']:
            result.append(dict(id=f"{r['trial_index']}:REST", trial_index=r['trial_index'],
                               round_index=r['round_index'], target='REST', x=r['REST']))
    return result


def model():
    return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver='lsqr', shrinkage='auto'))


def score(labels, truth, predictions):
    return dict(correct=int(np.sum(np.array(truth) == predictions)), examples=len(truth),
                accuracy=float(accuracy_score(truth, predictions)),
                balanced_accuracy=float(balanced_accuracy_score(truth, predictions)),
                labels=labels, confusion_matrix=confusion_matrix(truth, predictions, labels=labels).tolist())


def cross_validate(rows, with_rest=False, targets=None):
    data = examples(rows, with_rest)
    x = np.array([r['x'] for r in data]); y = np.array([r['target'] for r in data])
    groups = np.array([r['round_index'] for r in data])
    labels = list(targets or VOWELS) + (['REST'] if with_rest else [])
    if set(y) != set(labels) or len(set(groups)) < 2:
        raise ValueError('need all classes and at least two rounds')
    predicted = np.empty(len(y), dtype=object)
    folds = []
    for group in sorted(set(groups)):
        train, test = np.flatnonzero(groups != group), np.flatnonzero(groups == group)
        if set(y[train]) != set(labels):
            raise ValueError('training fold lacks a class')
        fitted = model().fit(x[train], y[train]); predicted[test] = fitted.predict(x[test])
        assert not ({data[i]['trial_index'] for i in train} & {data[i]['trial_index'] for i in test})
        folds.append(dict(held_out_round=int(group), train_ids=[data[i]['id'] for i in train],
                          test_ids=[data[i]['id'] for i in test],
                          truth=y[test].tolist(), predicted=predicted[test].tolist()))
    return dict(**score(labels, y, predicted), folds=folds)


def analyze(run, output):
    run, output = Path(run).resolve(), Path(output)
    if output.resolve() == run or run in output.resolve().parents:
        raise ValueError('analysis output must be outside the source run')
    output.mkdir(parents=True, exist_ok=False)
    before = {f:digest(run/f) for f in ('metadata.json','signals.csv.gz')}
    rows, timing = extract(run)
    result = dict(method=METHOD, source_run=str(run), source_sha256=before,
                  evaluation_ready=False, physical_latency_validated=False,
                  presentation_order=json.loads((run/'metadata.json').read_text()).get('presentation_order','fixed'),
                  software=dict(numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                                code_sha256={name:digest(Path(__file__).with_name(name)) for name in
                                             ('analyze_pilot.py','record_formal_lsl.py','hiragana_common.py')}),
                  timing=timing, vocab_targets=timing['targets'], speak_seconds=timing['speak_seconds'],
                  features=rows)
    # 5母音の旧キー(five_vowels / vowels_and_rest)は5母音のときだけ従来どおり保存する。
    tasks = ([('5母音','five_vowels',False),('5母音＋REST','vowels_and_rest',True)] if timing['targets'] == VOWELS else
             [(f"{len(timing['targets'])}クラス",'targets_only',False),(f"{len(timing['targets'])}クラス＋REST",'targets_and_rest',True)])
    for _, key, with_rest in tasks:
        result[key] = cross_validate(rows, with_rest, timing['targets'])
    atomic_json(output/'results.json', result)
    lines = ['# 保存済みパイロットの再現解析', '', '**探索的な同一収録内の交差検証。正式評価ではありません。**', '',
             f"完了{timing['completed_trials']}試行、解析{len(rows)}試行。除外理由と窓の位置はresults.jsonに保存。", '',
             '| 対象 | 正解 / 例数 | 正答率 | Balanced Accuracy |', '|---|---:|---:|---:|']
    for title,key,_ in tasks:
        s = result[key]
        lines.append(f"| {title} | {s['correct']} / {s['examples']} | {s['accuracy']:.1%} | {s['balanced_accuracy']:.1%} |")
    lines += ['', '1セット全体をテストに残す交差検証。Scalerは学習側のみでfitし、固定した16特徴＋縮小推定LDAを使用。',
              '20〜450 Hzのゼロ位相フィルタを連続した有効時刻区間ごとに適用。SPEAK/REST振幅比は分類入力に使用しない。',
              'RESTは各セットの予定上の先頭試行だけを使い、除外後に別試行で補充しない。', '',
              '時刻処理は各連続区間を個別検証し、無効な待機区間は理由付きで除外する。'
              '2秒以上・公称レート±1%・0.5秒の中断境界という既存条件を維持し、中断をまたぐ試行は除外する。', '',
              '提示順、時間経過、全区間への非因果フィルタの影響が残る。物理遅延、リアルタイム検出、別日・再装着・別人への性能は未検証。'
              '学習集合が重なる分割であり、独立した新規収録への性能ではない。元データとevaluation_readyは変更しない。']
    (output/'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    if before != {f:digest(run/f) for f in before}:
        raise RuntimeError('source data changed during analysis')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    r = analyze(a.input, a.output)
    print(json.dumps({k:r[k]['accuracy'] for k in r if k in ('five_vowels','vowels_and_rest','targets_only','targets_and_rest')}))
