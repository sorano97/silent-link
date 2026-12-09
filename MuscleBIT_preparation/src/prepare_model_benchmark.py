"""Freeze real pilot windows for the broad, exploratory model benchmark."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfiltfilt, stft

from analyze_pilot import digest, extract, examples, cross_validate, features

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT/'data/lsl_pilot/20261102_013031_0a582136'
EARLY = ROOT/'data/lsl_pilot/20261102_010921_862912af'


def window_inputs(raw):
    """Common four-channel features for a two-second benchmark example."""
    z = sosfiltfilt(butter(4, [20, 450], btype='bandpass', fs=1000, output='sos'), raw, axis=0)
    envelope = np.log1p(np.sqrt(np.mean(z.reshape(100, 20, 4)**2, axis=1))).T
    covariance = np.cov(z.T)
    covariance = .99*covariance + .01*np.trace(covariance)/4*np.eye(4)
    return z, features(z), envelope, covariance


def prepare(output, main=MAIN, early=EARLY, expected_baseline=None):
    """expected_baseline: 既存LDA結果(results.json)。旧データの再現確認用で、新データでは省略する。"""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(evaluation_ready=False, physical_latency_validated=False,
                    purpose='exploratory_model_screening_not_prospective_validation',
                    primary_filter='independent 2s windows; order4 20-450Hz sosfiltfilt',
                    sequence='20ms nonoverlapping RMS; 4x100; log1p; train-only channel scaling',
                    waveform='resample_poly filtered 1000Hz to 250Hz; 4x500',
                    outer_split='leave-one-round-out; all phases from a trial stay together',
                    external='earlier 5-vowel run, same day/placement; not a prospective test',
                    sources=[], excluded_data='unattached pilots, hardware checks, demo, unlabelled/failed runs')
    arrays = {}
    for key, run in [('main', Path(main).resolve()), ('early', Path(early).resolve())]:
        before = {name:digest(run/name) for name in ('metadata.json','signals.csv.gz')}
        rows, audit = extract(run)
        if audit['targets'] != list('あいうえお') or audit['speak_seconds'] != 2:
            raise SystemExit('このベンチマークは5母音・SPEAK 2秒のrun専用です(registryの入力形状と6クラス前提)。'
                             f"対象run: targets={audit['targets']} speak={audit['speak_seconds']}。"
                             '子音+母音・単語のrunは analyze_pilot.py のLDA基準で評価し、比較には別途の拡張が必要です。')
        raw = pd.read_csv(run/'signals.csv.gz')[['A1','A2','A3','A4']].to_numpy(float)
        selected = examples(rows, True)
        by_trial = {r['trial_index']:r for r in rows}
        strict, env, waves, covs, images = [], [], [], [], []
        windows = []
        for item in selected:
            r = by_trial[item['trial_index']]
            phase = 'REST' if item['target'] == 'REST' else 'SPEAK'
            a, b = r['source_windows'][phase]
            assert b-a == 2000
            z, feature_row, envelope, covariance = window_inputs(raw[a:b])
            strict.append(feature_row)
            env.append(envelope)
            waves.append(resample_poly(z,1,4,axis=0).T)
            covs.append(covariance)
            _, _, spec = stft(z.T,fs=1000,nperseg=128,noverlap=88,axis=-1,boundary=None)
            images.append(np.log1p(np.abs(spec)))
            windows.append(dict(id=item['id'], trial_index=item['trial_index'],
                                round_index=item['round_index'],phase=phase,start=a,end=b))
        for i,w in enumerate(windows):
            for v in windows[:i]:
                assert max(w['start'],v['start']) >= min(w['end'],v['end']), 'overlapping examples'
        arrays.update({f'{key}_strict':np.array(strict),f'{key}_legacy':np.array([r['x'] for r in selected]),
                       f'{key}_env':np.array(env),f'{key}_wave':np.array(waves),
                       f'{key}_cov':np.array(covs),f'{key}_stft':np.array(images),
                       f'{key}_y':np.array([list('あいうえお').index(r['target']) if r['target']!='REST' else 5 for r in selected]),
                       f'{key}_group':np.array([r['round_index'] for r in selected]),
                       f'{key}_ids':np.array([r['id'] for r in selected])})
        manifest['sources'].append(dict(key=key,path=str(run),sha256=before,timing=audit,windows=windows))
        assert before == {name:digest(run/name) for name in before}
        if key == 'main':
            legacy = {'five_vowels':cross_validate(rows), 'vowels_and_rest':cross_validate(rows,True)}
            if expected_baseline is not None:
                expected = json.loads(Path(expected_baseline).read_text())
                for task in legacy:
                    assert legacy[task]['confusion_matrix']==expected[task]['confusion_matrix']
                    assert legacy[task]['correct']==expected[task]['correct']
            (output/'baseline_reproduction.json').write_text(json.dumps(legacy,ensure_ascii=False,indent=2)+'\n')
    np.savez_compressed(output/'dataset.npz', **arrays)
    (output/'dataset_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(main_vowels=int(sum(arrays['main_y']<5)),main_total=len(arrays['main_y']),
                          early_vowels=int(sum(arrays['early_y']<5)),early_total=len(arrays['early_y']),
                          legacy_correct={k:v['correct'] for k,v in legacy.items()})))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--main',type=Path,default=MAIN,help='主比較のrunフォルダ')
    p.add_argument('--early',type=Path,default=EARLY,help='補助確認のrunフォルダ')
    p.add_argument('--expected-baseline',type=Path,default=None,
                   help='LDA基準の期待結果。旧データ(11/2)の再現確認には '
                        'reports/offline_pilot_20261102_verified/results.json を指定')
    a=p.parse_args()
    prepare(a.output,a.main,a.early,a.expected_baseline)
