"""Formal hiragana-v1 recording through OpenSignals LSL.

All LSL samples are persisted continuously in signals.csv.gz (same Capture as the
pilot). After acquisition each completed trial is cut out of that continuous file
by its cue acknowledgement times and written in the record_hiragana trial format,
so eval_my_hiragana.py can read the run. `--resegment RUN_DIR` repeats the cut offline.
"""
import argparse
import json
import time
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import record_lsl as base
from hiragana_common import ROOT, VERSION, atomic_json, make_plan, protocol

ID_CHARS = set('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-')
TRIAL_FIELDS = ['subject_id', 'session_id', 'condition_id', 'placement_id', 'block_id', 'trial_id', 'target',
                'trial_phase', 'timestamp', 'sample_index', 'channel', 'signal', 'data_source', 'sampling_rate']
PHASES = [('READY', 'ready_duration'), ('SPEAK', 'speak_duration'), ('REST', 'rest_duration')]
LIMITATIONS = ['physical acquisition-to-display latency unvalidated (latency_offset is user supplied)',
               'cue acknowledgement bounds are not measured screen onset',
               'modulo-16 sequence cannot detect loss of 16k frames']

FORMAL_HTML = (base.HTML
               .replace('<h1>Silent Link 接続・合図テスト</h1>', '<h1>Silent Link 正式収録</h1>')
               .replace('接続確認なら、口を動かさずに画面の切り替えだけ確認できます。', '無声で口を動かす。RESTは口を楽にします。')
               .replace('<br>この確認用記録は正式な分類評価には使いません。', '<br>ブロックの間に休憩できます。中断した試行は最初から再収録します。'))
assert FORMAL_HTML != base.HTML and '正式収録' in FORMAL_HTML and 'ブロックの間' in FORMAL_HTML


def segmentation_timeline(sig, rate, mode='strict'):
    """Derive a timeline without changing raw timestamps or waveform samples.

    Linear mode follows LSL's offline sample-index regression approach. It does
    not measure acquisition latency. Raw gaps over the existing 0.5 s limit
    split the fit; a trial window must never cross one of these boundaries.
    """
    local = sig['local_timestamp'].to_numpy(dtype=float)
    if not len(local) or not np.isfinite(local).all():
        raise ValueError('signals.csv.gz has empty or non-finite timestamps')
    if mode == 'strict':
        if np.any(np.diff(local) <= 0):
            raise ValueError('signals.csv.gz is empty or has non-increasing timestamps')
        return local, np.zeros(len(local), dtype=int), dict(method='strict')
    if mode != 'linear':
        raise ValueError('unknown timestamp mode')
    raw = sig['lsl_timestamp'].to_numpy(dtype=float)
    seq = sig['sequence'].to_numpy(dtype=float)
    if (not np.isfinite(raw).all() or np.any(np.diff(raw) <= 0)
            or not np.isfinite(seq).all() or np.any(seq != np.floor(seq))
            or np.any((seq < 0) | (seq > 15)) or np.any(np.diff(seq) % 16 != 1)):
        raise ValueError('linear timeline requires ordered raw timestamps and continuous sequence numbers')
    edges = np.r_[0, np.flatnonzero(np.diff(raw) > .5) + 1, len(raw)]
    timeline = np.empty(len(raw))
    groups = np.empty(len(raw), dtype=int)
    fits = []
    for group, (start, end) in enumerate(zip(edges[:-1], edges[1:])):
        if end - start < 2 * rate:
            raise ValueError('linear timeline requires at least 2 seconds per uninterrupted segment')
        x = np.arange(end - start, dtype=float)
        x -= x.mean()
        y = local[start:end]
        center = float(y.mean())
        slope = float(np.dot(x, y - center) / np.dot(x, x))
        effective_rate = 1 / slope if slope > 0 else float('inf')
        if not np.isfinite(effective_rate) or abs(effective_rate / rate - 1) > .01:
            raise ValueError('effective sampling rate differs from the nominal rate by more than 1%')
        fitted = center + x * slope
        timeline[start:end] = fitted
        groups[start:end] = group
        fits.append(dict(start_sample=int(start), end_sample_exclusive=int(end),
                         effective_rate=effective_rate,
                         residual_ms_quantiles=np.quantile((y - fitted) * 1000, [0, .01, .5, .99, 1]).tolist()))
    if np.any(np.diff(timeline) <= 0):
        raise ValueError('fitted timeline segments overlap; automatic cutting is unsafe')
    details = dict(method='linear_sample_index_to_corrected_lsl_v1', gap_threshold_seconds=.5,
                   max_effective_rate_deviation_fraction=.01,
                   corrected_timestamp_reversals=int(np.count_nonzero(np.diff(local) <= 0)),
                   segments=fits, physical_latency_validated=False,
                   reference='https://labstreaminglayer.readthedocs.io/info/time_synchronization.html')
    return timeline, groups, details


def segment(meta, folder, latency_offset=0.0):
    """Cut every complete attempt out of signals.csv.gz and write per-trial files.

    A phase window is the `round(duration*rate)` consecutive samples starting at the
    first sample whose corrected timestamp is >= ack_local + latency_offset. The window
    must end before the next cue's acknowledgement (+ latency_offset), otherwise the
    attempt is rejected. Returns the number of trials written.
    """
    folder = Path(folder)
    rate = meta['sampling_rate']
    sig = pd.read_csv(folder/'signals.csv.gz')
    index = sig['sample_index'].to_numpy()
    if not np.array_equal(index, np.arange(len(index))):
        raise ValueError('signals.csv.gz sample_index is not contiguous')
    mode = meta.get('timestamp_mode', 'strict')
    meta.pop('timestamp_processing', None)
    lt, groups, timing = segmentation_timeline(sig, rate, mode)
    meta['timestamp_processing'] = timing
    meta['trial_timestamp_basis'] = ('linear estimate from sample index and corrected LSL time'
                                    if mode == 'linear' else 'original corrected LSL time')
    analog = sig[['A1', 'A2', 'A3', 'A4']].to_numpy(dtype=float)
    p = meta['protocol']
    prefix = meta['prefix']
    written = 0
    for attempt in meta['attempts']:
        attempt.pop('file', None)
        attempt.pop('segmentation_error', None)
        if attempt['status'] != 'complete':
            continue
        events = meta['events'][attempt['event_start']:attempt['event_end']]
        if [e['phase'] for e in events] != [x[0] for x in PHASES] or any('phase_end_local' not in e for e in events):
            raise ValueError(f"{attempt['trial_id']}: cue events incomplete")
        frames = []
        for k, (phase, key) in enumerate(PHASES):
            event = events[k]
            n = round(p[key]*rate)
            i0 = int(np.searchsorted(lt, event['ack_local'] + latency_offset, side='left'))
            i1 = i0 + n
            if i1 > len(lt):
                raise ValueError(f"{attempt['trial_id']} {phase}: signal ends before the phase window")
            if groups[i0] != groups[i1-1]:
                raise ValueError(f"{attempt['trial_id']} {phase}: window crosses a timestamp interruption")
            if mode == 'linear' and lt[i0] - (event['ack_local'] + latency_offset) > 2 / rate:
                raise ValueError(f"{attempt['trial_id']} {phase}: cue starts in a timestamp interruption")
            boundary = events[k+1]['ack_local'] if k < 2 else event['phase_end_local']
            if lt[i1-1] > boundary + latency_offset + 0.002:
                raise ValueError(f"{attempt['trial_id']} {phase}: window overruns the next cue")
            if abs((lt[i1-1]-lt[i0]) - (n-1)/rate) > 0.02:
                raise ValueError(f"{attempt['trial_id']} {phase}: sample times do not match the sampling rate")
            frames.append((phase, i0, i1))
        rows = []
        for phase, i0, i1 in frames:
            count = i1 - i0
            rows.append(pd.DataFrame({
                'trial_phase': np.repeat(phase, count*4),
                'timestamp': np.repeat(lt[i0:i1], 4),
                'sample_index': np.repeat(index[i0:i1], 4),
                'channel': np.tile(np.arange(1, 5), count),
                'signal': analog[i0:i1].reshape(-1)}))
        df = pd.concat(rows, ignore_index=True)
        for field, value in [('subject_id', meta['subject_id']), ('session_id', meta['session_id']),
                             ('condition_id', meta['condition_id']), ('placement_id', meta['placement_id']),
                             ('block_id', attempt['block_id']), ('trial_id', attempt['trial_id']),
                             ('target', attempt['target']), ('data_source', meta['data_source']),
                             ('sampling_rate', rate)]:
            df[field] = value
        name = f"{prefix}_{attempt['block_id']}_{attempt['trial_id']}_attempt{attempt['attempt']:02}.csv.gz"
        tmp = folder/(name + '.tmp')
        df[TRIAL_FIELDS].to_csv(tmp, index=False, compression='gzip')
        tmp.replace(folder/name)
        attempt['file'] = name
        written += 1
    meta['latency_offset'] = latency_offset
    return written


def check_ids(a):
    for value in [a.subject, a.session, a.placement]:
        if not value or any(c not in ID_CHARS for c in value):
            raise ValueError('IDs: ASCII letters, digits, underscore, hyphen only')
    if a.condition in ['B', 'C'] and not a.reattached:
        raise ValueError('B/C require --reattached and a new placement ID')
    if not np.isfinite(a.latency_offset) or abs(a.latency_offset) > 1:
        raise ValueError('--latency-offset must be a finite number of seconds within +-1')


def finalize(meta, folder, plan):
    """Segment, then decide evaluation_ready. Never raises; failures are recorded."""
    try:
        written = segment(meta, folder, meta['latency_offset'])
        expected = sum(a['status'] == 'complete' for a in meta['attempts'])
        meta['segmentation'] = dict(status='ok', trials_written=written)
        meta['evaluation_ready'] = (meta['status'] == 'complete' and written == expected == len(plan)
                                    and meta.get('error') is None and not meta.get('check_only', False))
    except Exception as exc:
        meta['segmentation'] = dict(status='error', error=str(exc))
        meta['evaluation_ready'] = False


def run(a):
    check_ids(a)
    p = protocol(a.config)
    plan = make_plan(p)
    check_only = getattr(a, 'check_only', False)
    if check_only:
        plan = plan[:1]
    import pylsl
    streams = pylsl.resolve_byprop('type', a.device_id, minimum=1, timeout=5)
    if len(streams) != 1:
        raise RuntimeError('対象LSL配信が見つからないか複数あります。OpenSignalsでLSLをONにし記録を開始してください')
    inlet = pylsl.StreamInlet(streams[0], max_buflen=5, recover=False)
    capture = server = folder = meta = None
    close_error = None
    try:
        info = inlet.info(timeout=5)
        base.validate_info(info, a.device_id)
        inlet.open_stream(timeout=5)
        offset = float(inlet.time_correction(timeout=5))
        now = datetime.now().astimezone()
        run_id = now.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8]
        prefix = f'{a.subject}_{now:%Y%m%d}_{a.session}_{a.placement}_{run_id}'
        folder = Path(a.output)/prefix
        folder.mkdir(parents=True, exist_ok=False)
        (folder/'stream.xml').write_text(info.as_xml(), encoding='utf-8')
        meta = dict(subject_id=a.subject, session_id=a.session, condition_id=a.condition, placement_id=a.placement,
                    recording_date=now.date().isoformat(), device_name='MuscleBIT', device_id=a.device_id,
                    channel_count=4, channel_mapping={'RAW0': 'A1', 'RAW1': 'A2', 'RAW2': 'A3', 'RAW3': 'A4'},
                    sampling_rate=p['sampling_rate'], software_version=VERSION, random_seed=p['random_seed'],
                    protocol_version=p['protocol_version'], protocol=p, data_source='musclebit',
                    transport='opensignals_lsl', placement_notes=a.placement_notes, photo=a.photo,
                    reference_position=a.reference_position, reattached=a.reattached, run_id=run_id, prefix=prefix,
                    status='recording', error=None, evaluation_ready=False, completed_trials=0,
                    latency_offset=a.latency_offset, units='raw 10-bit ADC counts',
                    timestamp_basis='LSL timestamp + recorded clock correction; phases cut at cue ack + latency_offset',
                    timestamp_mode=getattr(a, 'timestamp_mode', None) or 'strict',
                    check_only=check_only, planned_trials=len(plan),
                    purpose='hardware_check' if check_only else 'formal_recording',
                    limitations=LIMITATIONS, plan=plan, events=[], attempts=[])

        def save():
            atomic_json(folder/'metadata.json', meta)
        save()
        capture = base.Capture(inlet, pylsl.local_clock, folder, offset)
        capture.start()
        ready = time.monotonic() + 5
        while capture.summary()['samples'] < 1000:
            capture.check()
            if time.monotonic() > ready:
                raise RuntimeError('初期データが不足しています')
            time.sleep(.05)
        control = base.CueControl(pylsl.local_clock)
        control.state['message'] = 'OpenSignalsは記録したまま、開始を押してください'
        html = FORMAL_HTML
        if check_only:
            html = (html.replace('正式収録', '接続・保存テスト')
                    .replace('無声で口を動かす。RESTは口を楽にします。', '電極は貼らず、口を動かさずに画面を確認します。')
                    .replace('ブロックの間に休憩できます。中断した試行は最初から再収録します。',
                             '1試行で自動終了します。この記録は分類評価に使いません。'))
        server = base.serve(control, capture, a.port, html=html)
        url = f'http://127.0.0.1:{server.server_port}/?token={control.token}'
        print('収録画面: ' + url, flush=True)
        atomic_json(folder/'ui.json', {'url': url})
        previous_block = None
        for i, trial in enumerate(plan):
            if control.stopped:
                break
            waiting = '待機'
            if previous_block is not None and trial['block_id'] != previous_block:
                with control.lock:
                    control.running = False
                waiting = '休憩'
            previous_block = trial['block_id']
            attempt_no = 0
            complete = False
            while not complete and not control.stopped:
                control.state['message'] = f"{trial['block_id']} {i+1}/{len(plan)}"
                control.publish(waiting, '開始 / 再開を押してください')
                while not control.running and not control.stopped:
                    capture.check()
                    time.sleep(.05)
                if control.stopped:
                    break
                waiting = '待機'
                attempt_no += 1
                generation = control.generation
                attempt = dict(**trial, attempt=attempt_no, status='recording', event_start=len(meta['events']))
                meta['attempts'].append(attempt)
                save()
                try:
                    for phase, key in PHASES:
                        base.cue(control, capture, 'REST' if phase == 'REST' else trial['target'], phase,
                                 p[key], generation, meta['events'], save)
                    attempt['status'] = 'complete'
                    complete = True
                    meta['completed_trials'] += 1
                except base.Interrupted:
                    attempt['status'] = 'discarded'
                finally:
                    attempt['event_end'] = len(meta['events'])
                    save()
        meta['status'] = 'interrupted' if control.stopped else 'complete'
        control.publish('終了', '記録を保存しました。OpenSignalsの記録も停止してください')
        time.sleep(.3)
        return folder
    except BaseException as exc:
        if meta is not None:
            meta.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'error', error=str(exc))
        raise
    finally:
        if capture:
            try:
                capture.close()
            except Exception as exc:
                close_error = str(exc)
                meta.update(status='error', error=close_error)
            meta['reception'] = capture.summary()
        else:
            inlet.close_stream()
        if meta is not None:
            for attempt in meta['attempts']:
                if attempt['status'] == 'recording':
                    attempt['status'] = 'discarded'
            if capture:
                finalize(meta, folder, plan)
            atomic_json(folder/'metadata.json', meta)
            print(f"{folder} status={meta['status']} evaluation_ready={meta['evaluation_ready']} "
                  f"segmentation={meta.get('segmentation')}", flush=True)
        if server:
            server.shutdown()
            server.server_close()
        if close_error:
            raise RuntimeError(close_error)


def resegment(folder, latency_offset, timestamp_mode=None):
    folder = Path(folder)
    meta = json.loads((folder/'metadata.json').read_text())
    if meta.get('protocol_version') is None or 'events' not in meta:
        raise ValueError('not a formal LSL run')
    meta['latency_offset'] = latency_offset
    if timestamp_mode is not None:
        meta['timestamp_mode'] = timestamp_mode
    finalize(meta, folder, meta['plan'])
    atomic_json(folder/'metadata.json', meta)
    print(meta['segmentation'], 'evaluation_ready=', meta['evaluation_ready'])
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--device-id', help='OpenSignals LSL stream type (required when recording)')
    ap.add_argument('--output', type=Path, default=ROOT/'data/my_hiragana/raw/musclebit')
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--config')
    ap.add_argument('--check-only', action='store_true',
                    help='one unattached-electrode trial; always excluded from classification evaluation')
    ap.add_argument('--condition', choices=['A', 'B', 'C'], default='A')
    ap.add_argument('--reattached', action='store_true')
    ap.add_argument('--latency-offset', type=float, default=0.0,
                    help='seconds added to the cue acknowledgement time when cutting phases (unvalidated; default 0)')
    ap.add_argument('--resegment', type=Path, metavar='RUN_DIR')
    ap.add_argument('--timestamp-mode', choices=['strict', 'linear'], default=None,
                    help='strict: original corrected timestamps; linear: offline dejitter with raw data retained')
    for key, default in [('subject', 'SELF01'), ('session', 'S01'), ('placement', 'P01'),
                         ('placement-notes', ''), ('photo', ''), ('reference-position', '')]:
        ap.add_argument('--' + key, default=default)
    a = ap.parse_args()
    if a.check_only and a.output == ROOT/'data/my_hiragana/raw/musclebit':
        a.output = ROOT/'data/lsl_formal_check'
    if a.resegment:
        resegment(a.resegment, a.latency_offset, a.timestamp_mode)
    else:
        if not a.device_id:
            ap.error('--device-id is required when recording')
        run(a)


if __name__ == '__main__':
    main()
