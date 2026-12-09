"""Continuous OpenSignals LSL pilot recorder. Not a validated training dataset.
Run with --probe-seconds 10 for no-cue reception, or open the printed browser URL.
"""
import argparse
import csv
import gzip
import json
import math
import random
import secrets
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from hiragana_common import ROOT, atomic_json

LABELS = ['nSeq', 'RAW0', 'RAW1', 'RAW2', 'RAW3']
FIELDS = ['sample_index', 'sequence', 'lsl_timestamp', 'clock_correction',
          'local_timestamp', 'received_local_timestamp', 'A1', 'A2', 'A3', 'A4']


def validate_info(info, device_id):
    if info.name() != 'OpenSignals' or info.type() != device_id:
        raise ValueError('指定したOpenSignals機器ではありません')
    labels = [x.text or '' for x in ET.fromstring(info.as_xml()).findall('./desc/channels/channel/label')]
    if info.channel_count() != 5 or labels != LABELS or info.nominal_srate() != 1000:
        raise ValueError('OpenSignalsをA1〜A4のみON、RAW、1000 Hzにしてください')
    return labels


class Capture:
    """Only the receiver thread touches the inlet and signal file after start.
    Every received sample is persisted, including WAIT, PAUSE and cue transitions.
    Sequence wrap by 16 cannot prove absence of all packet loss.
    """
    def __init__(self, inlet, clock, folder, correction):
        self.inlet, self.clock, self.folder = inlet, clock, Path(folder)
        self.correction = correction
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.error = None
        self.count = 0
        self.last_seq = self.last_raw = None
        self.first_raw = None
        self.last_received = clock()
        self.minimum = np.full(4, np.inf)
        self.maximum = np.full(4, -np.inf)
        self.clipped = np.zeros(4, dtype=int)
        self.corrections = [dict(local_timestamp=clock(), offset=correction)]
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def accept(self, samples, stamps, received, writer):
        x = np.asarray(samples, dtype=float)
        ts = np.asarray(stamps, dtype=float)
        if x.shape != (len(ts), 5) or not len(ts) or not np.isfinite(x).all() or not np.isfinite(ts).all():
            raise ValueError('非有限値または不正なLSLデータ')
        seq, analog = x[:, 0], x[:, 1:]
        if np.any(seq != np.floor(seq)) or np.any((seq < 0) | (seq > 15)):
            raise ValueError('不正なシーケンス番号')
        if np.any(np.diff(seq) % 16 != 1) or (self.last_seq is not None and (seq[0] - self.last_seq) % 16 != 1):
            raise ValueError('連番の不連続を検出。記録を中止します')
        if np.any(np.diff(ts) <= 0) or (self.last_raw is not None and ts[0] <= self.last_raw):
            raise ValueError('LSL時刻が逆行または重複しています')
        if np.any((analog < 0) | (analog > 1023)) or np.any(analog != np.floor(analog)):
            raise ValueError('RAW ADC範囲外、またはRAW以外の値です')
        local = ts + self.correction
        if received - local[-1] > 2 or local[-1] - received > .5:
            raise ValueError('受信データの時刻が現在時刻から離れています')
        if self.last_raw is not None and ts[0] - self.last_raw > .5:
            raise ValueError('LSL時刻に0.5秒を超える中断があります')
        for j, row in enumerate(x):
            writer.writerow([self.count+j, int(row[0]), ts[j], self.correction, local[j], received, *row[1:]])
        with self.lock:
            self.count += len(ts)
            self.last_seq, self.last_raw = int(seq[-1]), float(ts[-1])
            if self.first_raw is None:
                self.first_raw = float(ts[0])
            self.last_received = received
            self.minimum = np.minimum(self.minimum, analog.min(0))
            self.maximum = np.maximum(self.maximum, analog.max(0))
            self.clipped += np.sum((analog == 0) | (analog == 1023), axis=0)

    def _run(self):
        try:
            with gzip.open(self.folder/'signals.csv.gz', 'wt', encoding='utf-8', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(FIELDS)
                while not self.stop_event.is_set():
                    # refresh clock mapping; retain each offset for offline inspection
                    if self.clock() - self.corrections[-1]['local_timestamp'] >= 10:
                        self.correction = float(self.inlet.time_correction(timeout=.5))
                        self.corrections.append(dict(local_timestamp=self.clock(), offset=self.correction))
                    samples, stamps = self.inlet.pull_chunk(timeout=.2, max_samples=256)
                    now = self.clock()
                    if stamps:
                        self.accept(samples, stamps, now, writer)
                        f.flush()
                    elif now - self.last_received > 2:
                        raise RuntimeError('2秒間データが届きません。OpenSignalsの記録状態を確認してください')
        except BaseException as exc:
            self.error = str(exc)
        finally:
            try:
                self.inlet.close_stream()
            except Exception as exc:
                self.error = self.error or str(exc)

    def check(self):
        if self.error:
            raise RuntimeError(self.error)

    def close(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=4)
            if self.thread.is_alive():
                raise RuntimeError('受信処理を停止できませんでした。記録ファイルは未確定です')
        self.check()

    def summary(self):
        with self.lock:
            return dict(samples=self.count, minimum=self.minimum.tolist() if self.count else [],
                        maximum=self.maximum.tolist() if self.count else [],
                        boundary_samples=self.clipped.tolist(), first_lsl_timestamp=self.first_raw,
                        last_lsl_timestamp=self.last_raw, clock_corrections=list(self.corrections))


HTML = '''<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Silent Link 接続・合図テスト</title><style>
body{font-family:system-ui,sans-serif;background:#11242e;color:#f6fbff;text-align:center;margin:40px auto;max-width:850px;padding:0 20px}
h1{font-size:24px}#target{font-size:120px;line-height:1.4;margin:30px}#phase{font-size:30px}button{font-size:20px;padding:14px 24px;margin:10px;border:0;border-radius:10px}p{line-height:1.8}#status{font-size:16px;color:#aac9d8}</style>
<h1>Silent Link 接続・合図テスト</h1><p>準備 → 口を動かす → 休む。あいうえおを1周します。<br>接続確認なら、口を動かさずに画面の切り替えだけ確認できます。</p>
<div id="target">待機</div><div id="phase">接続確認中</div><p id="status"></p>
<button onclick="sendCommand('start')">開始 / 再開</button><button onclick="sendCommand('pause')">一時停止</button><button onclick="sendCommand('stop')">終了</button>
<p>別のタブに移動すると一時停止します。中断した試行は最初からやり直します。<br>この確認用記録は正式な分類評価には使いません。</p>
<script>
const token=new URLSearchParams(location.search).get('token');
const client=crypto.randomUUID();let current=-1,busy=false;
let lastCmd='ボタン未操作';
async function sendCommand(action,extra={}){try{const r=await fetch('/command',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({token,client,action,...extra})});
 if(action!=='ack')lastCmd='「'+action+'」→ '+(r.ok?'受付':'拒否 '+r.status)+' '+new Date().toLocaleTimeString();return r}catch(e){lastCmd='「'+action+'」送信失敗：'+e.message}}
document.addEventListener('visibilitychange',()=>{if(document.hidden)sendCommand('pause')});
async function poll(){if(busy)return;busy=true;try{
 const r=await fetch('/state?token='+token+'&client='+client,{cache:'no-store'});if(!r.ok)throw Error('他の画面が接続中か、URLが無効です');const s=await r.json();
 document.getElementById('status').textContent=s.message+' ／ 受信 '+s.samples+' サンプル ／ '+lastCmd;
 if('connection_ready' in s)document.querySelector('button').disabled=!s.connection_ready;
 if(s.id!==current){current=s.id;document.getElementById('target').textContent=s.target;document.getElementById('phase').textContent=s.phase;
 const id=s.id;if(s.needs_ack&&!document.hidden)requestAnimationFrame(()=>requestAnimationFrame(()=>{if(current===id)sendCommand('ack',{id,browser_ms:performance.now()})}));}
 if(s.target==='終了'){clearInterval(polling);document.querySelectorAll('button').forEach(b=>b.disabled=true);}
 }catch(e){document.getElementById('status').textContent='接続を確認してください：'+e.message}finally{busy=false}}
const polling=setInterval(poll,50);poll();</script></html>'''


class CueControl:
    def __init__(self, clock):
        self.clock = clock
        self.lock = threading.Lock()
        self.token = secrets.token_urlsafe(24)
        self.owner = None
        self.last_poll = clock()
        self.running = False
        self.stopped = False
        self.generation = 0
        self.ack = None
        self.state = dict(id=0, target='待機', phase='準備中', message='', needs_ack=False)

    def snapshot(self, client):
        with self.lock:
            if self.owner is None:
                self.owner = client
            if self.owner != client:
                if self.running or self.clock() - self.last_poll < 2.0:
                    raise ValueError('別の画面が接続中です')
                self.owner = client
            self.last_poll = self.clock()
            return dict(self.state)

    def command(self, client, action, payload):
        with self.lock:
            if self.owner != client:
                raise ValueError('画面の所有者が異なります')
            if action == 'start':
                self.running = True
            elif action == 'pause':
                self.running = False
                self.generation += 1
            elif action == 'stop':
                self.stopped = True
                self.generation += 1
            elif action == 'ack':
                ms = payload.get('browser_ms')
                if payload.get('id') == self.state['id'] and self.state['needs_ack'] and self.ack is None:
                    if not isinstance(ms, (float,int)) or not math.isfinite(ms):
                        raise ValueError('不正な画面時刻')
                    self.ack = dict(ack_local=self.clock(), browser_ms=ms)
            else:
                raise ValueError('不明な操作')

    def publish(self, target, phase, needs_ack=False):
        with self.lock:
            self.state.update(id=self.state['id']+1, target=target, phase=phase, needs_ack=needs_ack)
            self.ack = None
            return dict(id=self.state['id'], published_local=self.clock())

    def interrupted(self, generation):
        with self.lock:
            if self.running and self.clock()-self.last_poll > 1:
                self.running = False
                self.generation += 1
            return self.stopped or not self.running or generation != self.generation


def serve(control, capture, port, html=None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            if self.command == 'POST':
                print('request: POST', self.path, args[1:], flush=True)

        def send(self, code, data, mime):
            self.send_response(code)
            self.send_header('Content-Type', mime)
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlparse(self.path)
            q = parse_qs(url.query)
            if q.get('token', [''])[0] != control.token:
                self.send(403,b'Invalid token','text/plain');return
            if url.path == '/state':
                try:
                    client=q.get('client',[''])[0]
                    if not client:raise ValueError('client required')
                    s=control.snapshot(client)
                    s['samples']=capture.summary()['samples']
                    self.send(200,json.dumps(s,ensure_ascii=False).encode(),'application/json')
                except ValueError:
                    self.send(409,b'Another client owns this session','text/plain')
            elif url.path == '/':
                self.send(200,(html or HTML).encode(),'text/html; charset=utf-8')
            else:self.send(404,b'Not found','text/plain')

        def do_POST(self):
            try:
                if self.path!='/command':raise ValueError('path')
                length=int(self.headers.get('Content-Length',0))
                if not 0 < length < 4096:raise ValueError('length')
                data=json.loads(self.rfile.read(length))
                if data.get('token')!=control.token:raise ValueError('token')
                control.command(data.get('client'),data.get('action'),data)
                print('command ok:',data.get('action'),flush=True)
                self.send(200,b'{}','application/json')
            except (ValueError,TypeError) as exc:
                print('command rejected:',repr(exc),flush=True)
                self.send(400,b'Invalid request','text/plain')
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    return server


class Interrupted(Exception):
    pass


def cue(control, capture, target, phase, duration, generation, events, save):
    event=dict(target=target,phase=phase,**control.publish(target,phase,True))
    events.append(event)
    save()
    deadline=time.monotonic()+2
    while True:
        capture.check()
        if control.interrupted(generation):raise Interrupted()
        with control.lock:
            ack=dict(control.ack) if control.ack else None
        if ack:break
        if time.monotonic()>deadline:raise RuntimeError('画面表示の確認が2秒以内に届きませんでした')
        time.sleep(.01)
    event.update(ack)
    event['publish_to_ack_seconds']=ack['ack_local']-event['published_local']
    save()
    if event['publish_to_ack_seconds'] > .25:
        raise RuntimeError('画面表示の確認に250 ms以上かかりました。記録は評価に使いません')
    # Ack time is a host-side upper bound, not a measured physical display onset.
    end=ack['ack_local']+duration
    while control.clock()<end:
        capture.check()
        if control.interrupted(generation):raise Interrupted()
        time.sleep(.01)
    event['phase_end_local']=control.clock()
    save()


def load_vocab(name='vowels'):
    sets=json.loads((ROOT/'config/vocab.json').read_text(encoding='utf-8'))
    if name not in sets or name.startswith('_'):
        raise ValueError(f'unknown vocab {name!r}; choose from '+', '.join(k for k in sets if not k.startswith('_')))
    v=sets[name];t=v['targets']
    if len(t)!=len(set(t)) or not 2<=len(t)<=46 or not 1<=v['speak_seconds']<=6:
        raise ValueError('invalid vocab definition')
    return list(t),v['speak_seconds']


def make_pilot_plan(repetitions=1, order='fixed', seed=42, targets=None):
    if type(repetitions) is not int or not 1 <= repetitions <= 100:
        raise ValueError('repetitions must be an integer in [1,100]')
    if order not in ('fixed', 'randomized') or type(seed) is not int:
        raise ValueError('order must be fixed/randomized and seed must be an integer')
    rng = random.Random(seed)
    plan = []
    for round_index in range(1, repetitions + 1):
        round_targets = list(targets or 'あいうえお')
        if order == 'randomized':
            rng.shuffle(round_targets)
        for j, target in enumerate(round_targets):
            plan.append(dict(target=target, round_index=round_index,
                             trial_index=len(plan)+1, rest_example=j == 0))
    return plan


def pilot_html(repetitions, order='fixed', targets=None):
    targets = list(targets or 'あいうえお');n = len(targets)
    html = (HTML.replace('Silent Link 接続・合図テスト','Silent Link 母音の繰り返し収録' if n == 5 and targets == list('あいうえお') else 'Silent Link 語彙の繰り返し収録')
            .replace('あいうえおを1周します。',f'{"、".join(targets)} を{repetitions}セット連続で収録します（全{n*repetitions}試行）。')
            .replace('接続確認なら、口を動かさずに画面の切り替えだけ確認できます。',
                     'SPEAKでは声を出さずに口を動かし、RESTでは力を抜いてください。'))
    if order == 'randomized':
        html = html.replace('準備 → 口を動かす → 休む。', f'各セットで{n}項目をランダムに提示します。準備 → 口を動かす → 休む。')
    return html


def run(a,server_factory=None):
    # Validate before connecting or creating files.
    if a.probe_seconds is not None and not 0 < a.probe_seconds <= 60:
        raise ValueError('probe seconds must be in (0,60]')
    repetitions=getattr(a,'repetitions',1)
    order, seed = getattr(a, 'order', 'fixed'), getattr(a, 'seed', 42)
    vocab=getattr(a,'vocab','vowels')
    targets,speak=load_vocab(vocab)
    if getattr(a,'speak_seconds',None) is not None:
        if not 1<=a.speak_seconds<=6:raise ValueError('speak seconds must be in [1,6]')
        speak=a.speak_seconds
    plan = make_pilot_plan(repetitions, order, seed, targets)
    import pylsl
    streams=pylsl.resolve_byprop('type',a.device_id,minimum=1,timeout=5)
    if len(streams)!=1:
        raise RuntimeError('対象LSL配信が見つからないか複数あります。OpenSignalsでLSLをONにし記録を開始してください')
    inlet=pylsl.StreamInlet(streams[0],max_buflen=5,recover=False)
    capture=server=None
    folder=meta=None
    try:
        info=inlet.info(timeout=5)
        validate_info(info,a.device_id)
        inlet.open_stream(timeout=5)
        offset=float(inlet.time_correction(timeout=5))
        now=datetime.now().astimezone()
        folder=Path(a.output)/(now.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
        folder.mkdir(parents=True,exist_ok=False)
        (folder/'stream.xml').write_text(info.as_xml(),encoding='utf-8')
        meta=dict(status='recording',recording_date=now.isoformat(),transport='opensignals_lsl',
                  data_source='musclebit',evaluation_ready=False,purpose='connection_and_cue_pilot',
                  device_id=a.device_id,sampling_rate=1000,channel_labels=LABELS,
                  channel_mapping={'RAW0':'A1','RAW1':'A2','RAW2':'A3','RAW3':'A4'},
                  timestamp_basis='raw LSL + recorded clock correction; cue publish/ack use pylsl.local_clock',
                  limitations=['physical acquisition-to-display latency unvalidated',
                               'modulo-16 sequence cannot detect loss of 16k frames',
                               'cue acknowledgement bounds are not measured screen onset'],
                  events=[],attempts=[],completed_trials=0,planned_trials=len(plan),
                  plan=plan, presentation_order=order, random_seed=seed,
                  protocol={'vocab':vocab,'targets':targets,'ready':1,'speak':speak,'rest':2,'repetitions':repetitions})
        def save():atomic_json(folder/'metadata.json',meta)
        save()
        capture=Capture(inlet,pylsl.local_clock,folder,offset)
        capture.start()
        ready=time.monotonic()+5
        while capture.summary()['samples']<1000:
            capture.check()
            if time.monotonic()>ready:raise RuntimeError('初期データが不足しています')
            time.sleep(.05)
        if a.probe_seconds is not None:
            end=time.monotonic()+a.probe_seconds
            while time.monotonic()<end:
                capture.check();time.sleep(.05)
            meta['status']='probe_complete'
        else:
            control=CueControl(pylsl.local_clock)
            control.state['message']='OpenSignalsは記録したまま、開始を押してください'
            html=pilot_html(repetitions, order, targets)
            server=(serve(control,capture,a.port,html=html) if server_factory is None else
                    server_factory(control,capture,a.port,html=html,folder=folder))
            url=f'http://127.0.0.1:{server.server_port}/?token={control.token}'
            print('収録画面: '+url,flush=True)
            atomic_json(folder/'ui.json',{'url':url})
            for trial in plan:
                target=trial['target']
                completed=False
                while not completed and not control.stopped:
                    control.state['message']=(f"セット {trial['round_index']}/{repetitions} ・ "
                                              f"完了 {meta['completed_trials']}/{len(plan)}試行 ・ OpenSignalsは記録したままにしてください")
                    control.publish('待機','開始 / 再開を押してください')
                    while not control.running and not control.stopped:
                        capture.check();time.sleep(.05)
                    if control.stopped:break
                    generation=control.generation
                    attempt=dict(**trial,status='recording',event_start=len(meta['events']))
                    meta['attempts'].append(attempt);save()
                    try:
                        for phase,duration in [('READY',1),('SPEAK',speak),('REST',2)]:
                            cue(control,capture,'休む' if phase=='REST' else target,phase,duration,
                                generation,meta['events'],save)
                        attempt['status']='complete';completed=True
                        meta['completed_trials']+=1
                    except Interrupted:
                        attempt['status']='discarded'
                    finally:
                        attempt['event_end']=len(meta['events']);save()
                if control.stopped:break
            meta['status']='interrupted' if control.stopped else 'pilot_complete'
            control.state['message']=f"完了 {meta['completed_trials']}/{len(plan)}試行。OpenSignalsの記録を停止して保存してください"
            control.publish('終了','記録を保存しました。OpenSignalsの記録も停止してください')
            # Give the browser time to fetch the final state before shutting down.
            time.sleep(.3)
        return folder
    except BaseException as exc:
        if meta is not None:
            meta.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'error',error=str(exc))
        raise
    finally:
        close_error=None
        if capture:
            try:capture.close()
            except Exception as exc:
                close_error=str(exc)
                meta.update(status='error',error=close_error)
            meta['reception']=capture.summary()
        else:
            inlet.close_stream()
        if meta is not None:
            for attempt in meta['attempts']:
                if attempt['status']=='recording':attempt['status']='discarded'
            atomic_json(folder/'metadata.json',meta)
            print(json.dumps(dict(folder=str(folder),status=meta['status'],reception=meta.get('reception')),ensure_ascii=False),flush=True)
        if server:
            server.shutdown();server.server_close()
        if close_error:raise RuntimeError(close_error)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device-id', required=True, help='OpenSignals LSL stream type (device ID)')
    p.add_argument('--output',type=Path,default=ROOT/'data/lsl_pilot')
    p.add_argument('--probe-seconds',type=float)
    p.add_argument('--port',type=int,default=8765)
    p.add_argument('--repetitions',type=int,default=1,help='number of consecutive vocabulary sets (1-100)')
    p.add_argument('--vocab',default='vowels',help='config/vocab.json の語彙セット名(vowels/cv_mks/words10/gojuon)')
    p.add_argument('--speak-seconds',type=float,default=None,help='SPEAKの秒数。省略時は語彙セットの既定')
    p.add_argument('--order',choices=['fixed','randomized'],default='fixed')
    p.add_argument('--seed',type=int,default=42,help='saved presentation seed; does not change on trial retry')
    p.add_argument('--persistent-ui',action='store_true',help='keep the page available while waiting for or reconnecting LSL')
    a=p.parse_args()
    if a.persistent_ui:
        from record_pilot_site import run as run_site
        run_site(a)
    else:run(a)

if __name__=='__main__':main()
