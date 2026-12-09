"""Browser cue UI with per-trial durable commits; --demo works without hardware."""
import argparse, csv, gzip, json, os, threading, time, uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np
from hiragana_common import ROOT, VERSION, atomic_json, protocol, make_plan, source

HTML = '''<!doctype html><meta charset="utf-8"><title>ひらがな収録</title><style>body{font:24px sans-serif;background:#10222c;color:white;text-align:center}#target{font-size:160px;margin:20px}button{font-size:22px;padding:14px;margin:8px}pre{white-space:pre-wrap;overflow-wrap:anywhere}#source{font-size:16px;overflow-wrap:anywhere;margin:0 auto;max-width:90%}</style><h1>ひらがな収録</h1><div id="source"></div><div id="target">待機</div><div id="phase"></div><pre id="detail"></pre><button onclick="cmd('start')">開始 / 再開</button><button onclick="cmd('pause')">一時停止</button><button onclick="cmd('retry')">試行やり直し</button><button onclick="cmd('stop')">途中終了</button><p>無声で口を動かす。RESTは口を楽に。中断した試行は最初から再収録します。</p><script>async function cmd(c){await fetch('/'+c,{method:'POST'})}setInterval(async()=>{let s=await(await fetch('/state')).json();for(let k of ['target','phase','source'])document.getElementById(k).textContent=s[k]||'';document.getElementById('detail').textContent=`trial ${s.trial||0}/${s.total}　block ${s.block||'-'}　残り ${s.remaining}\n${s.message||''}`},100)</script>'''

class Control:
    def __init__(self,total,headless):
        self.run=threading.Event(); self.stop=threading.Event(); self.retry=threading.Event()
        if headless:self.run.set()
        self.state=dict(total=total,remaining=total,phase='WAIT',target='',source='',message='開始を押してください')

def serve(control,port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_GET(self):
            payload=json.dumps(control.state,ensure_ascii=False).encode() if self.path=='/state' else HTML.encode()
            self.send_response(200);self.send_header('Content-Type','application/json' if self.path=='/state' else 'text/html; charset=utf-8');self.end_headers();self.wfile.write(payload)
        def do_POST(self):
            if self.path=='/start':control.run.set()
            elif self.path=='/pause':control.run.clear();control.retry.set()
            elif self.path=='/retry':control.retry.set()
            elif self.path=='/stop':control.stop.set()
            else:self.send_error(404);return
            self.send_response(204);self.end_headers()
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    threading.Thread(target=server.serve_forever,daemon=True).start();return server

def record(a,c=None):
    p=protocol(a.config);rate=a.sampling_rate or (p['demo_sampling_rate'] if a.demo else p['sampling_rate'])
    if a.speed!=1 and not a.demo:raise ValueError('--speed is demo only')
    if not np.isfinite(a.speed) or a.speed<=0:raise ValueError('speed must be positive')
    if a.condition in ['B','C'] and not a.reattached:raise ValueError('B/C require --reattached and a new placement ID')
    dev=source(a.demo,rate,p['random_seed']);plan=make_plan(p);c=c or Control(len(plan),True)
    now=datetime.now().astimezone();run_id=now.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]
    for value in [a.subject,a.session,a.placement]:
        if not value or any(x not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for x in value):raise ValueError('IDs: ASCII letters, digits, underscore, hyphen only')
    prefix=f'{a.subject}_{now:%Y%m%d}_{a.session}_{a.placement}_{run_id}'
    folder=Path(a.output)/('demo' if a.demo else 'musclebit')/prefix;folder.mkdir(parents=True,exist_ok=False)
    meta=dict(subject_id=a.subject,session_id=a.session,condition_id=a.condition,placement_id=a.placement,
        recording_date=now.date().isoformat(),device_name='Demo4ch' if a.demo else 'MuscleBIT',channel_count=4,
        sampling_rate=rate,software_version=VERSION,random_seed=p['random_seed'],protocol_version=p['protocol_version'],
        demo_speed=a.speed,protocol=p,data_source='demo' if a.demo else 'musclebit',placement_notes=a.placement_notes,photo=a.photo,
        reference_position=a.reference_position,reattached=a.reattached,run_id=run_id,status='recording',completed_trials=0,
        timestamp_basis='host phase origin + sample offset; nominal, device alignment unverified',units='arbitrary' if a.demo else 'adapter-defined',plan=plan,attempts=[])
    atomic_json(folder/'metadata.json',meta);c.state['source']=meta['data_source'].upper()+' — '+str(folder)
    sample_index=0
    try:
        for i,tr in enumerate(plan):
            complete=False;attempt=0
            while not complete and not c.stop.is_set():
                while not c.run.wait(.1):
                    c.state.update(phase='PAUSED')
                    if c.stop.is_set():break
                if c.stop.is_set():break
                c.retry.clear();attempt+=1;chunks=[]
                c.state.update(trial=i+1,block=tr['block_id'],remaining=len(plan)-i,target=tr['target'],message='')
                for phase,key in [('READY','ready_duration'),('SPEAK','speak_duration'),('REST','rest_duration')]:
                    c.state.update(phase=phase,target='REST' if phase=='REST' else tr['target'])
                    n=round(p[key]*rate)
                    if n<2:raise ValueError('Each phase needs >=2 samples')
                    start=time.time();offset=0
                    while offset<n and not c.stop.is_set() and not c.retry.is_set():
                        count=min(max(1,int(rate/10)),n-offset);deadline=time.monotonic()+count/rate/a.speed;x=np.asarray(dev.read(count,phase))
                        if x.shape!=(count,4) or not np.isfinite(x).all():raise ValueError('Invalid 4ch source data')
                        chunks.append((phase,start+offset/rate,sample_index,x));sample_index+=count;offset+=count
                        while time.monotonic()<deadline and not c.stop.is_set() and not c.retry.is_set():time.sleep(min(.01,max(0,deadline-time.monotonic())))
                    if c.stop.is_set() or c.retry.is_set():break
                complete=not c.stop.is_set() and not c.retry.is_set()
                name=f'{prefix}_{tr["block_id"]}_{tr["trial_id"]}_attempt{attempt:02}.csv.gz';tmp=folder/(name+'.tmp')
                fields=['subject_id','session_id','condition_id','placement_id','block_id','trial_id','target','trial_phase','timestamp','sample_index','channel','signal','data_source','sampling_rate']
                with gzip.open(tmp,'wt',encoding='utf-8',newline='') as f:
                    w=csv.writer(f);w.writerow(fields)
                    for phase,ts,idx,x in chunks:
                        for k,row in enumerate(x):
                            for ch,v in enumerate(row):w.writerow([a.subject,a.session,a.condition,a.placement,tr['block_id'],tr['trial_id'],tr['target'],phase,ts+k/rate,idx+k,ch+1,float(v),meta['data_source'],rate])
                with tmp.open('rb') as f:os.fsync(f.fileno())
                os.replace(tmp,folder/name)
                meta['attempts'].append(dict(**tr,file=name,attempt=attempt,status='complete' if complete else 'discarded'))
                meta['completed_trials']+=int(complete);atomic_json(folder/'metadata.json',meta)
            if c.stop.is_set():break
        meta['status']='interrupted' if c.stop.is_set() else 'complete'
    except BaseException as exc:
        meta.update(status='error',error=str(exc));raise
    finally:
        dev.close();atomic_json(folder/'metadata.json',meta)
        atomic_json(ROOT/'data/my_hiragana/metadata'/f'{prefix}.json',meta)
        c.state.update(phase=meta['status'].upper(),remaining=len(plan)-meta['completed_trials'],message=str(folder))
    return folder

def parser():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--demo',action='store_true');p.add_argument('--headless',action='store_true');p.add_argument('--speed',type=float,default=1);p.add_argument('--config');p.add_argument('--sampling-rate',type=int)
    for k,d in [('subject','SELF01'),('session','S01'),('placement','P01'),('placement-notes',''),('photo',''),('reference-position','')]:p.add_argument('--'+k,default=d)
    p.add_argument('--condition',choices=['A','B','C'],default='A');p.add_argument('--reattached',action='store_true');p.add_argument('--port',type=int,default=8765);p.add_argument('--output',default=ROOT/'data/my_hiragana/raw');return p

def main():
    a=parser().parse_args();c=Control(len(make_plan(protocol(a.config))),a.headless);server=None
    if not a.headless:
        server=serve(c,a.port);print(f'収録画面: http://127.0.0.1:{server.server_port} (ブラウザで開く)',flush=True)
    try:
        folder=record(a,c);print(folder,flush=True)
        if server:
            print('画面は確認可能です。終了: Ctrl+C',flush=True)
            while True:time.sleep(.2)
    except KeyboardInterrupt:pass
    finally:
        if server:server.shutdown()
if __name__=='__main__':main()
