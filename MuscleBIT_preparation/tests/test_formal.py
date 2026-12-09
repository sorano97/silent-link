import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import record_lsl as r
import record_formal_lsl as f
import eval_my_hiragana as evaluator
from test_lsl import Info

class PacedInlet:
    """Deterministic 1 kHz stream: sample k has timestamp t0+k/1000, delivered in real time."""
    def __init__(self,*a,**k):self.n=0;self.t0=time.monotonic();self.closed=False
    def info(self,timeout):return Info()
    def open_stream(self,timeout):pass
    def time_correction(self,timeout):return 0.
    def close_stream(self):self.closed=True
    def pull_chunk(self,timeout,max_samples):
        time.sleep(.02)
        last=int((time.monotonic()-self.t0)*1000)
        if last<=self.n:return [],[]
        k=np.arange(self.n,last);self.n=last
        value=np.round(500+np.sin(k/20.)*100)
        return np.column_stack([k%16,value,value+1,value+2,value+3]).tolist(),(self.t0+k/1000.).tolist()

def make_config(tmp):
    p=json.loads((Path(__file__).resolve().parents[1]/'config/hiragana_protocol.json').read_text())
    p.update(blocks=2,trials_per_class_per_block=1,ready_duration=.1,speak_duration=.2,rest_duration=.2)
    path=Path(tmp)/'protocol.json';path.write_text(json.dumps(p));return path

def browser_serve(stopped,pause_first_speak=True):
    def serve(control,capture,port,html=None):
        assert html and ('正式収録' in html or '接続・保存テスト' in html)
        def browser():
            seen=set();paused=False;resume_at=0
            while not stopped.is_set():
                try:state=control.snapshot('b')
                except ValueError:return
                if time.monotonic()>=resume_at and not control.running:control.command('b','start',{})
                if state['needs_ack'] and state['id'] not in seen:
                    seen.add(state['id'])
                    control.command('b','ack',{'id':state['id'],'browser_ms':time.monotonic()*1000})
                    if pause_first_speak and state['phase']=='SPEAK' and not paused:
                        control.command('b','pause',{});paused=True;resume_at=time.monotonic()+.05
                time.sleep(.003)
        threading.Thread(target=browser,daemon=True).start()
        return SimpleNamespace(server_port=0,shutdown=stopped.set,server_close=lambda:None)
    return serve

def args(tmp,**kw):
    d=dict(device_id=Info().type(),output=Path(tmp)/'out',port=0,config=str(make_config(tmp)),condition='A',
           reattached=False,latency_offset=0.,subject='S1',session='S01',placement='P01',
           placement_notes='',photo='',reference_position='')
    d.update(kw);return SimpleNamespace(**d)

class FormalTests(unittest.TestCase):
    def run_formal(self,tmp,**kw):
        fake=SimpleNamespace(resolve_byprop=lambda *a,**k:[Info()],StreamInlet=PacedInlet,local_clock=time.monotonic)
        stopped=threading.Event()
        with patch.dict(sys.modules,pylsl=fake),patch.object(f.base,'serve',side_effect=browser_serve(stopped)):
            return f.run(args(tmp,**kw))
    def test_end_to_end_trial_files_and_evaluator_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=self.run_formal(tmp)
            m=json.loads((folder/'metadata.json').read_text())
            self.assertEqual(m['status'],'complete');self.assertTrue(m['evaluation_ready'])
            self.assertEqual(m['completed_trials'],10)
            statuses=[a['status'] for a in m['attempts']]
            self.assertEqual(statuses.count('discarded'),1);self.assertEqual(statuses.count('complete'),10)
            self.assertTrue(all('file' in a for a in m['attempts'] if a['status']=='complete'))
            self.assertFalse(any('file' in a for a in m['attempts'] if a['status']=='discarded'))
            import gzip,pandas as pd
            first=next(x for x in m['attempts'] if x['status']=='complete')
            trial=pd.read_csv(folder/first['file']);cont=pd.read_csv(folder/'signals.csv.gz')
            speak=trial[(trial.trial_phase=='SPEAK')&(trial.channel==1)]
            self.assertEqual(len(speak),200)
            self.assertTrue((speak.signal.to_numpy()==cont.A1.to_numpy()[speak.sample_index.to_numpy()]).all())
            self.assertTrue((speak.timestamp.to_numpy()==cont.local_timestamp.to_numpy()[speak.sample_index.to_numpy()]).all())
            import check_lsl_quality as q
            summary=q.analyse(folder);self.assertEqual(summary['samples'],len(cont));self.assertEqual(len(summary['channels']),4)
            meta,rows=evaluator.load_run(folder)
            self.assertEqual({x['block'] for x in rows},{'B01','B02'})
            self.assertEqual({x['label'] for x in rows},set('あいうえお')|{'REST'})
    def test_feature_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=self.run_formal(tmp)
            _,full=evaluator.load_run(folder)
            _,late=evaluator.load_run(folder,windows={'SPEAK':(.1,.2)})
            self.assertEqual(len(full),len(late))
            speak=lambda rows:[x for x in rows if not x['id'].endswith('/REST')]
            rest=lambda rows:[x for x in rows if x['id'].endswith('/REST')]
            self.assertFalse(np.allclose(speak(full)[0]['x'],speak(late)[0]['x']))
            self.assertTrue(np.allclose(rest(full)[0]['x'],rest(late)[0]['x']))
            # manual check of the first SPEAK trial: window = samples 100..199 of the 200 SPEAK samples
            import pandas as pd
            m=json.loads((folder/'metadata.json').read_text());a=next(x for x in m['attempts'] if x['status']=='complete')
            d=pd.read_csv(folder/a['file']);d=d[d.trial_phase=='SPEAK']
            x=d.pivot(index='sample_index',columns='channel',values='signal').sort_index().to_numpy()[100:200]
            expected=np.r_[np.sqrt(np.mean(x*x,axis=0)),np.mean(abs(x),axis=0),np.std(x,axis=0),np.mean(abs(np.diff(x,axis=0)),axis=0)]
            self.assertTrue(np.allclose(speak(late)[0]['x'],expected))
            for bad in [(0,0),(-.1,.1),(.1,.3),(float('nan'),.1),(.1,.1001)]:
                with self.assertRaises(ValueError):evaluator.load_run(folder,windows={'SPEAK':bad})
    def test_check_only_is_one_trial_and_not_evaluable(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=self.run_formal(tmp,check_only=True)
            meta=json.loads((folder/'metadata.json').read_text())
            self.assertEqual(meta['status'],'complete')
            self.assertEqual(meta['completed_trials'],1)
            self.assertEqual(meta['segmentation']['trials_written'],1)
            self.assertEqual(meta['purpose'],'hardware_check')
            self.assertFalse(meta['evaluation_ready'])
            with self.assertRaisesRegex(ValueError,'not approved'):
                evaluator.load_run(folder)
    def test_resegment_rejects_bad_latency_and_clears_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=self.run_formal(tmp)
            meta=f.resegment(folder,.5)
            self.assertEqual(meta['segmentation']['status'],'error');self.assertFalse(meta['evaluation_ready'])
            meta=f.resegment(folder,0.)
            self.assertEqual(meta['segmentation']['status'],'ok');self.assertTrue(meta['evaluation_ready'])
    def test_interrupted_run_is_not_evaluable(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake=SimpleNamespace(resolve_byprop=lambda *a,**k:[Info()],StreamInlet=PacedInlet,local_clock=time.monotonic)
            stopped=threading.Event();real=browser_serve(stopped,False)
            def serve(control,capture,port,html=None):
                server=real(control,capture,port,html)
                def stop_soon():
                    while capture.summary()['samples']<2500:time.sleep(.01)
                    control.command('b','stop',{})
                threading.Thread(target=stop_soon,daemon=True).start();return server
            with patch.dict(sys.modules,pylsl=fake),patch.object(f.base,'serve',side_effect=serve):
                folder=f.run(args(tmp))
            m=json.loads((folder/'metadata.json').read_text())
            self.assertEqual(m['status'],'interrupted');self.assertFalse(m['evaluation_ready'])
            with self.assertRaisesRegex(ValueError,'not approved'):evaluator.load_run(folder)
    def test_permutation_p_value(self):
        C=evaluator.CLASSES;y=[c for c in C for _ in range(5)]
        self.assertLess(evaluator.permutation_p(y,y),.01)
        rng=np.random.default_rng(3);noise=[C[i] for i in rng.integers(0,6,len(y))]
        self.assertGreater(evaluator.permutation_p(y,noise),.05)
    def test_argument_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            for kw in [dict(condition='B'),dict(subject='bad id'),dict(latency_offset=float('nan')),dict(latency_offset=2.)]:
                with self.assertRaises(ValueError):f.check_ids(args(tmp,**kw))

class TimelineTests(unittest.TestCase):
    def burst_signal(self, n=8000):
        import pandas as pd
        k=np.arange(n)
        raw=1000+(k//100)*.1+(k%100)*.000002
        correction=np.where(k<3050,10.,10.-.000006)
        return pd.DataFrame(dict(sample_index=k,sequence=k%16,lsl_timestamp=raw,
                                 clock_correction=correction,local_timestamp=raw+correction,
                                 A1=k%1024,A2=(k+1)%1024,A3=(k+2)%1024,A4=(k+3)%1024))

    def test_burst_timestamps_and_clock_update_preserve_waveform(self):
        import pandas as pd
        sig=self.burst_signal()
        with self.assertRaisesRegex(ValueError,'non-increasing'):
            f.segmentation_timeline(sig,1000,'strict')
        timeline,groups,details=f.segmentation_timeline(sig,1000,'linear')
        self.assertTrue(np.all(np.diff(timeline)>0))
        self.assertEqual(details['corrected_timestamp_reversals'],1)
        self.assertFalse(details['physical_latency_validated'])
        events=[]
        for phase,start,duration in [('READY',500,1),('SPEAK',1600,2),('REST',3700,2)]:
            ack=timeline[start]
            events.append(dict(phase=phase,ack_local=ack,phase_end_local=ack+duration+.03))
        meta=dict(sampling_rate=1000,timestamp_mode='linear',protocol=dict(ready_duration=1,speak_duration=2,rest_duration=2),
                  prefix='CHECK',subject_id='S',session_id='S',condition_id='A',placement_id='P',data_source='musclebit',
                  attempts=[dict(status='complete',event_start=0,event_end=3,trial_id='T0001',block_id='B01',target='あ',attempt=1)],events=events)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);path=folder/'signals.csv.gz';sig.to_csv(path,index=False,compression='gzip');original=path.read_bytes()
            self.assertEqual(f.segment(meta,folder),1)
            trial=pd.read_csv(folder/meta['attempts'][0]['file'])
            self.assertEqual(len(trial),5000*4)
            for ch in range(1,5):
                rows=trial[trial.channel==ch]
                self.assertTrue(np.array_equal(rows.signal,sig[f'A{ch}'].to_numpy()[rows.sample_index]))
                self.assertTrue(np.allclose(rows.timestamp,timeline[rows.sample_index],rtol=0,atol=1e-9))
            self.assertEqual(path.read_bytes(),original)

    def test_linear_rejects_loss_backwards_source_and_wrong_rate(self):
        sig=self.burst_signal()
        cases=[]
        bad=sig.copy();bad.loc[4000,'sequence']=7;cases.append(bad)
        bad=sig.copy();bad.loc[4000,'lsl_timestamp']=bad.loc[3999,'lsl_timestamp'];cases.append(bad)
        bad=sig.copy();bad['local_timestamp']=bad.local_timestamp*2;cases.append(bad)
        for bad in cases:
            with self.subTest(case=len(cases)),self.assertRaises(ValueError):
                f.segmentation_timeline(bad,1000,'linear')

    def test_linear_splits_gaps_and_refuses_crossing_trial(self):
        sig=self.burst_signal(12000)
        sig.loc[6000:,'lsl_timestamp']+=2
        sig.loc[6000:,'local_timestamp']+=2
        timeline,groups,details=f.segmentation_timeline(sig,1000,'linear')
        self.assertEqual(len(details['segments']),2)
        self.assertNotEqual(groups[5999],groups[6000])
        ack=timeline[4500]
        events=[dict(phase=p,ack_local=ack+i,phase_end_local=ack+i+2) for i,p in enumerate(['READY','SPEAK','REST'])]
        meta=dict(sampling_rate=1000,timestamp_mode='linear',protocol=dict(ready_duration=1,speak_duration=2,rest_duration=2),prefix='CHECK',
                  attempts=[dict(status='complete',event_start=0,event_end=3,trial_id='T0001')],events=events)
        with tempfile.TemporaryDirectory() as tmp:
            sig.to_csv(Path(tmp)/'signals.csv.gz',index=False,compression='gzip')
            with self.assertRaisesRegex(ValueError,'interruption'):
                f.segment(meta,tmp)

if __name__=='__main__':unittest.main()
