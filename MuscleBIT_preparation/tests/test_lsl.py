import csv
import gzip
import io
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import record_lsl as r

class Info:
    def name(self):return 'OpenSignals'
    def type(self):return '02:00:00:00:00:01'
    def channel_count(self):return 5
    def nominal_srate(self):return 1000
    def as_xml(self):
        return '<info><desc><channels>'+''.join('<channel><label>'+v+'</label></channel>' for v in r.LABELS)+'</channels></desc></info>'

class Inlet:
    def __init__(self,*a,**k):self.n=0;self.closed=False
    def info(self,timeout):return Info()
    def open_stream(self,timeout):pass
    def time_correction(self,timeout):return 0.
    def close_stream(self):self.closed=True
    def pull_chunk(self,timeout,max_samples):
        time.sleep(.025)
        end=time.monotonic()
        seq=(np.arange(25)+self.n)%16;self.n+=25
        return np.column_stack([seq,np.ones((25,4))*512]).tolist(),(end-np.arange(24,-1,-1)*.001).tolist()

class Tests(unittest.TestCase):
    def capture(self):return r.Capture(None,time.monotonic,Path('/tmp'),0)
    def push(self,c,seq,ts,values=None):
        a=np.column_stack([seq,np.ones((len(seq),4))*512 if values is None else values])
        c.accept(a,ts,ts[-1],csv.writer(io.StringIO()))
    def test_schema_rejects_six_channels_and_wrong_device(self):
        self.assertEqual(r.validate_info(Info(),Info().type()),r.LABELS)
        with self.assertRaises(ValueError):r.validate_info(Info(),'wrong')
        with patch.object(Info,'channel_count',return_value=7):
            with self.assertRaises(ValueError):r.validate_info(Info(),Info().type())
        with patch.object(Info,'as_xml',return_value=Info().as_xml().replace('RAW0','EMG0')):
            with self.assertRaises(ValueError):r.validate_info(Info(),Info().type())
    def test_wrap_and_cross_chunk_loss(self):
        c=self.capture();self.push(c,[14,15,0],[1,1.001,1.002]);self.push(c,[1,2],[1.003,1.004])
        self.assertEqual(c.count,5)
        with self.assertRaisesRegex(ValueError,'不連続'):self.push(c,[4],[1.005])
        self.assertEqual(c.count,5)
    def test_bad_timestamps_and_nonraw(self):
        for seq,ts,values in [([0,1],[1,1],None),([0],[1],[[float('nan')]*4]),([0],[1],[[1024]*4]),([0],[1],[[1.2]*4])]:
            with self.assertRaises(ValueError):self.push(self.capture(),seq,ts,values)
    def test_waiting_does_not_stop_receiver_and_file_closes(self):
        with tempfile.TemporaryDirectory() as tmp:
            inlet=Inlet();c=r.Capture(inlet,time.monotonic,tmp,0);c.start()
            time.sleep(.12);first=c.summary()['samples'];time.sleep(.12);c.close()
            self.assertGreater(first,0);self.assertGreater(c.count,first);self.assertTrue(inlet.closed)
            with gzip.open(Path(tmp)/'signals.csv.gz','rt') as f:rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),c.count)
    def test_owner_stale_ack_and_pause(self):
        now=[10.];c=r.CueControl(lambda:now[0]);c.snapshot('one')
        with self.assertRaises(ValueError):c.snapshot('two')
        c.command('one','start',{});ev=c.publish('あ','READY',True)
        c.command('one','ack',{'id':ev['id']-1,'browser_ms':1});self.assertIsNone(c.ack)
        c.command('one','ack',{'id':ev['id'],'browser_ms':1});self.assertIsNotNone(c.ack)
        now[0]+=1.1;self.assertTrue(c.interrupted(0));self.assertFalse(c.running)
    def test_cue_delayed_ack_fails(self):
        c=r.CueControl(time.monotonic);c.snapshot('one');c.running=True
        events=[]
        def save():
            if c.ack is None:c.ack={'ack_local':events[-1]['published_local']+.3,'browser_ms':1}
        with self.assertRaisesRegex(RuntimeError,'250 ms'):
            r.cue(c,SimpleNamespace(check=lambda:None),'あ','SPEAK',2,0,events,save)
    def test_probe_end_to_end_and_no_eval_flag(self):
        fake=SimpleNamespace(resolve_byprop=lambda *a,**k:[Info()],StreamInlet=Inlet,local_clock=time.monotonic)
        with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,pylsl=fake):
            folder=r.run(SimpleNamespace(probe_seconds=.1,device_id=Info().type(),output=tmp,port=0))
            m=json.loads((folder/'metadata.json').read_text())
            self.assertEqual(m['status'],'probe_complete');self.assertFalse(m['evaluation_ready'])
            self.assertGreaterEqual(m['reception']['samples'],1000)
    def test_disconnect_preserves_error_and_readable_file(self):
        class Broken(Inlet):
            def pull_chunk(self,**kwargs):raise RuntimeError('disconnected')
        fake=SimpleNamespace(resolve_byprop=lambda *a,**k:[Info()],StreamInlet=Broken,local_clock=time.monotonic)
        with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,pylsl=fake):
            with self.assertRaisesRegex(RuntimeError,'disconnected'):
                r.run(SimpleNamespace(probe_seconds=.1,device_id=Info().type(),output=tmp,port=0))
            m=json.loads(next(Path(tmp).glob('*/metadata.json')).read_text())
            self.assertEqual(m['status'],'error')
            with gzip.open(next(Path(tmp).glob('*/signals.csv.gz')),'rt') as f:self.assertIn('sample_index',f.read())

    def test_pilot_rejected_by_evaluator(self):
        import eval_my_hiragana as evaluator
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp,'metadata.json').write_text(json.dumps({'data_source':'musclebit','evaluation_ready':False}))
            with self.assertRaisesRegex(ValueError,'not approved'):evaluator.load_run(tmp)

    def cue_cycle(self,repetitions=1,order='fixed',seed=42):
        import threading
        fake=SimpleNamespace(resolve_byprop=lambda *a,**k:[Info()],StreamInlet=Inlet,local_clock=time.monotonic)
        stopped=threading.Event()
        def serve(control,capture,port,html=None):
            def browser():
                seen=set();paused=False;resume_at=0
                while not stopped.is_set():
                    state=control.snapshot('test-browser')
                    if time.monotonic()>=resume_at and not control.running:
                        control.command('test-browser','start',{})
                    if state['needs_ack'] and state['id'] not in seen:
                        seen.add(state['id'])
                        control.command('test-browser','ack',{'id':state['id'],'browser_ms':time.monotonic()*1000})
                        if state['phase']=='SPEAK' and not paused:
                            control.command('test-browser','pause',{});paused=True;resume_at=time.monotonic()+.08
                    time.sleep(.005)
            threading.Thread(target=browser,daemon=True).start()
            return SimpleNamespace(server_port=0,shutdown=stopped.set,server_close=lambda:None)
        original=r.cue
        def short(control,capture,target,phase,duration,*args):
            return original(control,capture,target,phase,.04,*args)
        with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,pylsl=fake),patch.object(r,'serve',side_effect=serve),patch.object(r,'cue',side_effect=short):
            folder=r.run(SimpleNamespace(probe_seconds=None,device_id=Info().type(),output=tmp,port=0,repetitions=repetitions,order=order,seed=seed))
            m=json.loads((folder/'metadata.json').read_text())
            self.assertEqual(m['status'],'pilot_complete')
            self.assertEqual([a['status'] for a in m['attempts']],['discarded']+['complete']*(5*repetitions))
            completed=[e for e in m['events'] if 'phase_end_local' in e]
            self.assertGreaterEqual(len(completed),15*repetitions)
            self.assertTrue(all(e['phase_end_local']>e['ack_local']>=e['published_local'] for e in completed))
            return m

    def test_full_cue_cycle_pause_and_retry(self):
        self.cue_cycle()

    def test_ten_sets_preserve_progress_and_retry_identity(self):
        m=self.cue_cycle(10)
        done=[a for a in m['attempts'] if a['status']=='complete']
        self.assertEqual([a['target'] for a in done],list('あいうえお')*10)
        self.assertEqual([a['round_index'] for a in done],[i for i in range(1,11) for _ in range(5)])
        self.assertEqual([a['trial_index'] for a in done],list(range(1,51)))
        self.assertEqual(m['completed_trials'],50)
        self.assertFalse(m['evaluation_ready'])
        self.assertEqual(m['attempts'][0]['trial_index'],m['attempts'][1]['trial_index'])

    def test_invalid_repetitions_rejected_before_hardware(self):
        for value in [0,101,1.5,True]:
            with self.subTest(repetitions=value),self.assertRaisesRegex(ValueError,'repetitions'):
                r.run(SimpleNamespace(probe_seconds=None,repetitions=value))

    def test_randomized_run_saves_plan_and_retries_same_trial(self):
        m=self.cue_cycle(2,'randomized',20261102)
        self.assertEqual(m['plan'],r.make_pilot_plan(2,'randomized',20261102))
        self.assertEqual(m['random_seed'],20261102)
        self.assertEqual(m['presentation_order'],'randomized')
        for key in ('trial_index','target','rest_example'):
            self.assertEqual(m['attempts'][0][key],m['attempts'][1][key])
        done=[a for a in m['attempts'] if a['status']=='complete']
        self.assertEqual([a['target'] for a in done],[t['target'] for t in m['plan']])

if __name__=='__main__':unittest.main()
