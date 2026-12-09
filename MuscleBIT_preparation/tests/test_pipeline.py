import sys,tempfile,unittest,json
from pathlib import Path
from unittest.mock import patch
from collections import Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import hiragana_common as common
import record_hiragana as recorder
import eval_my_hiragana as evaluator
from check_signal_quality import statistics

class PipelineTests(unittest.TestCase):
    def test_plan_balance_and_reproducibility(self):
        p=common.protocol();plan=common.make_plan(p)
        self.assertEqual(plan,common.make_plan(p));self.assertEqual(len(plan),100)
        for b in ['B01','B02','B03','B04']:
            rows=[r for r in plan if r['block_id']==b]
            self.assertEqual(Counter(r['target'] for r in rows),dict.fromkeys(list('あいうえお'),5))
            self.assertEqual(sum(r['rest_example'] for r in rows),5)
        p['random_seed']+=1;self.assertNotEqual(plan,common.make_plan(p))
    def test_hardware_does_not_fall_back(self):
        with self.assertRaises(ValueError):common.source(False,None,1)
        with patch.object(common,'find_musclebit_port',side_effect=RuntimeError('No port')):
            with self.assertRaises(RuntimeError):common.source(False,200,1)
    def test_quality_no_guessed_adc(self):
        x=np.ones((100,4))*1023
        self.assertEqual(statistics(x)[0]['warnings'],['一定値のまま'])
        self.assertTrue(any('飽和' in s for s in statistics(x,adc_max=1023)[0]['warnings']))
        self.assertIn('全て0',statistics(np.zeros((100,4)))[0]['warnings'])
    def recording_control_case(self,retry):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=common.protocol();p.update(blocks=1,trials_per_class_per_block=1)
            cfg=root/'p.json';common.atomic_json(cfg,p)
            a=recorder.parser().parse_args(['--demo','--headless','--speed','100000','--sampling-rate','10','--config',str(cfg),'--output',str(root/'raw')]);c=recorder.Control(5,True)
            class ControlledSource(common.DemoSignalSource):
                def __init__(self):super().__init__(10,42);self.calls=0
                def read(self,n,phase):
                    self.calls+=1
                    if retry and self.calls==3:c.retry.set()
                    if not retry and self.calls==52:c.stop.set()
                    return super().read(n,phase)
            with patch.object(recorder,'source',return_value=ControlledSource()),patch.object(recorder,'ROOT',root):folder=recorder.record(a,c)
            with self.assertRaises(ValueError):evaluator.load_run(folder)
            m,rows=evaluator.load_run(folder,True)
            if retry:
                self.assertEqual(m['completed_trials'],5);self.assertEqual(len(m['attempts']),6)
                self.assertEqual(m['attempts'][0]['status'],'discarded');self.assertEqual(len(rows),6)
            else:
                self.assertEqual(m['completed_trials'],1);self.assertEqual(m['status'],'interrupted')
                self.assertEqual([x['status'] for x in m['attempts']],['complete','discarded'])
                self.assertEqual(len(list(folder.glob('*.csv.gz'))),2);self.assertEqual(len(rows),2)
    def test_interruption_commits(self):self.recording_control_case(False)
    def test_retry_excluded(self):self.recording_control_case(True)
    @staticmethod
    def fixture(run,condition='A',date='2026-09-01'):
        rng=np.random.default_rng(7);rows=[]
        for b in range(1,5):
            for label in evaluator.CLASSES:
                for k in range(5):
                    tid=f'{run}/{b}/{label}/{k}';rows.append(dict(id=tid,trial=tid,block=f'B{b:02}',label=label,x=rng.normal(size=16)))
        return dict(condition_id=condition,subject_id='SELF',data_source='demo',placement_id=run,recording_date=date,reattached=condition!='A',sampling_rate=200,protocol_version='v1',session_id=run,completed_trials=100),rows
    def test_leakage_rejected(self):
        _,rows=self.fixture('A')
        with self.assertRaises(ValueError):evaluator.fit_predict(rows,rows)
    def test_fixed_calibration_tests_for_B_and_C(self):
        for condition,date in [('B','2026-09-01'),('C','2026-09-02')]:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);a=type('Args',(),dict(input='target',baseline='baseline',demo=True))()
                with patch.object(evaluator,'ROOT',root),patch.object(evaluator,'load_run',side_effect=[self.fixture(condition,condition,date),self.fixture('A')]):out,_=evaluator.evaluate(a)
                splits=[json.loads((out/f'{condition}_{n}shot_split.json').read_text()) for n in [0,2,5]]
                self.assertEqual(splits[0]['test'],splits[1]['test']);self.assertEqual(splits[1]['test'],splits[2]['test'])
                self.assertEqual([len(s['train']) for s in splits],[120,132,150])
                for s in splits:self.assertFalse(set(s['train'])&set(s['test']))
    def test_learning_curve_missing_twenty(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);a=type('Args',(),dict(input='target',baseline=None,demo=True))()
            with patch.object(evaluator,'ROOT',root),patch.object(evaluator,'load_run',return_value=self.fixture('A')):out,report=evaluator.evaluate(a)
            import pandas as pd
            self.assertEqual(pd.read_csv(out/'learning_curve.csv').status.tolist(),['ok','ok','ok','insufficient_independent_training_trials'])
            self.assertTrue((report/'report.md').exists())
if __name__=='__main__':unittest.main()
