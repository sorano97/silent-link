import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from record_lsl import load_vocab, make_pilot_plan, pilot_html
from prepare_pilot import prepare
from analyze_pilot import analyze, cross_validate, extract, features, pilot_attempts


class OfflinePilotTests(unittest.TestCase):
    def test_random_plan_balanced_reproducible_and_exported(self):
        p = make_pilot_plan(10,'randomized',20261102)
        self.assertEqual(p,make_pilot_plan(10,'randomized',20261102))
        self.assertNotEqual(p,make_pilot_plan(10,'randomized',17))
        for i in range(10):
            round_ = p[i*5:(i+1)*5]
            self.assertEqual(sorted(r['target'] for r in round_), sorted('あいうえお'))
            self.assertEqual(sum(r['rest_example'] for r in round_),1)
        self.assertEqual([r['trial_index'] for r in p],list(range(1,51)))
        self.assertIn('ランダム',pilot_html(10,'randomized'))
        with tempfile.TemporaryDirectory() as tmp:
            out = prepare(Path(tmp)/'next')
            self.assertEqual(json.loads((out/'plan.json').read_text())['plan'],p)
            html = (out/'rehearsal.html').read_text()
            self.assertNotIn('fetch(',html)
            self.assertIn('収録・保存は行いません',html)
            with self.assertRaises(FileExistsError):prepare(out)

    def test_invalid_plan_before_connection(self):
        for args in [(1,'bad',42),(1,'fixed',True),(0,'fixed',42)]:
            with self.assertRaises(ValueError):make_pilot_plan(*args)

    def test_legacy_single_set_ids_are_conservative_and_do_not_edit_source(self):
        attempts = [dict(target=v,status='complete') for v in 'あいうえお']
        meta = dict(attempts=attempts,protocol={})
        result,legacy = pilot_attempts(meta)
        self.assertTrue(legacy)
        self.assertEqual([a['trial_index'] for a in result],list(range(1,6)))
        self.assertNotIn('trial_index',attempts[0])
        meta['protocol']['repetitions']=2
        with self.assertRaisesRegex(ValueError,'ambiguous'):pilot_attempts(meta)
        meta['protocol']['repetitions']=1
        meta['attempts']=attempts+attempts
        with self.assertRaisesRegex(ValueError,'unique'):pilot_attempts(meta)

    def test_invalid_waiting_segment_excluded_without_relaxing_rate_limit(self):
        # 2.2 s waiting at an invalid 970 Hz, then a gap, then a valid segment.
        raw = np.r_[100+np.arange(2200)/970, 104+np.arange(10000)/1000]
        n = len(raw)
        signal = 512 + np.round(10*np.sin(2*np.pi*80*np.arange(n)/1000))
        df = pd.DataFrame(dict(sample_index=np.arange(n), sequence=np.arange(n)%16,
                               lsl_timestamp=raw, local_timestamp=raw,
                               **{f'A{i}':signal for i in range(1,5)}))
        events, attempts = [], []
        for trial,start in [(1,106.),(2,100.1),(3,111.)]:
            first = len(events)
            for phase,offset,duration in [('READY',0,1),('SPEAK',1,2),('REST',3,2)]:
                events.append(dict(phase=phase,ack_local=start+offset,phase_end_local=start+offset+duration))
            attempts.append(dict(trial_index=trial,round_index=1,target='あ',status='complete',
                                 event_start=first,event_end=len(events)))
        meta = dict(data_source='musclebit',purpose='connection_and_cue_pilot',sampling_rate=1000,
                    events=events,attempts=attempts,evaluation_ready=False)
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run/'metadata.json').write_text(json.dumps(meta))
            df.to_csv(run/'signals.csv.gz',index=False,compression='gzip')
            before = (run/'metadata.json').read_bytes(),(run/'signals.csv.gz').read_bytes()
            rows, audit = extract(run)
            self.assertEqual([r['trial_index'] for r in rows],[1])
            self.assertEqual([r['trial_index'] for r in audit['rejected_trials']],[2,3])
            self.assertIn('1%',audit['excluded_timing_segments'][0]['reason'])
            self.assertEqual(rows[0]['source_windows']['SPEAK'],[5200,7200])
            self.assertEqual(before,((run/'metadata.json').read_bytes(),(run/'signals.csv.gz').read_bytes()))
            df.loc[2300,'sequence'] = 8
            df.to_csv(run/'signals.csv.gz',index=False,compression='gzip')
            with self.assertRaisesRegex(ValueError,'sequence'):extract(run)

    def test_grouped_validation_keeps_speak_rest_together(self):
        rng = np.random.default_rng(10)
        rows = []
        for group in range(1,5):
            for j,label in enumerate('あいうえお'):
                rows.append(dict(trial_index=(group-1)*5+j+1,round_index=group,target=label,
                                 SPEAK=(rng.normal(size=16)+j).tolist(),
                                 REST=rng.normal(size=16).tolist(),rest_example=j==0))
        result = cross_validate(rows,True)
        self.assertEqual(result['examples'],24)
        for fold in result['folds']:
            train = {s.split(':')[0] for s in fold['train_ids']}
            test = {s.split(':')[0] for s in fold['test_ids']}
            self.assertFalse(train & test)
            self.assertEqual(len(fold['test_ids']),6)
        z = np.zeros((2000,4))
        np.testing.assert_array_equal(features(z),np.zeros(16))
        with self.assertRaises(ValueError):features(np.full((20,4),np.nan))


class VocabPlanTests(unittest.TestCase):
    def test_default_plan_is_unchanged_for_vowels(self):
        targets, speak = load_vocab('vowels')
        self.assertEqual((targets, speak), (list('あいうえお'), 2))
        self.assertEqual(make_pilot_plan(10,'randomized',20261102),
                         make_pilot_plan(10,'randomized',20261102,targets))

    def test_stage_vocabularies_are_balanced_and_reproducible(self):
        for name, n, speak in [('cv_mks',15,2),('words10',10,3)]:
            targets, sec = load_vocab(name)
            self.assertEqual((len(targets), sec), (n, speak))
            plan = make_pilot_plan(4,'randomized',7,targets)
            self.assertEqual(plan, make_pilot_plan(4,'randomized',7,targets))
            self.assertEqual(len(plan), 4*n)
            for k in range(1,5):
                self.assertEqual(sorted(r['target'] for r in plan if r['round_index']==k), sorted(targets))
            self.assertEqual(sum(r['rest_example'] for r in plan), 4)
            self.assertIn('全%d試行' % (4*n), pilot_html(4,'randomized',targets))

    def test_unknown_vocab_rejected(self):
        with self.assertRaises(ValueError):load_vocab('nope')
        with self.assertRaises(ValueError):load_vocab('_note')

    def test_gojuon_run_contains_each_modern_kana_once(self):
        expected = set('あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん')
        targets, speak = load_vocab('gojuon')
        plan = make_pilot_plan(1, 'randomized', 20261127, targets)
        self.assertEqual(speak, 2)
        self.assertEqual(len(plan), 46)
        self.assertEqual({trial['target'] for trial in plan}, expected)
        self.assertIn('全46試行', pilot_html(1, 'randomized', targets))


class GeneralVocabAnalysisTests(unittest.TestCase):
    WORDS = ['はい','みず','けす']

    def make_run(self, root, speak=3, drop_protocol=False):
        rng = np.random.default_rng(3)
        rounds, per = 3, len(self.WORDS)
        n = 1000*(6+speak)*rounds*per//1  # generous signal length
        n = 20000 + rounds*per*(3+speak)*1000
        raw = 100 + np.arange(n)/1000
        sig = np.round(512 + 20*rng.normal(size=(n,4))).clip(0,1023)
        events, attempts, t = [], [], 101.
        for rd in range(1, rounds+1):
            for j, w in enumerate(self.WORDS):
                first = len(events)
                a = 0.5 + self.WORDS.index(w)  # class-dependent amplitude
                for phase, dur in [('READY',1),('SPEAK',speak),('REST',2)]:
                    if phase == 'SPEAK':
                        i0, i1 = int((t-100)*1000), int((t+dur-100)*1000)
                        sig[i0:i1] = np.round(512 + 20*a*rng.normal(size=(i1-i0,4))).clip(0,1023)
                    events.append(dict(phase=phase, ack_local=t, phase_end_local=t+dur)); t += dur
                attempts.append(dict(trial_index=(rd-1)*per+j+1, round_index=rd, target=w, rest_example=j==0,
                                     status='complete', event_start=first, event_end=len(events)))
        df = pd.DataFrame(dict(sample_index=np.arange(n), sequence=np.arange(n)%16, lsl_timestamp=raw,
                               local_timestamp=raw, **{f'A{i}':sig[:,i-1] for i in range(1,5)}))
        meta = dict(data_source='musclebit', purpose='connection_and_cue_pilot', sampling_rate=1000,
                    events=events, attempts=attempts, evaluation_ready=False)
        if not drop_protocol:
            meta['protocol'] = dict(vocab='test', targets=self.WORDS, ready=1, speak=speak, rest=2, repetitions=rounds)
        root = Path(root);root.mkdir(exist_ok=True)
        (root/'metadata.json').write_text(json.dumps(meta))
        df.to_csv(root/'signals.csv.gz', index=False, compression='gzip')
        return root

    def test_extract_uses_vocab_and_speak_length(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows, audit = extract(self.make_run(Path(tmp)/'run'))
            self.assertEqual((audit['targets'], audit['speak_seconds']), (self.WORDS, 3))
            self.assertEqual(len(rows), 9)
            a, b = rows[0]['source_windows']['SPEAK']
            self.assertEqual(b-a, 3000)
            c, d = rows[0]['source_windows']['REST']
            self.assertEqual(d-c, 2000)
            self.assertEqual([r['rest_example'] for r in rows[:4]], [True, False, False, True])

    def test_analyze_non_vowel_vocab_uses_generic_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self.make_run(Path(tmp)/'run')
            res = analyze(run, Path(tmp)/'out')
            self.assertNotIn('five_vowels', res)
            self.assertEqual(res['targets_only']['labels'], self.WORDS)
            self.assertEqual(res['targets_and_rest']['labels'], self.WORDS+['REST'])
            self.assertEqual(res['targets_only']['examples'], 9)

    def test_target_outside_protocol_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = self.make_run(Path(tmp)/'run')
            meta = json.loads((run/'metadata.json').read_text())
            meta['protocol']['targets'] = ['はい','みず']
            (run/'metadata.json').write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError,'vocabulary'):extract(run)

    def test_old_run_without_protocol_defaults_to_vowel_labels(self):
        from analyze_pilot import run_protocol
        self.assertEqual(run_protocol({}), (list('あいうえお'), 2))
        self.assertEqual(run_protocol({'protocol':{'repetitions':1}}), (list('あいうえお'), 2))


if __name__ == '__main__':unittest.main()
