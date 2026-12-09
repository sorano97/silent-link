import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import record_lsl as recorder
from record_pilot_site import PilotSite


class SiteTests(unittest.TestCase):
    def site(self):
        site=PilotSite()
        site.server=SimpleNamespace(server_port=1234)
        return site

    def attach(self,site):
        control=recorder.CueControl(time.monotonic)
        capture=SimpleNamespace(error=None,summary=lambda:dict(samples=1500))
        site.attach(control,capture,0)
        return control,capture

    def test_waiting_start_rejection_and_session_ack_isolation(self):
        site=self.site()
        self.assertFalse(site.snapshot('browser')['connection_ready'])
        with self.assertRaises(ValueError):site.command('browser','start',{})
        token=site.token
        first,_=self.attach(site)
        site.snapshot('browser')
        site.command('browser','start',{})
        self.assertTrue(first.running)
        first.publish('あ','READY',True)
        old_id=site.snapshot('browser')['id']
        site.command('browser','ack',dict(id=old_id,browser_ms=1))
        self.assertIsNotNone(first.ack)
        site.detach('lost stream')
        second,_=self.attach(site)
        self.assertEqual(token,site.token)
        self.assertFalse(second.running)
        second.publish('あ','READY',True)
        new_id=site.snapshot('browser')['id']
        self.assertNotEqual(old_id,new_id)
        with self.assertRaises(ValueError):site.command('browser','ack',dict(id=old_id,browser_ms=1))
        self.assertIsNone(second.ack)
        site.command('browser','ack',dict(id=new_id,browser_ms=1))
        self.assertIsNotNone(second.ack)

    def test_lost_capture_disables_start_without_closing_page(self):
        site=self.site();control,capture=self.attach(site)
        site.snapshot('browser');capture.error='lost stream'
        self.assertFalse(site.snapshot('browser')['connection_ready'])
        self.assertEqual(site.snapshot('browser')['target'],'接続待ち')
        with self.assertRaises(ValueError):site.command('browser','start',{})
        self.assertEqual(site.summary()['samples'],1500)

    def test_stop_works_while_waiting_and_end_waits_for_file_close(self):
        site=self.site();site.snapshot('browser')
        site.command('browser','stop',{})
        self.assertTrue(site.closed.is_set())
        self.assertEqual(site.snapshot('browser')['target'],'終了')
        site=self.site();control,_=self.attach(site)
        control.publish('終了','saved')
        self.assertEqual(site.snapshot('browser')['target'],'保存中')
        site.finished=True
        self.assertEqual(site.snapshot('browser')['target'],'終了')

    def test_worker_retries_new_run_but_does_not_start_it(self):
        site=self.site();calls=[]
        def record(args,server_factory):
            control=recorder.CueControl(time.monotonic)
            capture=SimpleNamespace(error=None,summary=lambda:dict(samples=1000))
            server_factory(control,capture,0,folder=Path(f'run-{len(calls)}'))
            calls.append(control)
            if len(calls)==1:raise RuntimeError('lost stream')
            control.publish('終了','saved')
        thread=threading.Thread(target=site.worker,args=(None,record,.001))
        thread.start();thread.join(timeout=2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(calls),2)
        self.assertFalse(calls[1].running)
        self.assertEqual(site.folder,Path('run-1'))
        self.assertTrue(site.finished)
        self.assertEqual(site.snapshot('browser')['target'],'終了')


if __name__=='__main__':unittest.main()
