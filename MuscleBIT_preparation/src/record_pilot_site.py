"""Keep the pilot UI alive independently of LSL capture sessions.

Every lost stream closes its own run. Reconnection starts a fresh WAITING run;
only a new user Start command can begin its cue sequence. Signals are never
stitched across lost streams. The existing recorder handles file/error cleanup.
"""
import secrets
import threading
import time
from types import SimpleNamespace

import record_lsl as recorder


class PilotSite:
    def __init__(self):
        self.token=secrets.token_urlsafe(24)
        self.lock=threading.RLock()
        self.control=self.capture=self.folder=self.server=None
        self.epoch=0
        self.owner=None
        self.last_poll=time.monotonic()
        self.error=None
        self.finished=False
        self.closed=threading.Event()
        self.ready=threading.Event()

    def start(self,port,repetitions,order='fixed',targets=None):
        self.server=recorder.serve(self,self,port,html=recorder.pilot_html(repetitions,order,targets))
        return f'http://127.0.0.1:{self.server.server_port}/?token={self.token}'

    def attach(self,control,capture,port,html=None,folder=None):
        with self.lock:
            if self.closed.is_set():raise RuntimeError('site closed')
            self.epoch+=1
            control.token=self.token
            self.control,self.capture,self.folder=control,capture,folder
            self.error=None
            self.ready.set()
            if self.owner is not None:control.snapshot(self.owner)
        return SimpleNamespace(server_port=self.server.server_port,
                               shutdown=lambda:None,server_close=lambda:None)

    def detach(self,error):
        with self.lock:
            self.epoch+=1
            self.control=self.capture=None
            self.error=error
            self.ready.clear()

    def _claim(self,client):
        if not client:raise ValueError('client required')
        active=self.control is not None and self.control.running and not self.finished
        if self.owner not in (None,client) and (active or time.monotonic()-self.last_poll<2):
            raise ValueError('別の画面が接続中です')
        self.owner=client
        self.last_poll=time.monotonic()

    def snapshot(self,client):
        with self.lock:
            self._claim(client)
            if self.closed.is_set() and self.control is None:
                return dict(id=f'{self.epoch}:stopped',target='終了',phase='停止しました',
                            message='収録を停止しました。OpenSignalsの記録も停止して保存してください。',
                            needs_ack=False,connection_ready=False)
            if self.control is None or self.capture.error:
                return dict(id=f'{self.epoch}:waiting',target='接続待ち',phase='センサ配信を待っています',
                            message='OpenSignalsは記録したままにしてください。受信できると開始ボタンが有効になります。',
                            needs_ack=False,connection_ready=False)
            state=self.control.snapshot(client)
            if state['target']=='終了' and not self.finished:
                state.update(id='saving',target='保存中',phase='収録データを保存しています',needs_ack=False)
            state['id']=f"{self.epoch}:{state['id']}"
            state['connection_ready']=not self.finished
            return state

    def summary(self):
        with self.lock:
            return self.capture.summary() if self.capture is not None else dict(samples=0)

    def command(self,client,action,payload):
        with self.lock:
            if client!=self.owner:raise ValueError('画面の所有者が異なります')
            if action=='stop' and self.control is None:
                self.finished=True
                self.closed.set()
                return
            if self.control is None or self.capture.error:
                raise ValueError('センサ配信を待っています')
            if self.finished:raise ValueError('収録は終了しています')
            if action=='ack':
                prefix=f'{self.epoch}:'
                cue_id=payload.get('id')
                if not isinstance(cue_id,str) or not cue_id.startswith(prefix):
                    raise ValueError('前の接続の表示確認です')
                payload=dict(payload,id=int(cue_id[len(prefix):]))
            self.control.command(client,action,payload)

    def worker(self,args,record=None,retry_seconds=1):
        record=record or recorder.run
        while not self.closed.is_set():
            try:
                record(args,server_factory=self.attach)
                with self.lock:
                    self.finished=True
                    if self.control is not None:
                        with self.control.lock:self.control.running=False
                return
            except Exception as exc:
                print(f'LSL run ended; waiting for a fresh connection: {exc}',flush=True)
                self.detach(str(exc))
                if self.closed.wait(retry_seconds):return

    def close(self):
        self.closed.set()
        with self.lock:
            if self.control is not None:
                with self.control.lock:
                    self.control.stopped=True
                    self.control.running=False
                    self.control.generation+=1
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()


def run(args):
    if args.probe_seconds is not None:
        raise ValueError('--persistent-ui is for cue recording, not --probe-seconds')
    if type(args.repetitions) is not int or not 1<=args.repetitions<=100:
        raise ValueError('repetitions must be an integer in [1,100]')
    order = getattr(args, 'order', 'fixed')
    targets, _ = recorder.load_vocab(getattr(args, 'vocab', 'vowels'))
    recorder.make_pilot_plan(args.repetitions, order, getattr(args, 'seed', 42), targets)
    site=PilotSite()
    url=site.start(args.port,args.repetitions,order,targets)
    print('収録画面（接続待ちでも開けます）: '+url,flush=True)
    worker=threading.Thread(target=site.worker,args=(args,),daemon=True)
    worker.start()
    try:
        while not site.closed.wait(.5):pass
    except KeyboardInterrupt:
        pass
    finally:
        site.close()
        worker.join(timeout=8)
