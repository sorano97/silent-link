"""Independent acquisition format. No dependencies on public-data experiments."""
import glob, json, os, random
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
VERSION = '1.0.0'

def atomic_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)

def protocol(path=None):
    p = json.loads(Path(path or ROOT/'config/hiragana_protocol.json').read_text())
    if p['targets'] != list('あいうえお') or p['calibration_shots'] != [0,2,5]:
        raise ValueError('Initial protocol targets and shots are fixed')
    for k in ['blocks','trials_per_class_per_block']:
        if not isinstance(p[k], int) or p[k] < 1: raise ValueError(k)
    for k in ['ready_duration','speak_duration','rest_duration']:
        if not np.isfinite(p[k]) or p[k] <= 0: raise ValueError(k)
    return p

def make_plan(p):
    rng = random.Random(p['random_seed']); rows = []
    for b in range(1,p['blocks']+1):
        for r in range(p['trials_per_class_per_block']):
            labels = p['targets'].copy(); rng.shuffle(labels)
            for j,t in enumerate(labels):
                rows.append(dict(block_id=f'B{b:02}', trial_id=f'T{len(rows)+1:04}', target=t, rest_example=j==0))
    return rows

class SignalSource:
    """read(n, phase) -> finite (n,4) samples, in order. Adapter must verify
    rate/units, bounded read timeout, continuity and device timestamps before use.
    Current timestamp field is a nominal host-origin sample clock, not device time.
    """
    def read(self,n,phase): raise NotImplementedError
    def close(self): pass

class DemoSignalSource(SignalSource):
    def __init__(self, rate, seed): self.rate=rate; self.rng=np.random.default_rng(seed)
    def read(self,n,phase):
        # Target-independent synthetic noise: not a recognition benchmark.
        return self.rng.normal(0,1,(n,4))

def find_musclebit_port():
    """Locate the OS-assigned serial port for a paired BITalino (classic
    Bluetooth SPP). Set MUSCLEBIT_PORT to override auto-detection."""
    override = os.environ.get('MUSCLEBIT_PORT')
    if override:
        return override
    candidates = sorted(glob.glob('/dev/tty.BITalino*') + glob.glob('/dev/cu.BITalino*') + glob.glob('/dev/ttyUSB*'))
    if not candidates:
        raise RuntimeError(
            'MuscleBITのシリアルポートが見つかりません。電源を入れ、macOSのBluetooth設定でBITalinoに'
            '「接続」してから再実行してください（環境変数 MUSCLEBIT_PORT で明示指定も可能）。'
        )
    return candidates[0]

class MuscleBITSignalSource(SignalSource):
    """Connects to a real BITalino MuscleBIT over its OS-assigned serial port
    (classic Bluetooth SPP; confirmed to work without PyBluez on macOS -- see
    requirements.txt for the install note). analogChannels=[0,1,2,3] selects
    A1-A4, the 4 EMG sensor inputs per the MuscleBIT datasheet. Values
    returned are raw 10-bit ADC counts (0-1023): the EMG transfer function
    (VCC/gain) has not been confirmed from vendor docs, so no voltage
    conversion is applied. Device timestamps remain unconfirmed (see
    SignalSource docstring); only sample continuity is verified here.
    """
    def __init__(self,rate,seed=None):
        try:
            import bitalino
        except ImportError as e:
            raise RuntimeError(
                'bitalinoパッケージが未インストールです。`pip install --no-deps bitalino` を実行後、'
                '`pip install pyserial` も実行してください（PyBluez-bitalinoはmacOSでは不要かつビルド不可）。'
            ) from e
        port = find_musclebit_port()
        self.device = bitalino.BITalino(port, timeout=5)
        self.device.start(int(rate), [0, 1, 2, 3])
        self._last_seq = None

    def read(self,n,phase):
        frames = self.device.read(n)
        seq = frames[:, 0]
        gap = np.any(np.diff(seq) % 16 != 1)
        if self._last_seq is not None:
            gap = gap or (int(seq[0]) - self._last_seq) % 16 != 1
        if gap:
            raise RuntimeError(f'MuscleBIT: サンプル欠落を検出しました (phase={phase})。実測を中止し原因を確認してください。')
        self._last_seq = int(seq[-1])
        return frames[:, 5:9].astype(np.float64)

    def close(self):
        try:
            self.device.stop()
        finally:
            self.device.close()

def source(demo, rate, seed):
    if rate is None or not np.isfinite(rate) or rate <= 0 or int(rate)!=rate:
        raise ValueError('Confirmed integer --sampling-rate required for hardware')
    return (DemoSignalSource if demo else MuscleBITSignalSource)(int(rate),seed)
