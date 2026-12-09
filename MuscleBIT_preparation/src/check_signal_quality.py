"""4-channel waveform and statistics. No guessed hardware ADC thresholds."""
import argparse,time
import numpy as np
from hiragana_common import ROOT,source

def statistics(x,adc_min=None,adc_max=None,near_zero=None,large=None):
    rows=[];rms=np.sqrt(np.mean(x*x,axis=0));median=np.median(rms)
    for ch in range(4):
        y=x[:,ch];warnings=[]
        if np.ptp(y)==0:warnings.append('一定値のまま')
        if np.all(y==0):warnings.append('全て0')
        if near_zero is not None and rms[ch]<near_zero:warnings.append('ほぼ0 (configured)')
        if large is not None and np.max(abs(y))>large:warnings.append('極端に大きい (configured)')
        if adc_min is not None and np.any(y<=adc_min) or adc_max is not None and np.any(y>=adc_max):warnings.append('ADC境界到達・飽和の可能性')
        if median>0 and (rms[ch]>10*median or rms[ch]<median/10):warnings.append('他chとのRMS差 >10倍 (heuristic)')
        rows.append(dict(channel=ch+1,RMS=float(rms[ch]),MAV=float(np.mean(abs(y))),maximum=float(y.max()),minimum=float(y.min()),SD=float(y.std()),warnings=warnings))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--demo',action='store_true');p.add_argument('--sampling-rate',type=int);p.add_argument('--seconds',type=float,default=5);p.add_argument('--live',action='store_true');p.add_argument('--output',default=None)
    for key in ['adc-min','adc-max','near-zero','large']:p.add_argument('--'+key,type=float)
    a=p.parse_args();a.output=a.output or str(ROOT/'results/my_hiragana'/('demo' if a.demo else 'musclebit')/'quality.png');rate=a.sampling_rate or (200 if a.demo else None);dev=source(a.demo,rate,42)
    if not np.isfinite(a.seconds) or a.seconds<=0:raise ValueError('seconds > 0 required')
    import matplotlib
    if not a.live:matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from pathlib import Path
    fig,axes=plt.subplots(4,1,figsize=(11,9));x=np.empty((0,4));total=0
    try:
        while total<round(rate*a.seconds):
            n=min(max(1,rate//5),round(rate*a.seconds)-total);chunk=np.asarray(dev.read(n,'REST'))
            if chunk.shape!=(n,4) or not np.isfinite(chunk).all():raise ValueError('Invalid source frame')
            x=np.concatenate([x,chunk])[-rate*5:];total+=n
            if a.live or total>=round(rate*a.seconds):
                stats=statistics(x,a.adc_min,a.adc_max,a.near_zero,a.large)
                for i,ax in enumerate(axes):
                    ax.clear();ax.plot(np.arange(len(x))/rate,x[:,i]);ax.set_title('ch%d  RMS %.4g | MAV %.4g | min %.4g | max %.4g | SD %.4g | warnings %d' % (i+1,stats[i]['RMS'],stats[i]['MAV'],stats[i]['minimum'],stats[i]['maximum'],stats[i]['SD'],len(stats[i]['warnings'])),fontsize=10)
                fig.suptitle('DEMO — arbitrary units' if a.demo else 'MuscleBIT — adapter units');fig.tight_layout()
                if a.live:plt.pause(.01)
            if a.live:time.sleep(n/rate)
        for s in stats:print(s)
        Path(a.output).parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output)
    finally:dev.close();plt.close(fig)
if __name__=='__main__':main()
