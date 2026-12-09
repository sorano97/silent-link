"""Trial features, held-out blocks and strictly separate fixed-shot calibration."""
import argparse, json
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,recall_score,confusion_matrix
from hiragana_common import ROOT, atomic_json
CLASSES=list('あいうえお')+['REST'];DISPLAY=['a','i','u','e','o','REST']

def window_slice(window,duration,rate,phase):
    """Sample slice of a phase for a (start,end) window in seconds from the phase start; None = whole phase."""
    if window is None:return slice(0,round(duration*rate))
    start,end=window
    if not (np.isfinite(start) and np.isfinite(end)) or not 0<=start<end<=duration+1e-9:
        raise ValueError(f'{phase} window must satisfy 0 <= start < end <= {duration}')
    lo,hi=round(start*rate),min(round(end*rate),round(duration*rate))
    if hi-lo<2:raise ValueError(f'{phase} window needs at least 2 samples')
    return slice(lo,hi)

def load_run(path, allow_demo=False, windows=None):
    path=Path(path);m=json.loads((path/'metadata.json').read_text())
    if m['data_source']!='musclebit' and not (allow_demo and m['data_source']=='demo'):raise ValueError('Demo excluded; use --demo explicitly')
    if m.get('evaluation_ready') is False:
        raise ValueError('Timing/placement pilot is not approved for classification evaluation')
    windows=windows or {};records=[];seen=set()
    for a in m['attempts']:
        if a['status']!='complete':continue
        if a['trial_id'] in seen:raise ValueError('Duplicate completed trial')
        seen.add(a['trial_id']);df=pd.read_csv(path/a['file'])
        for field in ['subject_id','session_id','condition_id','placement_id','data_source','sampling_rate']:
            if set(df[field].astype(str))!={str(m[field])}:raise ValueError('Metadata mismatch: '+field)
        if set(df['trial_id'])!={a['trial_id']} or set(df['block_id'])!={a['block_id']} or set(df['target'])!={a['target']}:raise ValueError('Trial identity mismatch')
        for phase,label in [('SPEAK',a['target'])]+([('REST','REST')] if a['rest_example'] else []):
            d=df[df.trial_phase==phase]
            if set(d.channel)!={1,2,3,4}:raise ValueError('Invalid channel IDs')
            indices=np.sort(d.sample_index.unique())
            if len(indices)<2 or not np.all(np.diff(indices)==1):raise ValueError('Sample index gaps')
            x=d.pivot(index='sample_index',columns='channel',values='signal').sort_index().to_numpy()
            expected=round(m['protocol']['speak_duration' if phase=='SPEAK' else 'rest_duration']*m['sampling_rate'])
            if x.shape!=(expected,4) or not np.isfinite(x).all():raise ValueError('Invalid/incomplete phase')
            # All fitted transforms live in train-only sklearn pipeline.
            x=x[window_slice(windows.get(phase),m['protocol']['speak_duration' if phase=='SPEAK' else 'rest_duration'],m['sampling_rate'],phase)]
            feat=np.r_[np.sqrt(np.mean(x*x,axis=0)),np.mean(abs(x),axis=0),np.std(x,axis=0),np.mean(abs(np.diff(x,axis=0)),axis=0)]
            records.append(dict(id=m['run_id']+'/'+a['trial_id']+'/'+phase,trial=m['run_id']+'/'+a['trial_id'],block=a['block_id'],label=label,x=feat))
    if not records:raise ValueError('No complete trials')
    return m,records

def fit_predict(train,test):
    if set(r['label'] for r in train)!=set(CLASSES) or set(r['label'] for r in test)!=set(CLASSES):raise ValueError('All six classes required')
    if {r['trial'] for r in train}&{r['trial'] for r in test}:raise ValueError('Trial leakage')
    model=make_pipeline(StandardScaler(),LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto'))
    model.fit(np.stack([r['x'] for r in train]),[r['label'] for r in train]);return model.predict(np.stack([r['x'] for r in test]))

def permutation_p(y,pred,n=2000,seed=0):
    """P(BA >= observed) when the test labels carry no information about the predictions."""
    k=len(CLASSES);yi=np.array([CLASSES.index(v) for v in y]);pi=np.array([CLASSES.index(v) for v in pred])
    def ba(t):
        hit=np.bincount(t[t==pi],minlength=k);total=np.bincount(t,minlength=k)
        return np.mean(hit[total>0]/total[total>0])
    rng=np.random.default_rng(seed);observed=ba(yi)
    count=sum(ba(rng.permutation(yi))>=observed-1e-12 for _ in range(n))
    return (count+1)/(n+1)

def score(train,test,name,out):
    pred=fit_predict(train,test);y=[r['label'] for r in test]
    cm=confusion_matrix(y,pred,labels=CLASSES)
    result=dict(name=name,BA=float(balanced_accuracy_score(y,pred)),Accuracy=float(accuracy_score(y,pred)),Macro_F1=float(f1_score(y,pred,labels=CLASSES,average='macro',zero_division=0)),class_recall=dict(zip(CLASSES,recall_score(y,pred,labels=CLASSES,average=None,zero_division=0).tolist())),train_n=len(train),test_n=len(test),p_perm=permutation_p(y,pred))
    pd.DataFrame(cm,index=CLASSES,columns=CLASSES).to_csv(out/f'{name}_confusion_matrix.csv')
    fig,ax=plt.subplots();ax.imshow(cm,cmap='Blues');ax.set(xticks=range(6),yticks=range(6),xticklabels=DISPLAY,yticklabels=DISPLAY,xlabel='Predicted',ylabel='True',title=name)
    for i in range(6):
        for j in range(6):ax.text(j,i,str(cm[i,j]),ha='center',va='center')
    fig.tight_layout();fig.savefig(out/f'{name}_confusion_matrix.png');plt.close(fig)
    atomic_json(out/f'{name}_split.json',dict(train=[r['id'] for r in train],test=[r['id'] for r in test]))
    return result

def take(rows,n):
    selected=[]
    for label in CLASSES:
        group=[r for r in rows if r['label']==label]
        if len(group)<n:return None
        selected+=group[:n]
    return selected

def evaluate(a):
    if a.input:
        path=Path(a.input)
    else:
        paths=list((ROOT/'data/my_hiragana/raw'/('demo' if a.demo else 'musclebit')).glob('*/metadata.json'))
        if len(paths)!=1:raise ValueError(f'Found {len(paths)} runs. Specify --input RUN_DIRECTORY explicitly.')
        path=paths[0].parent
    windows=getattr(a,'windows',None);m,rows=load_run(path,a.demo,windows);blocks=sorted(set(r['block'] for r in rows));results=[];cal=[];lc=[]
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f');out=ROOT/'results/my_hiragana'/m['data_source']/stamp;out.mkdir(parents=True)
    notes=[]
    if m['condition_id']=='A':
        if len(blocks)<2:raise ValueError('Need >=2 independent blocks')
        for block in blocks:
            results.append(score([r for r in rows if r['block']!=block],[r for r in rows if r['block']==block],f'A_test_{block}',out))
        pool=[r for r in rows if r['block']!=blocks[-1]];test=[r for r in rows if r['block']==blocks[-1]]
        for n in [5,10,15,20]:
            train=take(pool,n)
            if train is None:lc.append(dict(trials_per_class=n,status='insufficient_independent_training_trials',BA=None));continue
            s=score(train,test,f'learning_{n}',out);lc.append(dict(trials_per_class=n,status='ok',BA=s['BA']))
        notes.append('20 trials/class requires an additional held-out block (at least 25 collected/class). Final test block is fixed across curve sizes.')
    else:
        if not a.baseline:raise ValueError('B/C require --baseline A_RUN_DIRECTORY')
        bm,base=load_run(a.baseline,a.demo,windows)
        if bm['condition_id']!='A' or bm['subject_id']!=m['subject_id'] or bm['data_source']!=m['data_source']:raise ValueError('Baseline must be A, same subject and source')
        if bm['placement_id']==m['placement_id'] or not m['reattached']:raise ValueError('B/C require distinct placement and reattached=true')
        if (bm['recording_date']==m['recording_date'])!=(m['condition_id']=='B'):raise ValueError('B needs same day; C needs different day')
        if bm['sampling_rate']!=m['sampling_rate'] or bm['protocol_version']!=m['protocol_version']:raise ValueError('Incompatible protocols/rates')
        if len(blocks)<2:raise ValueError('Need calibration block + independent test block')
        pool=[r for r in rows if r['block']==blocks[0]];test=[r for r in rows if r['block']!=blocks[0]]
        for shots in [0,2,5]:
            calibration=take(pool,shots)
            if calibration is None:raise ValueError('Calibration block lacks 5 examples/class')
            s=score(base+calibration,test,f'{m["condition_id"]}_{shots}shot',out);s['shots']=shots;cal.append(s)
        results=cal
        notes.append('Calibration appends labeled examples and refits the same scaler/LDA. Calibration block excluded from every final test, including 0-shot. B/C differences include order/fatigue effects.')
    pd.DataFrame(lc,columns=['trials_per_class','status','BA']).to_csv(out/'learning_curve.csv',index=False)
    fig,ax=plt.subplots();valid=[r for r in lc if r['BA'] is not None]
    ax.plot([r['trials_per_class'] for r in valid],[r['BA'] for r in valid],'o-');ax.axhline(1/6,ls='--',color='gray');ax.set(xlabel='Training trials/class',ylabel='Balanced accuracy',ylim=(0,1),xticks=[5,10,15,20],title='DEMO: pipeline verification only' if m['data_source']=='demo' else 'Fixed held-out block')
    fig.tight_layout();fig.savefig(out/'learning_curve.png');plt.close(fig)
    pd.DataFrame(cal).to_csv(out/'calibration.csv',index=False)
    atomic_json(out/'metrics.json',dict(data_source=m['data_source'],metrics=results,notes=notes,chance=1/6,method='RMS/MAV/SD/waveform-length + train-only StandardScaler + shrinkage LDA',feature_windows=windows or 'whole phase (SPEAK 0-2 s, REST 0-2 s)'))
    # Descriptive block bootstrap only for Condition A; shared training means not independent replications.
    stage1='未判定：独立した反復実験による不確実性評価が必要（LOBOは訓練データを共有）。'
    report=ROOT/'reports/my_hiragana'/m['data_source']/stamp;report.mkdir(parents=True)
    lines=['# 自前ひらがな評価', '', '**DEMO：パイプライン動作確認のみ。研究結果ではありません。**' if m['data_source']=='demo' else '実測データ（提示ラベル。発話境界は未検証）',
        f'特徴量の窓（フェーズ開始からの秒）: {windows if windows else "全区間（SPEAK/RESTとも）"}。窓はテストブロックの結果を見る前に固定すること。',
        '', *[f'- {k}: {m[k]}' for k in ['recording_date','subject_id','session_id','placement_id','condition_id','completed_trials','data_source']],
        f'- Classes: 6; chance BA: 16.67%; 評価例数: {len(rows)}', '', '|比較|BA|Accuracy|Macro F1|偶然との差のp値(並べ替え検定)|','|---|---:|---:|---:|---:|']
    for s in results:lines.append(f'|{s["name"]}|{s["BA"]:.4f}|{s["Accuracy"]:.4f}|{s["Macro_F1"]:.4f}|{s["p_perm"]:.4f}|')
    lines+=['','## クラス別Recall','', '|比較|'+'|'.join(CLASSES)+'|','|---|'+'---:|'*6]
    for s in results:lines.append('|'+s['name']+'|'+'|'.join(f"{s['class_recall'][c]:.4f}" for c in CLASSES)+'|')
    lines+=['','## Learning Curve','',f'![learning curve](<{out / "learning_curve.png"}>)','', '|学習例/class|BA|状態|','|---:|---:|---|']
    for r in lc:lines.append(f"|{r['trials_per_class']}|{format(r['BA'],'.4f') if r['BA'] is not None else '—'}|{r['status']}|")
    if not lc:lines.append('B/CではLearning Curveは対象外。Aのレポートを参照。')
    lines+=['','## Confusion Matrix','']
    for s in results:lines.append(f'![{s["name"]}](<{out / (s["name"]+"_confusion_matrix.png")}>)')
    lines+=['','## Calibration結果','', '上の比較表に固定0/2/5-shotを記載。calibration.csvとsplit.jsonに全数値・分割を保存。' if cal else 'B/C未入力のため未評価。','','## 確認できたこと','','保存データの読込・trial分離・評価・出力が完了。' if m['data_source']=='demo' else '上記の未使用blockに対する分類指標。', '','## まだ確認できていないこと','',stage1,'実用精度・因果的な貼り直し効果・別日の再現性は、このレポートだけでは確定しない。',*notes,'','## 次にすること','','実機adapterと信号品質を確認し、A→B→Cを固定条件で収録する。',f'全結果・split監査: {out}']
    (report/'report.md').write_text('\n'.join(lines),encoding='utf-8');print(report/'report.md');return out,report

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input');p.add_argument('--baseline');p.add_argument('--demo',action='store_true')
    p.add_argument('--speak-window',type=float,nargs=2,metavar=('START','END'),help='feature window inside SPEAK, seconds from phase start; fix it before looking at test results')
    p.add_argument('--rest-window',type=float,nargs=2,metavar=('START','END'))
    a=p.parse_args();a.windows={k:tuple(v) for k,v in [('SPEAK',a.speak_window),('REST',a.rest_window)] if v};evaluate(a)
if __name__=='__main__':main()
