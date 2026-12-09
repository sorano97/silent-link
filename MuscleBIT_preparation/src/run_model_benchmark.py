"""Isolated, resumable leave-round-out workers for the frozen model registry."""
import os
for _key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMBA_NUM_THREADS']:
    os.environ.setdefault(_key,'1')
os.environ.setdefault('KERAS_BACKEND','torch')
os.environ.setdefault('MPLCONFIGDIR',str((__import__('pathlib').Path(os.environ['SL_BENCH_OUT']) if os.environ.get('SL_BENCH_OUT') else __import__('pathlib').Path(__file__).resolve().parents[1]/'reports/model_benchmark_20261105')/'.mpl'))
os.environ.setdefault('HF_HOME',str(__import__('pathlib').Path(__file__).resolve().parents[1]/'.benchmark-model-cache'))
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY','1')
os.environ.setdefault('TABPFN_DISABLE_TELEMETRY','1')
os.environ.setdefault('SKB_DATA_DIRECTORY',str(__import__('pathlib').Path(__file__).resolve().parents[1]/'.benchmark-model-cache/skrub'))
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','1')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','1')

import argparse
import importlib
import inspect
import json
import subprocess
import sys
import time
import traceback
import warnings
import hashlib
import fcntl
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score,balanced_accuracy_score,confusion_matrix,f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model_benchmark_registry import ROOT,SEED,BENCH_OUT,registry

OUT=BENCH_OUT


def atomic_json(path,value):
    path=Path(path);tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def resolve(path):
    module, name=path.rsplit('.',1)
    return getattr(importlib.import_module(module),name)


class DensityClassifier:
    def __init__(self,method):self.method=method
    def fit(self,X,y):
        from sklearn.mixture import GaussianMixture
        from sklearn.neighbors import KernelDensity
        self.classes_=np.unique(y)
        self.models_=[(GaussianMixture(n_components=2,reg_covar=.01,random_state=SEED) if self.method=='gmm' else KernelDensity(bandwidth=1.)).fit(X[y==c]) for c in self.classes_]
        self.priors_=np.array([np.mean(y==c) for c in self.classes_])
        return self
    def predict(self,X):
        scores=np.array([m.score_samples(X) for m in self.models_]).T+np.log(self.priors_)
        return self.classes_[scores.argmax(1)]


class BasisClassifier:
    def __init__(self,method):self.method=method
    def transform(self,X):
        if self.method=='elm':return np.tanh(X@self.weights_+self.bias_)
        return np.exp(-np.sum((X[:,None,:]-self.centers_[None,:,:])**2,axis=-1)/X.shape[1])
    def fit(self,X,y):
        from sklearn.cluster import KMeans
        from sklearn.linear_model import RidgeClassifier
        if self.method=='elm':
            rng=np.random.default_rng(SEED)
            self.weights_=rng.normal(0,1/np.sqrt(X.shape[1]),(X.shape[1],64));self.bias_=rng.normal(size=64)
        else:self.centers_=KMeans(n_clusters=min(10,len(X)),random_state=SEED,n_init=10).fit(X).cluster_centers_
        self.model_=RidgeClassifier(alpha=1).fit(self.transform(X),y)
        return self
    def predict(self,X):return self.model_.predict(self.transform(X))


class EchoState:
    def transform(self,X):
        states=np.zeros((len(X),64));total=np.zeros_like(states)
        for t in range(X.shape[-1]):
            states=.7*states+.3*np.tanh(X[:,:,t]@self.win_+states@self.wrec_)
            total+=states
        return np.concatenate([states,total/X.shape[-1]],axis=1)
    def fit(self,X,y):
        from sklearn.linear_model import RidgeClassifier
        rng=np.random.default_rng(SEED)
        self.win_=rng.normal(size=(X.shape[1],64))/np.sqrt(X.shape[1])
        w=rng.normal(size=(64,64));self.wrec_=.9*w/max(abs(np.linalg.eigvals(w)))
        self.model_=RidgeClassifier(alpha=1).fit(self.transform(X),y);return self
    def predict(self,X):return self.model_.predict(self.transform(X))


class AeonChannels:
    def __init__(self,model):self.model=model
    def fit(self,X,y):
        self.models_=[]
        if type(self.model).__name__=='TDMVDCClassifier':
            from aeon.classification.feature_based import _tdmvdc
            from model_benchmark_extra import CachedTrainTSFresh
            _tdmvdc.TSFresh=CachedTrainTSFresh
        if type(self.model).__name__=='MrSEQLClassifier':
            import pandas as pd
            # pandas 3 removed this alias; the operation itself is unchanged.
            if not hasattr(pd.DataFrame,'applymap'):pd.DataFrame.applymap=pd.DataFrame.map
        if X.ndim==3:X=X.astype('float64')
        self.classes_=np.unique(y)
        self.multi_=X.ndim!=3 or self.model.get_tag('capability:multivariate',False,False)
        for ch in range(1 if self.multi_ else X.shape[1]):
            m=clone(self.model)
            m.fit(X if self.multi_ else X[:,ch:ch+1,:],y)
            self.models_.append(m)
        return self
    def predict(self,X):
        if X.ndim==3:X=X.astype('float64')
        probs=[]
        for ch,m in enumerate(self.models_):
            z=X if self.multi_ else X[:,ch:ch+1,:]
            output=m.predict_proba(z)
            if isinstance(output,tuple):
                output,accepted=output
                if not np.asarray(accepted).all():raise ValueError('early classifier abstained at full length')
            if (output.shape != (len(X), len(self.classes_)) or not np.isfinite(output).all()
                    or (output < 0).any() or (output.sum(axis=1) <= 0).any()):
                raise ValueError('invalid class probabilities')
            probs.append(output)
        return self.classes_[np.mean(probs,axis=0).argmax(1)]


class TslearnShape:
    def __init__(self,model):self.model=model
    def fit(self,X,y):self.model.fit(X.transpose(0,2,1),y);return self
    def predict(self,X):return self.model.predict(X.transpose(0,2,1))


class TabNetAdapter:
    def __init__(self,params):self.params=params
    def fit(self,X,y):
        from pytorch_tabnet.tab_model import TabNetClassifier
        self.model=TabNetClassifier(n_d=8,n_a=8,n_steps=3,seed=SEED,verbose=0,device_name='cpu')
        self.model.fit(X.astype('float32'),y,**self.params)
        return self
    def predict(self,X):return self.model.predict(X.astype('float32'))


class MambularAdapter:
    def __init__(self,spec):self.spec=spec
    def fit(self,X,y):
        import torch
        import pandas as pd
        torch.set_num_threads(1);torch.manual_seed(SEED)
        self.columns_=[f'f{i}' for i in range(X.shape[1])]
        self.binner_=None
        if self.spec['name']=='TabTransformer':
            from sklearn.preprocessing import KBinsDiscretizer
            self.binner_=KBinsDiscretizer(n_bins=4,encode='ordinal',strategy='quantile',subsample=None).fit(X)
            X=self.binner_.transform(X).astype(int).astype(str)
        if self.spec['name']=='NDTF':
            from mambular.base_models.ndtf import NDTF
            from model_benchmark_extra import ndtf_forward,ndtf_penalty
            NDTF.forward=ndtf_forward;NDTF.penalty_forward=ndtf_penalty
        X=pd.DataFrame(X,columns=self.columns_)
        if self.binner_ is not None:
            for i in range(16):X[f'constantNumeric{i}']=0.0
        base_kwargs={'n_bins':16,'numerical_preprocessing':'standardization'} if self.spec['name']=='TabTransformer' else {}
        if 'numerical_preprocessing' in self.spec['params']:base_kwargs['numerical_preprocessing']=self.spec['params']['numerical_preprocessing']
        self.model=resolve(self.spec['cls'])(**base_kwargs)
        caps=self.spec['params'].get('config_caps',{})
        overrides={k:min(getattr(self.model.config,k),v) for k,v in caps.items() if isinstance(getattr(self.model.config,k,None),int)}
        self.model=resolve(self.spec['cls'])(**base_kwargs,**overrides)
        self.model.fit(X,y,max_epochs=40,patience=10,batch_size=64,random_state=SEED,
                       checkpoint_path=str(OUT/'scratch'/self.spec['id']),
                       logger=False,enable_progress_bar=False,enable_model_summary=False,
                       accelerator='cpu',devices=1,dataloader_kwargs={'num_workers':0})
        return self
    def predict(self,X):
        import pandas as pd
        if self.binner_ is not None:X=self.binner_.transform(X).astype(int).astype(str)
        frame=pd.DataFrame(X,columns=self.columns_)
        if self.binner_ is not None:
            for i in range(16):frame[f'constantNumeric{i}']=0.0
        return self.model.predict(frame)


def build(spec):
    if spec['kind']=='paper_kdessi':
        from model_benchmark_extra import PaperKDESSI
        return PaperKDESSI()
    if spec['kind']=='xception_bilstm':
        from model_benchmark_extra import XceptionBiLSTM
        return XceptionBiLSTM(conformal=spec['params'].get('conformal',False))
    if spec['kind']=='paper_timae':
        from model_benchmark_extra import PaperTiMAE
        return PaperTiMAE()
    if spec['kind']=='tabstar_author':
        from model_benchmark_extra import TabSTARAdapter
        return TabSTARAdapter()
    kind,params=spec['kind'],dict(spec['params'])
    if kind=='author_sequence':
        from model_benchmark_extra import AuthorSequenceClassifier
        return AuthorSequenceClassifier(spec['cls'])
    if kind=='author_ssl':
        from model_benchmark_extra import AuthorSSLClassifier
        return AuthorSSLClassifier(spec['cls'])
    if kind=='differential':
        from model_benchmark_extra import DifferentialClassifier
        return DifferentialClassifier(spec['cls'])
    if kind=='protogate':
        from model_benchmark_extra import ProtoGateClassifier
        return make_pipeline(StandardScaler(),ProtoGateClassifier())
    if kind=='foundation_icl':
        from model_benchmark_extra import FoundationICLClassifier
        return FoundationICLClassifier(spec)
    if kind=='metric_torch':
        from model_benchmark_extra import MetricClassifier
        return MetricClassifier(spec['cls'])
    if kind=='author_multistage':
        from model_benchmark_extra import MultiStageTabularClassifier
        return make_pipeline(StandardScaler(),MultiStageTabularClassifier(spec['cls']))
    if kind=='author_ssl_more':
        from model_benchmark_ssl_more import SSLMoreClassifier
        return SSLMoreClassifier(spec['cls'])
    if kind=='s5_jax':
        from model_benchmark_s5 import S5Classifier
        return S5Classifier()
    if kind in ['ts2vec_author','timesnet_author','author_tabular','author_tabcaps']:
        from model_benchmark_extra import TS2VecClassifier,TimesNetClassifier,TalentClassifier,TabCapsClassifier
        if kind=='ts2vec_author':return TS2VecClassifier()
        if kind=='timesnet_author':return TimesNetClassifier()
        model=TabCapsClassifier() if kind=='author_tabcaps' else TalentClassifier(spec['cls'])
        return make_pipeline(StandardScaler(),model)
    if kind in ['tabpfn','tabicl','tabnet','pytabkit','mambular']:
        import torch
        torch.set_num_threads(1)
    if kind in ['torch_custom','tsai']:
        from model_benchmark_torch import TorchClassifier
        return TorchClassifier(spec)
    if kind in ['gmm','kde']:model=DensityClassifier(kind)
    elif kind in ['elm','rbfnet']:model=BasisClassifier(kind)
    elif kind=='oas_lda':
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.covariance import OAS
        model=LinearDiscriminantAnalysis(solver='lsqr',covariance_estimator=OAS())
    elif kind=='nca':
        from sklearn.neighbors import NeighborhoodComponentsAnalysis,KNeighborsClassifier
        model=make_pipeline(NeighborhoodComponentsAnalysis(random_state=SEED,max_iter=100),KNeighborsClassifier(n_neighbors=3))
    elif kind in ['voting','stacking','selftraining']:
        from sklearn.ensemble import VotingClassifier,StackingClassifier,RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.naive_bayes import GaussianNB
        from sklearn.semi_supervised import SelfTrainingClassifier
        estimators=[('lr',LogisticRegression(C=1,max_iter=1000)),('nb',GaussianNB()),('rf',RandomForestClassifier(n_estimators=32,min_samples_leaf=2,random_state=SEED,n_jobs=1))]
        if kind=='voting':model=VotingClassifier(estimators,voting='soft')
        elif kind=='stacking':model=StackingClassifier(estimators,final_estimator=LogisticRegression(),cv=3)
        else:model=SelfTrainingClassifier(LogisticRegression(C=1,max_iter=1000))
    elif kind=='gak':
        from tslearn.svm import TimeSeriesSVC
        return TslearnShape(TimeSeriesSVC(kernel='gak',gamma=1,C=1))
    elif kind=='shapelets':
        from tslearn.shapelets import LearningShapelets
        params['n_shapelets_per_size']={int(k):v for k,v in params['n_shapelets_per_size'].items()}
        return TslearnShape(LearningShapelets(**params,random_state=SEED,verbose=0))
    elif kind=='tangent_svm':
        from pyriemann.tangentspace import TangentSpace
        from sklearn.svm import LinearSVC
        return make_pipeline(TangentSpace(metric='riemann'),StandardScaler(),LinearSVC(C=1,max_iter=5000))
    elif kind=='esn':return EchoState()
    elif kind=='tabnet':model=TabNetAdapter(params)
    elif kind=='mambular':return MambularAdapter(spec)
    elif kind=='tsfresh_cached':
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import RidgeClassifier
        return make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),RidgeClassifier(alpha=1))
    elif kind=='frozen_probe':
        from sklearn.linear_model import RidgeClassifier
        return make_pipeline(StandardScaler(),RidgeClassifier(alpha=1))
    elif kind=='mrmr_ann':
        from model_benchmark_extra import MRMRClassifier
        return make_pipeline(StandardScaler(),MRMRClassifier())
    elif kind in ['tabpfn','tabicl']:
        cls=resolve('tabpfn.TabPFNClassifier' if kind=='tabpfn' else 'tabicl.TabICLClassifier')
        model=cls(**params)
    else:
        cls=resolve(spec['cls']);signature=inspect.signature(cls).parameters
        if params.pop('base_estimator',None)=='TimeSeriesForest16':
            from aeon.classification.interval_based import TimeSeriesForestClassifier
            params['estimator']=TimeSeriesForestClassifier(n_estimators=16,n_jobs=1,random_state=SEED)
        for k,v in [('random_state',SEED),('n_jobs',1),('support_probabilities',True)]:
            if k in signature and k not in params:params[k]=v
        if kind=='aeon_deep':
            import torch
            torch.set_num_threads(1)
            params.update(file_path=str(OUT/'scratch')+'/',save_best_model=False,save_last_model=False)
        if spec['id'] in ['SL043','SL044']:
            from sklearn.linear_model import RidgeClassifier
            params['estimator']=make_pipeline(StandardScaler(),RidgeClassifier(alpha=1))
        if cls.__name__=='SASTClassifier' and 'length_list' in params:params['length_list']=np.asarray(params['length_list'])
        model=cls(**params)
    if kind=='aeon':return AeonChannels(model)
    if kind in ['aeon_deep','riemann']:return model
    return make_pipeline(StandardScaler(),model)


def make_view(data,prefix,view):
    if view in ['xception1000','xception1000raw']:
        from model_benchmark_extra import xception_features
        return xception_features(data,prefix)
    if view=='env_unscaled':return data[prefix+'_env']
    if view=='wave640':
        from scipy.signal import resample_poly
        return resample_poly(data[prefix+'_wave'],32,25,axis=-1).astype('float32')
    if view in ['strict','legacy','env','wave','cov','stft']:return data[prefix+'_'+view]
    if view in ['mantis-v1','mantis-v2','moment-small']:
        from model_benchmark_extra import frozen_features
        return frozen_features(data,prefix,view)
    if view=='chorustic':
        from model_benchmark_extra import chorus_features
        return chorus_features(data,prefix)
    if view=='tict':
        from model_benchmark_extra import tict_features
        return tict_features(data,prefix)
    if view=='cwt':
        import pywt
        wave=data[prefix+'_wave']
        a=np.array([np.abs(pywt.cwt(x,np.geomspace(2,32,12),'morl')[0])[:,:,::5] for x in wave])
        return np.log1p(a.transpose(0,2,1,3))
    if view=='mfcc':
        import librosa
        wave=data[prefix+'_wave']
        return np.array([np.concatenate([np.r_[librosa.feature.mfcc(y=ch,sr=250,n_mfcc=13,n_fft=64,hop_length=20).mean(1),librosa.feature.mfcc(y=ch,sr=250,n_mfcc=13,n_fft=64,hop_length=20).std(1)] for ch in x]) for x in wave])
    if view=='mfsc36':
        import librosa
        wave=data[prefix+'_wave']
        # Keep the paper's 36 Mel bands x 36 frames, but explicitly adapt
        # the frequency range to our 250 Hz resampled waveform.
        result=np.array([[np.log(np.maximum(librosa.feature.melspectrogram(
            y=ch,sr=250,n_fft=128,hop_length=14,n_mels=36,fmin=0,fmax=125,
            power=2,center=True),1e-12)) for ch in trial] for trial in wave])
        assert result.shape[2:]==(36,36)
        return result.astype('float32')
    if view=='tsfresh':
        import pandas as pd
        from tsfresh import extract_features
        from tsfresh.feature_extraction import EfficientFCParameters
        cache=OUT/'feature_cache';cache.mkdir(exist_ok=True)
        path=cache/(prefix+'_tsfresh_efficient_env_v1.npy')
        if path.exists():return np.load(path,allow_pickle=False)
        x=data[prefix+'_env'];n,c,t=x.shape
        frame=pd.DataFrame({'id':np.repeat(np.arange(n),c*t),
                            'channel':np.tile(np.repeat(np.arange(c),t),n),
                            'time':np.tile(np.arange(t),n*c),'value':x.reshape(-1)})
        extracted=extract_features(frame,column_id='id',column_kind='channel',column_sort='time',column_value='value',
                                  default_fc_parameters=EfficientFCParameters(),n_jobs=1,disable_progressbar=True)
        result=extracted.reindex(range(n)).to_numpy(dtype=float,copy=True);result[~np.isfinite(result)]=np.nan
        np.save(path,result,allow_pickle=False)
        atomic_json(cache/(prefix+'_tsfresh_columns.json'),list(extracted.columns))
        return result
    raise ValueError(view)


def standardize_sequence(train,test,view):
    if view=='xception1000':
        mu=train.mean(axis=(0,1),keepdims=True);sd=train.std(axis=(0,1),keepdims=True)
        return ((train-mu)/np.maximum(sd,1e-6)).astype('float32'),((test-mu)/np.maximum(sd,1e-6)).astype('float32')
    if view not in ['env','wave','wave640','stft','cwt','mfsc36']:return train,test
    axes=(0,*range(2,train.ndim))
    mu=train.mean(axis=axes,keepdims=True);sd=train.std(axis=axes,keepdims=True)
    return ((train-mu)/np.maximum(sd,1e-6)).astype('float32'),((test-mu)/np.maximum(sd,1e-6)).astype('float32')


def score(y,p):
    labels=list(range(int(max(y))+1))
    return dict(correct=int(np.sum(y==p)),n=len(y),accuracy=float(accuracy_score(y,p)),
                balanced_accuracy=float(balanced_accuracy_score(y,p)),macro_f1=float(f1_score(y,p,average='macro',zero_division=0)),
                labels=labels,confusion_matrix=confusion_matrix(y,p,labels=labels).tolist())


def worker(model_id,task):
    spec=registry()[model_id];start=time.monotonic()
    if spec['kind']=='xception_bilstm':os.environ['KERAS_BACKEND']='tensorflow'
    (OUT/'locks').mkdir(exist_ok=True)
    guard=open(OUT/'locks'/f'{model_id}_{task}.lock','a+')
    try:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        print('already running',model_id,task,flush=True);raise SystemExit(75)
    guard.seek(0);guard.truncate();guard.write(str(os.getpid()));guard.flush()
    result=dict(model=spec,task=task,seed=SEED,status='error')
    from importlib.metadata import PackageNotFoundError, version
    packages = ['numpy', 'scipy', 'scikit-learn', 'torch', 'aeon', 'pyriemann', 'keras']
    if spec['kind'] == 's5_jax':
        packages.extend(['jax', 'jaxlib', 'flax', 'optax'])
    result['software'] = {}
    for name in packages:
        try:
            result['software'][name] = version(name)
        except PackageNotFoundError:
            # The estimator imports its own dependencies. Record versions of installed packages only.
            pass
    result['code_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('model_benchmark_registry.py'),Path(__file__).with_name('model_benchmark_torch.py'),Path(__file__).with_name('model_benchmark_extra.py'),Path(__file__).with_name('model_benchmark_ssl_more.py'),Path(__file__).with_name('model_benchmark_s5.py')]}
    path=OUT/'runs'/f'{model_id}_{task}.json'
    (OUT/'partial').mkdir(exist_ok=True)
    partial_path=OUT/'partial'/f'{model_id}_{task}.json'
    resume_key=hashlib.sha256(json.dumps({'spec':spec,'software':result['software'],
                            'code':result['code_sha256'],'dataset':hashlib.sha256((OUT/'dataset.npz').read_bytes()).hexdigest()},sort_keys=True).encode()).hexdigest()
    try:
        data=np.load(OUT/'dataset.npz',allow_pickle=False)
        mask=data['main_y']<5 if task=='vowels' else np.ones(len(data['main_y']),bool)
        emask=data['early_y']<5 if task=='vowels' else np.ones(len(data['early_y']),bool)
        X=make_view(data,'main',spec['view'])[mask];y=data['main_y'][mask]
        E=make_view(data,'early',spec['view'])[emask];ey=data['early_y'][emask]
        groups=data['main_group'][mask];ids=data['main_ids'][mask]
        prediction=np.full(len(y),-1,dtype=int);folds=[];saved_warnings=[]
        partial=json.loads(partial_path.read_text()) if partial_path.exists() else {}
        old_folds={f['held_out_round']:f for f in partial.get('folds',[])} if partial.get('resume_key')==resume_key else {}
        for group in np.unique(groups):
            train=np.flatnonzero(groups!=group);test=np.flatnonzero(groups==group)
            assert not set(ids[train])&set(ids[test])
            assert not set(s.split(':')[0] for s in ids[train])&set(s.split(':')[0] for s in ids[test])
            if int(group) in old_folds:
                fold=old_folds[int(group)]
                assert fold['train_ids']==ids[train].tolist() and fold['test_ids']==ids[test].tolist()
                assert fold['truth']==y[test].tolist()
                prediction[test]=fold['predicted'];folds.append(fold)
                continue
            a,b=standardize_sequence(X[train],X[test],spec['view'])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                model=build(spec).fit(a,y[train])
                predicted=np.asarray(model.predict(b)).astype(int).reshape(-1)
                saved_warnings.extend(str(w.message) for w in caught)
            assert len(predicted)==len(test) and np.isin(predicted,np.unique(y)).all()
            prediction[test]=predicted
            folds.append(dict(held_out_round=int(group),train_ids=ids[train].tolist(),test_ids=ids[test].tolist(),
                              truth=y[test].tolist(),predicted=predicted.tolist()))
            if spec['params'].get('conformal',False):
                folds[-1]['conformal']=model.conformal_diagnostics(b,y[test])
                folds[-1]['conformal']['calibration_ids']=ids[train][model.calibration_indices].tolist()
            atomic_json(partial_path,dict(resume_key=resume_key,folds=folds))
            atomic_json(OUT/'progress'/f'{model_id}_{task}.json',{'folds_done':len(folds),'elapsed_seconds':time.monotonic()-start,'pid':os.getpid()})
        assert (prediction>=0).all()
        result.update(status='ok',cv=score(y,prediction),folds=folds,truth=y.tolist(),predicted=prediction.tolist(),ids=ids.tolist())
        if spec['params'].get('conformal',False):
            sets=[s for fold in folds for s in fold['conformal']['sets']]
            result['conformal']=dict(alpha=.1,covered=sum(fold['conformal']['covered'] for fold in folds),n=len(y),
                mean_set_size=float(np.mean([len(s) for s in sets])),note='探索的な経験被覆率。固定提示順・同日記録のため交換可能性を保証しない。')
        try:
            a,b=standardize_sequence(X,E,spec['view'])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always');m=build(spec).fit(a,y);ep=np.asarray(m.predict(b)).astype(int).reshape(-1)
                saved_warnings.extend(str(w.message) for w in caught)
            result['early_run']=dict(**score(ey,ep),truth=ey.tolist(),predicted=ep.tolist())
        except Exception as exc:result['early_run_error']=str(exc)
        result['warnings']=sorted(set(saved_warnings))[:30]
    except Exception as exc:
        result.update(error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc())
    result['elapsed_seconds']=time.monotonic()-start
    atomic_json(path,result)
    print(json.dumps(dict(id=model_id,task=task,status=result['status'],accuracy=result.get('cv',{}).get('accuracy'),error=result.get('error')),ensure_ascii=False),flush=True)


def run_all(kinds=None,limit=240,selected=None,retry_failed=False,rerun_existing=False):
    specs=registry()
    if not (OUT/'dataset.npz').exists():
        sys.exit(f'dataset.npz がありません: {OUT}。先に prepare_model_benchmark.py --output {OUT} を実行する')
    for folder in ['runs','progress','logs','scratch']:(OUT/folder).mkdir(exist_ok=True)
    (OUT/'registry.json').write_text(json.dumps(specs,ensure_ascii=False,indent=2)+'\n')
    from importlib.metadata import distributions
    (OUT/'environment.json').write_text(json.dumps({'python':sys.version,'packages':{d.metadata['Name']:d.version for d in distributions()}},indent=2)+'\n')
    for spec in specs.values():
        if spec['kind']=='unavailable' or kinds and spec['kind'] not in kinds or selected and spec['id'] not in selected:continue
        for task in ['vowels','rest']:
            path=OUT/'runs'/f"{spec['id']}_{task}.json"
            if path.exists():
                if not rerun_existing and (not retry_failed or json.loads(path.read_text())['status']=='ok'):continue
                archive=OUT/'attempt_history';archive.mkdir(exist_ok=True)
                path.rename(archive/(path.stem+'_'+str(time.time_ns())+'.json'))
            print('START',spec['id'],spec['name'],task,flush=True)
            with open(OUT/'logs'/f"{spec['id']}_{task}.log",'w') as log:
                try:
                    env=os.environ.copy()
                    if spec['kind']=='mambular':env['PYTHONPATH']=str(ROOT/'.benchmark-legacy-libs')
                    if spec['kind']=='s5_jax':
                        env['PYTHONPATH']=str(ROOT/'.benchmark-jax-libs');env['JAX_PLATFORMS']='cpu'
                        env['XLA_FLAGS']='--xla_cpu_multi_thread_eigen=false'
                    if spec['kind'] in ['frozen_probe','tabstar_author']:
                        env['PYTHONPATH']=str(ROOT/'.benchmark-foundation-libs');env['USE_TF']='0'
                    completed=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',spec['id'],'--task',task],stdout=log,stderr=subprocess.STDOUT,timeout=limit,env=env)
                    if completed.returncode==75:
                        print('BUSY',spec['id'],task,flush=True);continue
                    if not path.exists():path.write_text(json.dumps(dict(model=spec,task=task,status='process_error',exit_code=completed.returncode)))
                except subprocess.TimeoutExpired:
                    path.write_text(json.dumps(dict(model=spec,task=task,status='timeout',limit_seconds=limit)))
            result=json.loads(path.read_text())
            print('END',spec['id'],task,result['status'],result.get('cv',{}).get('accuracy'),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker');parser.add_argument('--task',choices=['vowels','rest'])
    parser.add_argument('--kinds',nargs='+');parser.add_argument('--ids',nargs='+');parser.add_argument('--limit',type=int,default=240)
    parser.add_argument('--retry-failed',action='store_true')
    parser.add_argument('--rerun-existing',action='store_true')
    args=parser.parse_args()
    if args.worker:worker(args.worker,args.task)
    else:run_all(args.kinds,args.limit,args.ids,args.retry_failed,args.rerun_existing)
