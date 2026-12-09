"""Adapters to inspected author implementations; training is confined to each fold."""
import importlib
import sys
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier
from model_benchmark_registry import ROOT,SEED

SOURCES=ROOT/'.benchmark-sources'
_CHORUS_MODEL=None
_TICT_BUNDLE=None


def tict_bundle():
    global _TICT_BUNDLE
    if _TICT_BUNDLE is None:
        import hashlib
        directory=SOURCES/'tict/release';sys.path.insert(0,str(directory))
        from engine.util import parse_config
        from engine.model.get_incontext import get_incontext_model
        config=parse_config([str(directory/'TiCT_r1d_large.config')],verbose=False)
        model=get_incontext_model({'data_len':400,'n_dim':1},config,verbose=False)
        path=ROOT/'.benchmark-model-cache/TiCT_r1d_large.pt'
        allowed=[np._core.multiarray._reconstruct,np.ndarray,np.dtype]
        allowed += [type(np.dtype(value)) for value in [np.bool_,np.uint8,np.uint16,np.uint32,np.uint64,
                    np.int8,np.int16,np.int32,np.int64,np.float16,np.float32,np.float64,np.complex64,np.complex128]]
        with torch.serialization.safe_globals(allowed):checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'],strict=True);del checkpoint
        model.eval();embedding=model.embed_model
        model.embed_model=nn.Flatten(start_dim=1)
        _TICT_BUNDLE=(model,embedding,hashlib.sha256(path.read_bytes()).hexdigest())
    return _TICT_BUNDLE


def tict_features(data,prefix):
    import hashlib
    seed();_,embedding,weight_hash=tict_bundle();x=np.array(data[prefix+'_env'],copy=True)
    key=hashlib.sha256(x.tobytes()+weight_hash.encode()).hexdigest()[:20]
    path=ROOT/'reports/model_benchmark_20261105/feature_cache'/(prefix+'_tict_'+key+'.npy')
    if path.exists():return np.load(path,allow_pickle=False)
    from engine.data_io.util import normalize_dataset
    x=normalize_dataset(x).reshape(len(x),1,-1)
    features=[]
    with torch.no_grad():
        for chunk in torch.tensor(x,dtype=torch.float32).split(8):features.append(embedding(chunk).numpy())
    result=np.concatenate(features);assert np.isfinite(result).all()
    np.save(path,result,allow_pickle=False);return result


def chorus_model():
    global _CHORUS_MODEL
    if _CHORUS_MODEL is None:
        import json
        sys.path.insert(0,str(SOURCES/'ChorusTIC-main/src'))
        from chorustic.model.loading import build_chorustic_from_checkpoint
        directory=ROOT/'.benchmark-model-cache/chorustic'
        _CHORUS_MODEL,info=build_chorustic_from_checkpoint(rssc_ckpt=str(directory/'ChorusTIC.ckpt'),
            rssc_hparams=json.loads((directory/'model_hparams_latest.json').read_text()),
            task_level_chorus_ckpt=None,task_level_chorus_hparams=None,device=torch.device('cpu'),
            signal_encoder_batch_size=8,rssc_eval_ensembles=1,rssc_encoder_ensemble_batch_size=1,
            task_level_chorus_ensemble_batch_size=1,strict_rssc_encoder=True,strict_task_level_chorus=True)
        _CHORUS_MODEL.eval()
    return _CHORUS_MODEL


def chorus_features(data,prefix):
    import hashlib
    seed();model=chorus_model();x=data[prefix+'_env']
    key=hashlib.sha256(x.tobytes()+(ROOT/'.benchmark-model-cache/chorustic/ChorusTIC.ckpt').read_bytes()).hexdigest()[:20]
    path=ROOT/'reports/model_benchmark_20261105/feature_cache'/(prefix+'_chorus_independent_'+key+'.npy')
    if path.exists():return np.load(path,allow_pickle=False)
    features=[]
    with torch.no_grad():
        for sample in x:
            seed()
            features.append(model.encode_signal_level_chorus(torch.tensor(sample[None,None],dtype=torch.float32))[0,0].numpy())
    result=np.stack(features);assert np.isfinite(result).all()
    np.save(path,result,allow_pickle=False);return result


def ndtf_forward(self,*data):
    x=torch.cat([t for tensors in data for t in tensors],dim=1)
    x=self.conv_layer(x.unsqueeze(2)).transpose(1,2).squeeze(-1)
    predictions=torch.stack([tree(x[:,:self.input_dimensions[i]],return_penalty=False) for i,tree in enumerate(self.trees)],dim=1)
    return torch.sum(predictions*self.tree_weights.reshape(1,-1,1),dim=1)


def ndtf_penalty(self,*data):
    x=torch.cat([t for tensors in data for t in tensors],dim=1)
    x=self.conv_layer(x.unsqueeze(2)).transpose(1,2).squeeze(-1)
    pairs=[tree(x[:,:self.input_dimensions[i]],return_penalty=True) for i,tree in enumerate(self.trees)]
    predictions=torch.stack([p[0] for p in pairs],dim=1)
    return torch.sum(predictions*self.tree_weights.reshape(1,-1,1),dim=1),self.hparams.penalty_factor*sum(p[1] for p in pairs)


def frozen_features(data,prefix,name):
    """No fitted statistics or labels; frozen per-example encoder inference only."""
    from pathlib import Path
    seed();cache=ROOT/'reports/model_benchmark_20261105/feature_cache';cache.mkdir(exist_ok=True)
    path=cache/(prefix+'_'+name+'_frozen_env512_v1.npy')
    if path.exists():return np.load(path,allow_pickle=False)
    x=torch.tensor(data[prefix+'_env'],dtype=torch.float32)
    x=nn.functional.interpolate(x,size=512,mode='linear',align_corners=False)
    directory=ROOT/'.benchmark-model-cache'/name
    if name.startswith('mantis'):
        from mantis.architecture import MantisV1,MantisV2
        cls=MantisV1 if name=='mantis-v1' else MantisV2
        network=cls(device='cpu',return_transf_layer=2,output_token='combined').from_pretrained(str(directory))
        network.eval();n,c,t=x.shape;flat=x.reshape(n*c,1,t);features=[]
        with torch.no_grad():
            for chunk in flat.split(8):features.append(network(chunk).detach().cpu())
        result=torch.cat(features).reshape(n,-1).numpy()
    else:
        from momentfm import MOMENTPipeline
        network=MOMENTPipeline.from_pretrained(str(directory),model_kwargs={'task_name':'embedding','enable_gradient_checkpointing':False})
        network.init();network.eval();features=[]
        with torch.no_grad():
            for chunk in x.split(4):features.append(network.embed(x_enc=chunk).embeddings.detach().cpu())
        result=torch.cat(features).numpy()
    assert result.shape[0]==len(x) and np.isfinite(result).all()
    np.save(path,result,allow_pickle=False)
    return result


def seed():
    import random
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);torch.set_num_threads(1)


class TS2VecClassifier:
    def fit(self,X,y):
        seed();sys.path.insert(0,str(SOURCES/'ts2vec-main'))
        from ts2vec import TS2Vec
        self.encoder=TS2Vec(input_dims=X.shape[1],output_dims=32,hidden_dims=16,depth=3,device='cpu',batch_size=16)
        a=X.transpose(0,2,1).astype('float32')
        self.encoder.fit(a,n_iters=200,verbose=False)
        z=self.encoder.encode(a,encoding_window='full_series')
        self.head=make_pipeline(StandardScaler(),RidgeClassifier(alpha=1)).fit(z,y)
        return self
    def predict(self,X):
        z=self.encoder.encode(X.transpose(0,2,1).astype('float32'),encoding_window='full_series')
        return self.head.predict(z)


class TimesNetClassifier:
    def fit(self,X,y):
        seed();sys.path.insert(0,str(SOURCES/'Time-Series-Library-main'))
        from models.TimesNet import Model
        self.net=Model(SimpleNamespace(task_name='classification',seq_len=X.shape[-1],label_len=0,pred_len=0,
                                      enc_in=X.shape[1],c_out=X.shape[1],d_model=16,d_ff=32,e_layers=2,
                                      embed='timeF',freq='h',dropout=.1,top_k=2,num_kernels=3,num_class=len(np.unique(y))))
        a=torch.tensor(X.transpose(0,2,1),dtype=torch.float32);target=torch.tensor(y,dtype=torch.long)
        optimizer=torch.optim.AdamW(self.net.parameters(),lr=.001,weight_decay=.001)
        self.net.train()
        for _ in range(40):
            optimizer.zero_grad(set_to_none=True)
            pred=self.net(a,torch.ones(a.shape[:2]),None,None)
            loss=nn.functional.cross_entropy(pred,target);loss.backward();optimizer.step()
        return self
    def predict(self,X):
        self.net.eval();result=[]
        with torch.no_grad():
            # The author's FFT period selection pools across a batch. Predict each
            # held-out case separately to avoid depending on the other test cases.
            for x in X:
                a=torch.tensor(x.T[None],dtype=torch.float32)
                result.append(int(self.net(a,torch.ones(a.shape[:2]),None,None).argmax(1)[0]))
        return np.array(result)


class TalentClassifier:
    def __init__(self,name):self.name=name
    def fit(self,X,y):
        seed();sys.path.insert(0,str(SOURCES/'TALENT-main'))
        d=X.shape[1];k=len(np.unique(y));self.classes_=np.unique(y)
        name=self.name
        if name=='dcn2':
            from TALENT.model.models.dcn2 import DCNv2
            self.net=DCNv2(d_in=d,d=32,n_hidden_layers=2,n_cross_layers=3,hidden_dropout=.1,cross_dropout=.1,
                          d_out=k,stacked=False,categories=None,d_embedding=8)
        elif name=='danets':
            from TALENT.model.models.danets import DANet
            self.net=DANet(input_dim=d,num_classes=k,n_layers=4,base_outdim=16,k=5,virtual_batch_size=16,dropout=.1)
        elif name=='excelformer':
            from TALENT.model.models.excelformer import ExcelFormer
            self.net=ExcelFormer(d_numerical=d,token_bias=True,n_layers=2,d_token=32,n_heads=4,attention_dropout=.3,
                                 ffn_dropout=0,residual_dropout=0,prenormalization=True,kv_compression=None,
                                 kv_compression_sharing=None,d_out=k,init_scale=.01)
        elif name=='amformer':
            from TALENT.model.models.amformer import AMFormer
            self.net=AMFormer(num_cont=d,num_cate=0,categories=None,out=k,dim=32,depth=2,attn_dropout=.2,ff_dropout=.1,
                              groups=[16,16],sum_num_per_group=[8,4],prod_num_per_group=[4,4],cluster=True,
                              target_mode='mix',token_descent=False,heads=4)
        elif name=='bishop':
            from TALENT.model.models.bishop import BiSHop
            self.net=BiSHop(n_cat=0,n_num=d,n_out=k,n_class=k,emb_dim=8,out_dim=8,patch_dim=4,factor=4,n_agg=2,
                           d_model=32,n_heads=4,e_layer=1,d_layer=1,share_div=4,d_ff=64)
        elif name=='grande':
            from TALENT.model.models.grande import GRANDE
            self.net=GRANDE(batch_size=64,task_type='multiclass',depth=4,n_estimators=64,from_logits=True,
                            use_class_weights=False,selected_variables=.8,data_subset_fraction=1.,dropout=0.,bootstrap=False,
                            number_of_variables=d,number_of_classes=k)
            self.net.build_model();self.net.double()
        elif name=='switchtab':
            from TALENT.model.models.switchtab import SwitchTab
            self.net=SwitchTab(feature_size=d,num_classes=k,num_heads=2,alpha=1.)
        elif name=='kan':
            from kan import KAN
            self.net=KAN(width=[d,8,k],grid=3,k=3,seed=SEED,device='cpu',auto_save=False,symbolic_enabled=False)
        else:raise ValueError(name)
        a=torch.tensor(X,dtype=torch.float64 if name=='grande' else torch.float32)
        target=torch.tensor(y,dtype=torch.long)
        optimizer=torch.optim.AdamW(self.net.parameters(),lr=.001,weight_decay=.001)
        self.net.train()
        for _ in range(40):
            optimizer.zero_grad(set_to_none=True)
            if name=='switchtab':
                from TALENT.model.models.switchtab import feature_corruption
                perm=torch.randperm(len(a));b=a[perm]
                r1,r2,s1,s2,p1,p2,alpha=self.net(feature_corruption(a),feature_corruption(b))
                loss=nn.functional.mse_loss(r1,a)+nn.functional.mse_loss(r2,b)+nn.functional.mse_loss(s1,a)+nn.functional.mse_loss(s2,b)
                loss=loss+alpha*(nn.functional.cross_entropy(p1,target)+nn.functional.cross_entropy(p2,target[perm]))
            else:
                pred=self.forward(a);loss=nn.functional.cross_entropy(pred,target)
            if not torch.isfinite(loss):raise ValueError('nonfinite training loss')
            loss.backward();nn.utils.clip_grad_norm_(self.net.parameters(),1);optimizer.step()
        return self
    def forward(self,a):
        if self.name in ['dcn2','danets','excelformer','amformer','bishop','switchtab']:return self.net(a,None)
        return self.net(a)
    def predict(self,X):
        self.net.eval();result=[]
        with torch.no_grad():
            for x in X:
                a=torch.tensor(x[None],dtype=torch.float64 if self.name=='grande' else torch.float32)
                result.append(int(self.forward(a).argmax(1)[0]))
        return self.classes_[result]


class TabCapsClassifier:
    def fit(self,X,y):
        seed();sys.path.insert(0,str(SOURCES/'TALENT-main'))
        from TALENT.model.models.tabcaps import TabCapsClassifier as AuthorClassifier
        self.model=AuthorClassifier(init_dim=8,primary_capsule_size=8,digit_capsule_size=8,leaves=8,
                                   sub_class=1,seed=SEED,verbose=0,device_name='cpu')
        self.model.fit(X.astype('float32'),y,max_epochs=40,patience=0,batch_size=64,virtual_batch_size=16,device_id=[])
        return self
    def predict(self,X):
        # TALENT's predict_proba calls an incompatible PredictDataset(x,y)
        # with only x. Inference needs no labels; use its trained network.
        self.model.network.eval()
        with torch.no_grad():
            return self.model.network(torch.tensor(X,dtype=torch.float32)).argmax(1).cpu().numpy()


def xception_features(data,prefix):
    import hashlib
    wave=data[prefix+'_stft'];weights=ROOT/'.benchmark-model-cache/xception_imagenet_top.h5'
    key=hashlib.sha256(wave.tobytes()+weights.read_bytes()).hexdigest()[:20]
    path=ROOT/'reports/model_benchmark_20261105/feature_cache'/(prefix+'_xception1000_'+key+'.npy')
    if path.exists():return np.load(path,allow_pickle=False)
    from keras.applications import Xception
    seed();model=Xception(weights=str(weights),include_top=True,classifier_activation='softmax')
    model.trainable=False;features=[]
    with torch.no_grad():
        for i,trial in enumerate(wave):
            a=torch.tensor(trial,dtype=torch.float32)[:,None]
            lo=a.amin((2,3),keepdim=True);hi=a.amax((2,3),keepdim=True)
            a=2*(a-lo)/(hi-lo).clamp_min(1e-8)-1
            image=nn.functional.interpolate(a,size=(299,299),mode='bilinear',align_corners=False).expand(-1,3,-1,-1).permute(0,2,3,1)
            output=model(image.numpy(),training=False)
            features.append(np.asarray(output))
            print(f'Xception frozen {prefix}: {i+1}/{len(wave)}',flush=True)
    out=np.asarray(features,dtype='float32');np.save(path,out,allow_pickle=False)
    return out


class XceptionBiLSTM:
    def __init__(self,conformal=False):self.conformal=conformal
    def fit(self,X,y):
        seed();classes=len(np.unique(y))
        if self.conformal:
            from sklearn.model_selection import train_test_split
            tr,self.calibration_indices=train_test_split(np.arange(len(y)),test_size=.3,stratify=y,random_state=SEED)
            self.mu=X[tr].mean(axis=(0,1),keepdims=True);self.sd=np.maximum(X[tr].std(axis=(0,1),keepdims=True),1e-6)
        else:tr=np.arange(len(y))
        class Network(nn.Module):
            def __init__(self):
                super().__init__();self.rnn=nn.LSTM(1000,32,num_layers=3,batch_first=True,bidirectional=True,dropout=.1)
                self.head=nn.Sequential(nn.Linear(64,64),nn.ReLU(),nn.Dropout(.1),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,classes))
            def forward(self,x):
                _,(hidden,_)=self.rnn(x)
                return self.head(torch.cat([hidden[-2],hidden[-1]],1))
        self.net=Network();opt=torch.optim.Adam(self.net.parameters(),lr=.001)
        a=torch.tensor(self.scale(X[tr]),dtype=torch.float32);target=torch.tensor(y[tr],dtype=torch.long);self.net.train()
        for _ in range(40):
            opt.zero_grad(set_to_none=True);loss=nn.functional.cross_entropy(self.net(a),target)
            loss.backward();nn.utils.clip_grad_norm_(self.net.parameters(),1);opt.step()
        self.net.eval()
        if self.conformal:
            prob=self.probabilities(X[self.calibration_indices]);self.calibration_scores=1-prob[np.arange(len(prob)),y[self.calibration_indices]]
        return self
    def probabilities(self,X):
        with torch.no_grad():return self.net(torch.tensor(self.scale(X),dtype=torch.float32)).softmax(1).numpy()
    def scale(self,X):return (X-self.mu)/self.sd if self.conformal else X
    def predict(self,X):return self.probabilities(X).argmax(1)
    def conformal_diagnostics(self,X,y,alpha=.1):
        n=len(self.calibration_scores);rank=int(np.ceil((n+1)*(1-alpha)))
        threshold=float(np.sort(self.calibration_scores)[rank-1]) if rank<=n else float('inf')
        sets=[np.flatnonzero(1-p<=threshold).tolist() for p in self.probabilities(X)]
        return dict(alpha=alpha,calibration_n=n,threshold=threshold,sets=sets,
                    covered=sum(int(target) in s for s,target in zip(sets,y)),mean_set_size=float(np.mean([len(s) for s in sets])))


class PaperKDESSI:
    """29-convolution residual backbone + offline ensemble distillation."""
    def fit(self,X,y):
        seed();c=X.shape[1];k=len(np.unique(y))
        class Block(nn.Module):
            def __init__(self):
                super().__init__();self.f=nn.Sequential(nn.BatchNorm1d(16),nn.Conv1d(16,16,3,padding=1),nn.ReLU(),nn.Conv1d(16,16,3,padding=1),nn.ReLU())
            def forward(self,x):return x+self.f(x)
        def network():return nn.Sequential(nn.Conv1d(c,16,3,padding=1),nn.ReLU(),*[Block() for _ in range(14)],
            nn.BatchNorm1d(16),nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Linear(16,k))
        a=torch.tensor(X,dtype=torch.float32);target=torch.tensor(y,dtype=torch.long);teachers=[]
        for i in range(4):
            torch.manual_seed(SEED+i);net=network();opt=torch.optim.Adam(net.parameters(),lr=.001)
            for _ in range(40):
                net.train();opt.zero_grad(set_to_none=True);loss=nn.functional.cross_entropy(net(a),target)
                if not torch.isfinite(loss):raise ValueError('nonfinite teacher loss')
                loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
            net.eval()
            with torch.no_grad():teachers.append(net(a).softmax(1))
        # Follow original Eq. 4: soften the voting probability, rather than
        # silently substituting a temperature on mean teacher logits.
        soft_target=(torch.stack(teachers).mean(0)/10).softmax(1)
        torch.manual_seed(SEED+100);self.net=network();opt=torch.optim.Adam(self.net.parameters(),lr=.001)
        for _ in range(40):
            self.net.train();opt.zero_grad(set_to_none=True);logits=self.net(a)
            kd=nn.functional.kl_div((logits/10).log_softmax(1),soft_target,reduction='batchmean')
            loss=.5*100*kd+.5*nn.functional.cross_entropy(logits,target)
            if not torch.isfinite(loss):raise ValueError('nonfinite distillation loss')
            loss.backward();nn.utils.clip_grad_norm_(self.net.parameters(),1);opt.step()
        self.net.eval();return self
    def predict(self,X):
        with torch.no_grad():return self.net(torch.tensor(X,dtype=torch.float32)).argmax(1).numpy()


class PaperTiMAE:
    """Small point-level MAE implemented from the original Appendix A.1."""
    def fit(self,X,y):
        import math
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        seed();channels,length=X.shape[1:]
        def positions(width):
            p=torch.arange(length)[:,None];scale=torch.exp(torch.arange(0,width,2)*(-math.log(10000)/width))
            out=torch.zeros(length,width);out[:,0::2]=torch.sin(p*scale);out[:,1::2]=torch.cos(p*scale)
            return out[None]
        class MAE(nn.Module):
            def __init__(self):
                super().__init__();self.embed=nn.Conv1d(channels,32,3,padding=1)
                self.register_buffer('enc_pos',positions(32));self.register_buffer('dec_pos',positions(16))
                self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(32,4,128,.1,activation='gelu',batch_first=True,norm_first=True),2,enable_nested_tensor=False)
                self.reduce=nn.Linear(32,16);self.mask_token=nn.Parameter(torch.zeros(1,1,16))
                self.decoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(16,4,64,.1,activation='gelu',batch_first=True,norm_first=True),2,enable_nested_tensor=False)
                self.output=nn.Linear(16,channels);self.drop=nn.Dropout(.1)
                for m in self.modules():
                    if isinstance(m,nn.Linear):nn.init.xavier_uniform_(m.weight);nn.init.zeros_(m.bias)
            def encode(self,x):return self.encoder(self.embed(x).transpose(1,2)+self.enc_pos)
            def forward(self,x):
                n=len(x);keep=max(1,int(length*.25))
                ids=torch.rand(n,length).argsort(1)[:,:keep].sort(1).values
                embedded=self.embed(x).transpose(1,2)+self.enc_pos
                visible=embedded.gather(1,ids[:,:,None].expand(-1,-1,32))
                encoded=self.reduce(self.encoder(visible))
                decoded=self.mask_token.expand(n,length,16).clone().scatter(1,ids[:,:,None].expand(-1,-1,16),encoded)
                reconstructed=self.output(self.decoder(self.drop(decoded+self.dec_pos)))
                mask=torch.ones(n,length,dtype=torch.bool).scatter(1,ids,False)
                return (reconstructed-x.transpose(1,2)).square().mean(-1)[mask].mean()
        self.net=MAE();optimizer=torch.optim.Adam(self.net.parameters(),lr=.001)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=200)
        a=torch.tensor(X,dtype=torch.float32);self.net.train()
        for _ in range(200):
            ix=torch.randperm(len(a))[:16];optimizer.zero_grad(set_to_none=True);loss=self.net(a[ix])
            if not torch.isfinite(loss):raise ValueError('nonfinite Ti-MAE reconstruction loss')
            loss.backward();nn.utils.clip_grad_norm_(self.net.parameters(),1);optimizer.step();scheduler.step()
        self.net.eval();self.probe=make_pipeline(StandardScaler(),SVC(C=1,gamma='scale')).fit(self.features(X),y)
        return self
    def features(self,X):
        with torch.no_grad():return self.net.encode(torch.tensor(X,dtype=torch.float32)).amax(1).numpy()
    def predict(self,X):return self.probe.predict(self.features(X))


class TabSTARAdapter:
    def fit(self,X,y):
        import os,tempfile,pandas as pd
        from sklearn.model_selection import train_test_split
        seed()
        os.environ['E5_SMALL_LOCAL_PATH']=str(ROOT/'.benchmark-model-cache/e5-small')
        sys.path.insert(0,str(SOURCES/'TabSTAR-master/src'))
        import tabstar.tabstar_model as official
        # All exact revision assets are local; the author's fetch helper
        # accepts HF repository IDs only, so bypass that redundant network step.
        official.download_tabstar=lambda **kwargs:None
        self.columns=[f'EMG feature {i+1}' for i in range(X.shape[1])]
        a=pd.DataFrame(X,columns=self.columns);target=pd.Series(y,index=a.index,name='vowel class')
        tr,va=train_test_split(np.arange(len(y)),test_size=max(len(np.unique(y)),int(np.ceil(.2*len(y)))),stratify=y,random_state=SEED)
        self.temp=tempfile.TemporaryDirectory(prefix='tabstar-',dir=ROOT/'reports/model_benchmark_20261105/scratch')
        self.model=official.TabSTARClassifier(device='cpu',random_state=SEED,is_paper_version=True,
            pretrain_dataset_or_path=str(ROOT/'.benchmark-model-cache/tabstar'),max_epochs=12,patience=3,
            lora_r=8,lora_batch=16,global_batch=16,val_batch_size=16,verbose=False,output_dir=self.temp.name)
        self.model.fit(a.iloc[tr],target.iloc[tr],x_val=a.iloc[va],y_val=target.iloc[va])
        return self
    def predict(self,X):
        import pandas as pd
        return self.model.predict(pd.DataFrame(X,columns=self.columns)).astype(int)


class AuthorSequenceClassifier:
    def __init__(self,name):self.name=name
    def fit(self,X,y):
        seed();c=X.shape[1];t=X.shape[-1];k=len(np.unique(y))
        if self.name=='suprahyoid2018':
            # Original Table 1 output sizes: 640 -> 636 -> 632 -> 158 ->
            # 152 -> 146 -> 36 -> 28 -> 20 -> 1, with six valid convs.
            def conv(a,b,size):return [nn.Conv1d(a,b,size),nn.ReLU(),nn.BatchNorm1d(b)]
            self.net=nn.Sequential(*conv(c,16,5),*conv(16,16,5),nn.MaxPool1d(4),nn.Dropout(.25),
                *conv(16,32,7),*conv(32,32,7),nn.MaxPool1d(4),nn.Dropout(.25),
                *conv(32,64,9),*conv(64,64,9),nn.MaxPool1d(16),nn.Dropout(.25),nn.Flatten(),
                nn.Linear(64,128),nn.ReLU(),nn.BatchNorm1d(128),
                nn.Linear(128,64),nn.ReLU(),nn.BatchNorm1d(64),nn.Linear(64,k))
            for module in self.net.modules():
                if isinstance(module,(nn.Conv1d,nn.Linear)):
                    nn.init.normal_(module.weight,std=np.sqrt(.1));nn.init.normal_(module.bias,std=np.sqrt(.1))
        elif self.name=='picnn':
            # Frontiers 2022 Fig. 3: channel-specific 1/3/5 Inception,
            # six subsequent convolutions, BN, LeakyReLU and 25% dropout.
            # Four measured channels and quarter-width filters are adaptations.
            def conv(a,b,size):
                return nn.Sequential(nn.Conv2d(a,b,size,padding=size//2),nn.BatchNorm2d(b),nn.LeakyReLU(.01))
            def pool(size):return nn.Sequential(nn.MaxPool2d(size,ceil_mode=True),nn.Dropout(.25))
            class Inception(nn.Module):
                def __init__(self):
                    super().__init__();self.branches=nn.ModuleList([conv(1,8,1),nn.Sequential(conv(1,8,1),conv(8,8,3)),nn.Sequential(conv(1,8,1),conv(8,8,5))])
                def forward(self,x):return torch.cat([b(x) for b in self.branches],1)
            class PICNN(nn.Module):
                def __init__(self):
                    super().__init__();self.channels=nn.ModuleList([Inception() for _ in range(c)])
                    self.block=nn.Sequential(pool(2),conv(c*24,32,1),nn.Dropout(.25),conv(32,16,3),conv(16,16,3),
                        pool(2),conv(16,32,3),conv(32,16,3),pool(3),conv(16,k,1),nn.Dropout(.25),pool(3),nn.AdaptiveAvgPool2d(1))
                    self.head=nn.Sequential(nn.Flatten(),nn.Linear(k,64),nn.LeakyReLU(.01),nn.Dropout(.25),nn.Linear(64,k))
                def forward(self,x):return self.head(self.block(torch.cat([m(x[:,i:i+1]) for i,m in enumerate(self.channels)],1)))
            self.net=PICNN()
        elif self.name=='speechnet':
            sys.path.insert(0,str(SOURCES/'SilentWear-main'))
            from models.cnn_architectures.SpeechNet import SpeechNet
            blocks=[dict(out_channels=o,kernel=(h,w),pool=(1,p)) for o,h,w,p in
                    [(8,1,4,8),(16,1,16,4),(16,1,8,4),(32,3,1,1),(32,2,1,1)]]
            self.net=SpeechNet(C=c,T=t,output_classes=k,blocks_config=blocks,p_dropout=.5)
        elif self.name=='convtran':
            sys.path.insert(0,str(SOURCES/'ConvTran-main'))
            from Models.model import ConvTran
            self.net=ConvTran(dict(Data_shape=(len(X),c,t),emb_size=16,num_heads=4,dim_ff=32,
                                   Fix_pos_encode='tAPE',Rel_pos_encode='eRPE',dropout=.1),k)
        elif self.name=='patchmtsc':
            import importlib.util
            sys.path.insert(0,str(SOURCES/'PatchMTSC-master'))
            path=SOURCES/'PatchMTSC-master/Models/model.py'
            # Only replace the two hard-coded CUDA allocations with CPU
            # allocations; the published graph construction is unchanged.
            module=__import__('types').ModuleType('patchmtsc_cpu')
            exec(compile(path.read_text().replace('.cuda()','.cpu()'),str(path),'exec'),module.__dict__)
            self.net=module.PatchMTSC(dict(Data_shape=(len(X),c,t),emb_size=16,num_heads=4,dim_ff=32,
                     Fix_pos_encode='tAPE',Rel_pos_encode='eRPE',dropout=.1,patch_len=16,stride=8,
                     padding_patch='end',d_model_patch=16,d_model=16,enc_in=c,individual=False,head_dropout=0.,
                     pap_dropout=0.,weight_decay=.0005,moving_window=[2,2],graph_stride=[1,2],pool_choice='mean'),k)
        elif self.name in ['ms4','ms4n']:
            # Paper Algorithm 2, not the two-layer residual S4D baseline above.
            # The official pedagogical S4D implements Algorithm 1's FFT,
            # feedthrough, GELU/dropout and H->2H GLU channel mixer.
            sys.path.insert(0,str(SOURCES/'s4-main'))
            from models.s4.s4d import S4D
            normalized=self.name=='ms4n'
            class MS4Classifier(nn.Module):
                def __init__(self):
                    super().__init__();self.encoder=nn.Linear(c,16)
                    self.ssm=S4D(16,d_state=16,dropout=.1)
                    self.norm=nn.LayerNorm(16) if normalized else nn.Identity()
                    self.head=nn.Sequential(nn.Linear(16,16),nn.GELU(),nn.Linear(16,k))
                def forward(self,x):
                    u=self.encoder(x.transpose(1,2)).transpose(1,2)
                    z,_=self.ssm(u)
                    return self.head(self.norm(z.transpose(1,2)).mean(1))
            self.net=MS4Classifier()
        elif self.name in ['mamba','mamba2']:
            import ast,math
            from einops import rearrange,repeat
            namespace={'torch':torch,'nn':nn,'F':nn.functional,'math':math,'rearrange':rearrange,'repeat':repeat,
                       'causal_conv1d_fn':None,'causal_conv1d_update':None,'selective_state_update':None}
            root=SOURCES/'mamba-main/mamba_ssm'
            def definitions(path,names):
                parsed=ast.parse(path.read_text());selected=[node for node in parsed.body if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in names]
                assert len(selected)==len(names)
                exec(compile(ast.Module(body=selected,type_ignores=[]),str(path),'exec'),namespace)
            if self.name=='mamba':
                definitions(root/'ops/selective_scan_interface.py',['selective_scan_ref'])
                namespace['selective_scan_fn']=namespace['selective_scan_ref']
                definitions(root/'modules/mamba_simple.py',['Mamba'])
                layers=[namespace['Mamba'](16,d_state=8,expand=2,use_fast_path=False) for _ in range(2)]
            else:
                definitions(root/'modules/ssd_minimal.py',['segsum','ssd_minimal_discrete'])
                definitions(root/'ops/triton/layernorm_gated.py',['rms_norm_ref'])
                rms_ref=namespace['rms_norm_ref'];ssd=namespace['ssd_minimal_discrete']
                class RMSNorm(nn.Module):
                    def __init__(self,d,eps=1e-5,norm_before_gate=False,**kw):
                        super().__init__();self.weight=nn.Parameter(torch.ones(d));self.eps=eps;self.norm_before_gate=norm_before_gate
                    def forward(self,x,z):return rms_ref(x,self.weight,None,z=z,eps=self.eps,norm_before_gate=self.norm_before_gate)
                def chunk_scan(x,dt,A,B,C,chunk_size,D=None,z=None,seq_idx=None,initial_states=None,**kw):
                    assert z is None and seq_idx is None and initial_states is None
                    repetitions=x.shape[2]//B.shape[2]
                    B=repeat(B,'b l g n -> b l (g r) n',r=repetitions)
                    C=repeat(C,'b l g n -> b l (g r) n',r=repetitions)
                    out,_=ssd(x*dt[...,None],A*dt,B,C,block_len=25)
                    return out+x*D[None,None,:,None] if D is not None else out
                namespace.update(RMSNormGated=RMSNorm,mamba_chunk_scan_combined=chunk_scan)
                definitions(root/'modules/mamba2_simple.py',['Mamba2Simple'])
                layers=[namespace['Mamba2Simple'](16,d_state=8,expand=2,headdim=8,chunk_size=25,use_mem_eff_path=False) for _ in range(2)]
            class Network(nn.Module):
                def __init__(self):
                    super().__init__();self.encoder=nn.Linear(c,16);self.layers=nn.ModuleList(layers)
                    self.norms=nn.ModuleList([nn.LayerNorm(16) for _ in layers]);self.head=nn.Linear(16,k)
                def forward(self,x):
                    x=self.encoder(x.transpose(1,2))
                    for layer,norm in zip(self.layers,self.norms):x=norm(x+layer(x))
                    return self.head(x.mean(1))
            self.net=Network()
        else:
            sys.path.insert(0,str(SOURCES/'s4-main'))
            if self.name=='lssl':
                from src.models.sequence.modules.lssl import LSSL
                from src.models.hippo.hippo import transition
                class BilinearTransition(nn.Module):
                    def __init__(self):
                        super().__init__();A,B=transition('legs',16)
                        self.register_buffer('A',torch.tensor(A,dtype=torch.float32));self.register_buffer('B',torch.tensor(B[:,0],dtype=torch.float32))
                    def gbt_A(self,dt):
                        eye=torch.eye(16)[None];scaled=dt[:,None,None]*self.A[None]/2
                        return torch.linalg.solve(eye-scaled,eye+scaled)
                    def gbt_B(self,dt):
                        scaled=dt[:,None,None]*self.A[None]/2
                        return torch.linalg.solve(torch.eye(16)[None]-scaled,dt[:,None,None]*self.B[None,:,None]).squeeze(-1)
                layers=[LSSL(d=16,d_model=16,measure='identity',learn=0,dropout=.1,transposed=True) for _ in range(2)]
                for layer in layers:layer.transition=BilinearTransition()
            elif self.name=='s4d':
                from models.s4.s4d import S4D
                layers=[S4D(16,d_state=16,dropout=.1) for _ in range(2)]
            else:
                from models.s4.s4 import S4Block
                options={'mode':'diag','disc':'dss'} if self.name=='dss' else {'mode':'dplr'}
                layers=[S4Block(16,d_state=16,dropout=.1,**options) for _ in range(2)]
            class StateClassifier(nn.Module):
                def __init__(self):
                    super().__init__();self.encoder=nn.Conv1d(c,16,1);self.layers=nn.ModuleList(layers)
                    self.norms=nn.ModuleList([nn.LayerNorm(16) for _ in layers]);self.head=nn.Linear(16,k)
                def forward(self,a):
                    a=self.encoder(a)
                    for layer,norm in zip(self.layers,self.norms):
                        z,_=layer(a);a=norm((a+z).transpose(1,2)).transpose(1,2)
                    return self.head(a.mean(-1))
            self.net=StateClassifier()
        a=torch.tensor(X,dtype=torch.float32);target=torch.tensor(y,dtype=torch.long)
        optimizer=(torch.optim.Adam(self.net.parameters(),lr=.001) if self.name=='suprahyoid2018'
                   else torch.optim.AdamW(self.net.parameters(),lr=.001,weight_decay=.001))
        self.net.train()
        for _ in range(40):
            batches=torch.randperm(len(a)).split(32) if self.name=='suprahyoid2018' else [torch.arange(len(a))]
            for ix in batches:
                optimizer.zero_grad(set_to_none=True);loss=nn.functional.cross_entropy(self.net(a[ix]),target[ix])
                if self.name=='suprahyoid2018':
                    loss=loss+.0001*sum(p.abs().sum() for module in list(self.net)[:-1]
                        if isinstance(module,(nn.Conv1d,nn.Linear)) for p in module.parameters())
                if not torch.isfinite(loss):raise ValueError('nonfinite training loss')
                loss.backward();nn.utils.clip_grad_norm_(self.net.parameters(),1);optimizer.step()
        return self
    def predict(self,X):
        self.net.eval()
        with torch.no_grad():return self.net(torch.tensor(X,dtype=torch.float32)).argmax(1).cpu().numpy()


class AuthorSSLClassifier:
    def __init__(self,name):self.name=name
    def fit(self,X,y):
        seed()
        if self.name=='tloss':
            root=SOURCES/'UnsupervisedScalableRepresentationLearningTimeSeries-master'
            sys.path.insert(0,str(root))
            # The original package discovery calls find_module, removed in
            # Python 3.12. Import the same modules through the current API.
            from types import ModuleType
            for package in ['networks','losses']:
                module=ModuleType(package);module.__path__=[str(root/package)];sys.modules[package]=module
                for source in sorted((root/package).glob('*.py')):
                    if source.stem!='__init__':setattr(module,source.stem,importlib.import_module(package+'.'+source.stem))
            from scikit_wrappers import CausalCNNEncoderClassifier
            self.model=CausalCNNEncoderClassifier(in_channels=X.shape[1],channels=16,depth=3,reduced_size=16,
                        out_channels=32,kernel_size=3,compared_length=50,nb_random_samples=5,
                        batch_size=8,nb_steps=200,lr=.001,penalty=1,early_stopping=None,cuda=False)
            self.model.fit(X.astype('float64'),y)
            return self
        if self.name=='tnc':
            sys.path.insert(0,str(SOURCES/'TNC_representation_learning-master'))
            from tnc.tnc import TNCDataset,Discriminator,epoch_run
            from tnc.models import RnnEncoder
            class Dataset(TNCDataset):
                def __getitem__(self,ind):
                    ind=ind%len(self.time_series)
                    t=int(np.random.randint(2*self.window_size,self.T-2*self.window_size))
                    x=self.time_series[ind]
                    return x[:,t-self.window_size//2:t+self.window_size//2],self._find_neighours(x,t),self._find_non_neighours(x,t),-1
            a=torch.tensor(X,dtype=torch.float32)
            dataset=Dataset(a,mc_sample_size=3,window_size=10,augmentation=1,adf=True)
            loader=torch.utils.data.DataLoader(dataset,batch_size=16,shuffle=True)
            self.encoder=RnnEncoder(hidden_size=16,in_channel=X.shape[1],encoding_size=32,device='cpu')
            discriminator=Discriminator(32,'cpu')
            optimizer=torch.optim.Adam(list(self.encoder.parameters())+list(discriminator.parameters()),lr=.001)
            for _ in range(40):epoch_run(loader,discriminator,self.encoder,'cpu',w=.05,optimizer=optimizer,train=True)
            self.encoder.eval()
            self.head=make_pipeline(StandardScaler(),RidgeClassifier(alpha=1)).fit(self.tnc_transform(X),y)
            return self
        if self.name=='timemae':
            sys.path.insert(0,str(SOURCES/'TimeMAE-main'))
            from model.TimeMAE import TimeMAE
            cfg=SimpleNamespace(d_model=32,attn_heads=4,layers=2,dropout=.2,enable_res_parameter=1,
                 momentum=.99,device='cpu',data_shape=(X.shape[-1],X.shape[1]),wave_length=5,
                 mask_ratio=.6,vocab_size=32,reg_layers=2,num_class=len(np.unique(y)))
            self.encoder=TimeMAE(cfg);self.encoder.copy_weight()
            a=torch.tensor(X.transpose(0,2,1),dtype=torch.float32)
            optimizer=torch.optim.AdamW(self.encoder.parameters(),lr=.001)
            self.encoder.train()
            for _ in range(40):
                (masked,predicted),(tokens,truth)=self.encoder.pretrain_forward(a)
                loss=5*nn.functional.mse_loss(predicted,masked)+nn.functional.cross_entropy(tokens.reshape(-1,32),truth.reshape(-1),label_smoothing=.2)
                optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step();self.encoder.momentum_update()
            self.encoder.eval()
            with torch.no_grad():z=self.encoder(a).numpy()
            self.head=make_pipeline(StandardScaler(),RidgeClassifier(alpha=1)).fit(z,y)
            return self
        if self.name=='timedrl':
            import importlib.util
            sys.path.insert(0,str(SOURCES/'TimeDRL-master'))
            source=SOURCES/'TimeDRL-master/models/_load_encoder.py'
            module=__import__('types').ModuleType('models._load_encoder')
            # This experiment uses its Transformer branch. Avoid eagerly
            # importing all of tsai, which pulls an unrelated pyts GAF API.
            code=source.read_text().replace('from tsai.all import ResBlock, TemporalConvNet','')
            exec(compile(code,str(source),'exec'),module.__dict__)
            sys.modules['models._load_encoder']=module
            from models.TimeDRL import Model
            cfg=SimpleNamespace(C=X.shape[1],patch_len=10,stride=10,enable_channel_independence=False,
                 d_model=32,i_dim=32,T_p=11,dropout=.1,get_i='cls',data_aug='none',
                 encoder_arch='transformer_encoder',n_heads=4,n_layers=2,activation='gelu')
            self.encoder=Model(cfg);a=torch.tensor(X.transpose(0,2,1),dtype=torch.float32)
            optimizer=torch.optim.AdamW(self.encoder.parameters(),lr=.001)
            self.encoder.train()
            for _ in range(40):
                _,_,p1,p2,z1,z2,q1,q2=self.encoder(a)
                reconstruction=.5*(nn.functional.mse_loss(p1,self.encoder.patching(a))+nn.functional.mse_loss(p2,self.encoder.patching(a)))
                contrast=-.5*(nn.functional.cosine_similarity(z1.detach(),q2).mean()+nn.functional.cosine_similarity(z2.detach(),q1).mean())
                loss=reconstruction+contrast
                optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
            self.encoder.eval()
            with torch.no_grad():z=self.encoder(a)[4].numpy()
            self.head=make_pipeline(StandardScaler(),RidgeClassifier(alpha=1)).fit(z,y)
            return self
        sys.path.insert(0,str(SOURCES/'TS-TCC-main'))
        from config_files.HAR_Configs import Config
        from models.model import base_Model
        from models.TC import TC
        from models.loss import NTXentLoss
        from dataloader.augmentations import scaling,jitter
        cfg=Config();cfg.input_channels=X.shape[1];cfg.final_out_channels=32;cfg.num_classes=len(np.unique(y))
        cfg.TC.hidden_dim=32;cfg.TC.timesteps=3;cfg.features_len=15;cfg.batch_size=len(X)
        self.encoder=base_Model(cfg)
        with torch.no_grad():
            a=torch.tensor(X,dtype=torch.float32)
            shape=self.encoder.conv_block3(self.encoder.conv_block2(self.encoder.conv_block1(a))).shape
        self.encoder.logits=nn.Linear(shape[1]*shape[2],cfg.num_classes)
        temporal=TC(cfg,'cpu')
        contrastive=NTXentLoss('cpu',len(X),.2,True)
        opt=torch.optim.Adam(list(self.encoder.parameters())+list(temporal.parameters()),lr=.0003)
        self.encoder.train();temporal.train()
        for _ in range(40):
            weak=torch.tensor(scaling(X,1.1),dtype=torch.float32)
            strong=[]
            for x in X:
                segments=np.array_split(np.arange(x.shape[-1]),int(np.random.randint(1,8)))
                order=np.random.permutation(len(segments));indices=np.concatenate([segments[i] for i in order])
                strong.append(x[:,indices])
            strong=torch.tensor(jitter(np.array(strong),.8),dtype=torch.float32)
            _,f1=self.encoder(weak);_,f2=self.encoder(strong)
            f1=nn.functional.normalize(f1,dim=1);f2=nn.functional.normalize(f2,dim=1)
            l1,z1=temporal(f1,f2);l2,z2=temporal(f2,f1)
            loss=l1+l2+.7*contrastive(z1,z2)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        self.encoder.eval()
        with torch.no_grad():z=self.encoder(a)[1].flatten(1).numpy()
        self.head=make_pipeline(StandardScaler(),RidgeClassifier(alpha=1)).fit(z,y)
        return self
    def predict(self,X):
        if self.name=='tloss':return self.model.predict(X.astype('float64'))
        if self.name=='tnc':return self.head.predict(self.tnc_transform(X))
        if self.name=='timemae':
            with torch.no_grad():z=self.encoder(torch.tensor(X.transpose(0,2,1),dtype=torch.float32)).numpy()
            return self.head.predict(z)
        if self.name=='timedrl':
            with torch.no_grad():z=self.encoder(torch.tensor(X.transpose(0,2,1),dtype=torch.float32))[4].numpy()
            return self.head.predict(z)
        with torch.no_grad():z=self.encoder(torch.tensor(X,dtype=torch.float32))[1].flatten(1).numpy()
        return self.head.predict(z)
    def tnc_transform(self,X):
        a=torch.tensor(X,dtype=torch.float32);n,c,t=a.shape
        windows=a.unfold(-1,10,10).permute(0,2,1,3).reshape(-1,c,10)
        with torch.no_grad():return self.encoder(windows).reshape(n,-1,32).mean(1).numpy()


class DifferentialClassifier:
    def __init__(self,name):self.name=name
    def fit(self,X,y):
        seed();c=X.shape[1];k=len(np.unique(y));name=self.name
        if name=='cde':
            import torchcde
            class Field(nn.Module):
                def __init__(self):
                    super().__init__();self.net=nn.Sequential(nn.Linear(16,32),nn.ReLU(),nn.Linear(32,16*(c+1)),nn.Tanh())
                def forward(self,t,z):return self.net(z).reshape(len(z),16,c+1)
            class Network(nn.Module):
                def __init__(self):
                    super().__init__();self.field=Field();self.initial=nn.Linear(c+1,16);self.head=nn.Linear(16,k)
                def forward(self,x):
                    times=torch.linspace(0,1,x.shape[-1]);a=x.transpose(1,2)
                    a=torch.cat([times.reshape(1,-1,1).expand(len(x),-1,1),a],dim=-1)
                    path=torchcde.LinearInterpolation(torchcde.linear_interpolation_coeffs(a))
                    z0=self.initial(path.evaluate(path.interval[0]))
                    z=torchcde.cdeint(X=path,func=self.field,z0=z0,t=path.interval,adjoint=False,
                                     method='rk4',options={'step_size':1.})
                    return self.head(z[:,-1])
            self.net=Network()
        else:
            sys.path.insert(0,str(SOURCES/'latent_ode-master'))
            from lib.create_latent_ode_model import create_LatentODE_model
            from lib.encoder_decoder import Encoder_z0_ODE_RNN
            from lib.ode_func import ODEFunc
            from lib.diffeq_solver import DiffeqSolver
            if name=='odernn':
                func=ODEFunc(c*2,16,nn.Sequential(nn.Linear(16,16),nn.Tanh(),nn.Linear(16,16)),device=torch.device('cpu'))
                solver=DiffeqSolver(c*2,func,'euler',16)
                encoder=Encoder_z0_ODE_RNN(16,c*2,solver,n_gru_units=16)
                class Network(nn.Module):
                    def __init__(self):
                        super().__init__();self.encoder=encoder;self.head=nn.Linear(16,k)
                    def forward(self,x):
                        a=x.transpose(1,2);a=torch.cat([a,torch.ones_like(a)],dim=-1)
                        _,_,latent,_=self.encoder.run_odernn(a,torch.linspace(0,1,x.shape[-1]),run_backwards=True)
                        return self.head(latent[:,-1].squeeze(0))
                self.net=Network()
            else:
                args=SimpleNamespace(latents=8,poisson=False,units=16,gen_layers=1,rec_dims=16,rec_layers=1,
                                     z0_encoder='odernn',gru_units=16,classif=True,linear_classif=True,
                                     train_classif_w_reconstr=True,dataset='silentlink')
                self.net=create_LatentODE_model(args,c,torch.distributions.Normal(torch.tensor(0.),torch.tensor(1.)),
                                               torch.tensor(.1),torch.device('cpu'),n_labels=k)
        a=torch.tensor(X,dtype=torch.float32);target=torch.tensor(y,dtype=torch.long)
        optimizer=torch.optim.AdamW(self.net.parameters(),lr=.001,weight_decay=.001)
        self.net.train()
        for _ in range(40):
            optimizer.zero_grad(set_to_none=True)
            if name=='latentode':
                data=a.transpose(1,2);times=torch.linspace(0,1,a.shape[-1])
                reconstruction,info=self.net.get_reconstruction(times,data,times,mask=torch.ones_like(data))
                mu,sd,_=info['first_point'];sd=sd.clamp_min(1e-6)
                kl=.5*(mu.square()+sd.square()-1-2*sd.log()).mean()
                loss=nn.functional.cross_entropy(info['label_predictions'].squeeze(0),target)
                loss=loss+nn.functional.mse_loss(reconstruction.squeeze(0),data)+.01*kl
            else:loss=nn.functional.cross_entropy(self.net(a),target)
            if not torch.isfinite(loss):raise ValueError('nonfinite training loss')
            loss.backward();nn.utils.clip_grad_norm_(self.net.parameters(),1);optimizer.step()
        return self
    def predict(self,X):
        self.net.eval();a=torch.tensor(X,dtype=torch.float32)
        with torch.no_grad():
            if self.name=='latentode':
                data=a.transpose(1,2);data=torch.cat([data,torch.ones_like(data)],dim=-1)
                mu,_=self.net.encoder_z0(data,torch.linspace(0,1,a.shape[-1]),run_backwards=True)
                pred=self.net.classifier(mu).squeeze(0)
            else:pred=self.net(a)
            return pred.argmax(1).cpu().numpy()


class ProtoGateClassifier:
    def fit(self,X,y):
        seed();sys.path.insert(0,str(SOURCES/'TALENT-main'))
        from TALENT.model.models.protogate import GatingNet,KNNNet
        from TALENT.model.methods.protogate import ProtoGateMethod
        self.model=GatingNet(X.shape[1],a=1.,sigma=.5,hidden_layer_list=[32]).double()
        helper=ProtoGateMethod.__new__(ProtoGateMethod)
        helper.model=self.model;helper.device=torch.device('cpu');helper.feature_selection=True
        helper.pred_k=3;helper.lam=.001;helper.sigma=.5;helper.a=1.;helper.l1_coef=.0002;helper.pred_coef=1.
        helper.proto_layer=KNNNet(k=3,tau=16)
        self.train_=torch.tensor(X,dtype=torch.float64);self.labels_=torch.nn.functional.one_hot(torch.tensor(y),num_classes=len(np.unique(y)))
        optimizer=torch.optim.AdamW(self.model.parameters(),lr=.1,weight_decay=.00001)
        self.model.train()
        for _ in range(40):
            selected,helper.alpha,_=self.model(self.train_)
            loss=helper.compute_pred_loss(selected,selected,self.labels_,self.labels_)['total']
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        return self
    def predict(self,X):
        from TALENT.model.methods.protogate import proto_predict
        self.model.eval()
        with torch.no_grad():
            selected,_,_=self.model(torch.tensor(X,dtype=torch.float64));neighbors,_,_=self.model(self.train_)
            p,_=proto_predict(selected,neighbors,self.labels_,3)
            return p.argmax(1).numpy()


class FoundationICLClassifier:
    def __init__(self,spec):self.spec=spec
    def fit(self,X,y):
        seed();self.train_=X.astype('float32');self.y_=y.copy()
        if self.spec['cls']=='timee':
            from timee import TimeeClassifier
            self.model=TimeeClassifier.from_pretrained(self.spec['params']['checkpoint'],device='cpu',use_ensemble=True)
        elif self.spec['cls']=='chorustic':self.model=chorus_model()
        elif self.spec['cls']=='tict':self.model=tict_bundle()[0]
        else:
            from tabdpt import TabDPTClassifier
            self.model=TabDPTClassifier(device='cpu',compile=False,use_flash=False,verbose=False,
                                       model_weight_path=self.spec['params']['checkpoint'])
            self.model.fit(self.train_,y)
        return self
    def predict(self,X):
        result=[]
        for x in X:
            if self.spec['cls']=='timee':p,_=self.model.predict(self.train_,self.y_,x[None].astype('float32'))
            elif self.spec['cls']=='chorustic':
                combined=torch.tensor(np.concatenate([self.train_,x[None]]),dtype=torch.float32)[None]
                with torch.no_grad():
                    logits=self.model.task_level_chorus(combined,y_train=torch.tensor(self.y_,dtype=torch.float32)[None],
                        return_logits=True,inference_config=self.model._default_task_level_inference_config(torch.device('cpu')))
                    p=logits[0,:,:len(np.unique(self.y_))].argmax(-1).numpy()
            elif self.spec['cls']=='tict':
                with torch.no_grad():
                    logits=self.model(torch.tensor(self.train_)[None,:,None,:],torch.tensor(self.y_)[None],
                                      torch.tensor(x,dtype=torch.float32)[None,None,None,:],n_class=len(np.unique(self.y_)))
                    p=logits[0].argmax(-1).numpy()
            else:p=self.model.predict(x[None].astype('float32'),n_ensembles=4,seed=SEED)
            result.append(int(p[0]))
        return np.array(result)


class MetricClassifier:
    def __init__(self,name):self.name=name
    def fit(self,X,y):
        seed();self.classes_=np.unique(y)
        self.encoder=nn.Sequential(nn.Conv1d(X.shape[1],16,5,padding=2),nn.ReLU(),
             nn.Conv1d(16,32,5,padding=2),nn.ReLU(),nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Linear(32,16))
        a=torch.tensor(X,dtype=torch.float32);target=torch.tensor(y,dtype=torch.long)
        opt=torch.optim.AdamW(self.encoder.parameters(),lr=.001,weight_decay=.001)
        self.encoder.train()
        for _ in range(40):
            z=nn.functional.normalize(self.encoder(a),dim=-1)
            if self.name=='siamese':
                first=[];second=[];same=[]
                for i,label in enumerate(y):
                    positives=np.flatnonzero((y==label)&(np.arange(len(y))!=i))
                    negatives=np.flatnonzero(y!=label)
                    for candidates,is_same in [(positives,1.),(negatives,0.)]:
                        for j in np.random.choice(candidates,size=2,replace=True):first.append(i);second.append(j);same.append(is_same)
                dist=(z[first]-z[second]).square().sum(-1).clamp_min(1e-8).sqrt()
                same=torch.tensor(same);loss=(same*dist.square()+(1-same)*nn.functional.relu(1-dist).square()).mean()
            else:
                support=[];query=[]
                for label in self.classes_:
                    indices=np.random.permutation(np.flatnonzero(y==label));support.append(indices[:3]);query.extend(indices[3:])
                prototypes=torch.stack([z[indices].mean(0) for indices in support])
                logits=-(z[query,None,:]-prototypes[None,:,:]).square().sum(-1)
                loss=nn.functional.cross_entropy(logits,target[query])
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        self.encoder.eval()
        with torch.no_grad():
            z=nn.functional.normalize(self.encoder(a),dim=-1)
            self.prototypes_=torch.stack([z[target==label].mean(0) for label in self.classes_])
        return self
    def predict(self,X):
        with torch.no_grad():
            z=nn.functional.normalize(self.encoder(torch.tensor(X,dtype=torch.float32)),dim=-1)
            distances=(z[:,None,:]-self.prototypes_[None,:,:]).square().sum(-1)
            return self.classes_[distances.argmin(1).numpy()]


class CachedTrainTSFresh:
    """Independent raw feature cache, followed by train-only imputation."""
    def __init__(self,default_fc_parameters='efficient',n_jobs=1):
        self.default_fc_parameters=default_fc_parameters;self.n_jobs=n_jobs
    def raw(self,X):
        import hashlib,os
        from aeon.transformations.collection.feature_based import TSFresh
        cache=ROOT/'reports/model_benchmark_20261105/feature_cache/tdmvdc';cache.mkdir(exist_ok=True)
        rows=[]
        for x in X:
            key=hashlib.sha256(np.asarray(x,dtype='float64').tobytes()+self.default_fc_parameters.encode()).hexdigest()
            path=cache/(key+'.npy')
            if path.exists():row=np.load(path,allow_pickle=False)
            else:
                extractor=TSFresh(default_fc_parameters=self.default_fc_parameters,n_jobs=1,
                                  disable_progressbar=True,impute_function=lambda frame:frame)
                extractor.fit(x[None]);row=np.array(extractor.transform(x[None])[0],dtype=float,copy=True)
                row[~np.isfinite(row)]=np.nan
                tmp=path.with_suffix('.'+str(os.getpid())+'.tmp')
                with open(tmp,'wb') as f:np.save(f,row,allow_pickle=False)
                tmp.replace(path)
            rows.append(row)
        return np.stack(rows)
    def fit(self,X,y=None):
        from sklearn.impute import SimpleImputer
        self.imputer_=SimpleImputer(strategy='median',keep_empty_features=True).fit(self.raw(X));return self
    def transform(self,X):return self.imputer_.transform(self.raw(X))


class MultiStageTabularClassifier:
    def __init__(self,name):self.name=name
    def fit(self,X,y):
        seed();sys.path.insert(0,str(SOURCES/'TALENT-main'));k=len(np.unique(y))
        if self.name=='ptarl':
            from TALENT.model.models.ptarl import PTARL
            from TALENT.model.lib.ptarl.utils import run_one_epoch,generate_topic
            a=torch.tensor(X,dtype=torch.float64);target=torch.tensor(y,dtype=torch.long)
            dataset=torch.utils.data.TensorDataset(a,target);dataset.X_num=a;dataset.X_cat=None
            loader=torch.utils.data.DataLoader(dataset,batch_size=len(X),shuffle=False)
            centers=np.zeros((5,1));config={'training':{'lr':.0001,'weight_decay':.0002}}
            for stage in ['mlp','mlp_ot']:
                self.model=PTARL(X.shape[1],stage,k,None,5,centers,[32,32],.2,8,True).double()
                opt=torch.optim.AdamW(self.model.parameters(),lr=.0001,weight_decay=.0002)
                self.model.train()
                for _ in range(40):
                    loss=run_one_epoch(self.model,loader,nn.functional.cross_entropy,stage,config,True,.25,.25,.25,True,opt)
                    if not np.isfinite(loss):raise ValueError('nonfinite PTaRL loss')
                self.model.eval()
                if stage=='mlp':centers=generate_topic(self.model,loader,5)
            return self
        from TALENT.model.models.grownet import MLP_2HL
        a=torch.tensor(X,dtype=torch.float32);self.forests=[]
        for label in range(k):
            target=torch.tensor(y==label,dtype=torch.float32);signed=2*target-1;models=[]
            for stage in range(4):
                model=MLP_2HL.get_model(stage,SimpleNamespace(feat_d=X.shape[1],hidden_d=32,dim_out=1,sparse=False))
                models.append(model);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
                model.train()
                for _ in range(10):
                    with torch.no_grad():lower,previous=self.forward_forest(models[:-1],a)
                    if previous is None:previous=torch.zeros(len(a))
                    margin=(signed*previous).clamp(-15,15);prob=torch.sigmoid(margin)
                    hessian=(prob*(1-prob)).clamp_min(1e-4);residual=signed*(1+torch.exp(-margin))
                    _,update=model(a,lower);loss=(hessian*(.1*update.reshape(-1)-residual).square()).mean()
                    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if stage:
                    opt=torch.optim.AdamW([p for m in models for p in m.parameters()],lr=.001,weight_decay=.001)
                    for _ in range(2):
                        _,logits=self.forward_forest(models,a)
                        loss=nn.functional.binary_cross_entropy_with_logits(logits,target)
                        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            for model in models:model.eval()
            self.forests.append(models)
        return self
    @staticmethod
    def forward_forest(models,a):
        lower=None;logits=None
        for model in models:
            lower,update=model(a,lower);update=.1*update.reshape(-1)
            logits=update if logits is None else logits+update
        return lower,logits
    def predict(self,X):
        with torch.no_grad():
            if self.name=='ptarl':return self.model(torch.tensor(X,dtype=torch.float64),None)[0].argmax(1).numpy()
            a=torch.tensor(X,dtype=torch.float32)
            logits=torch.stack([self.forward_forest(models,a)[1] for models in self.forests],dim=1)
            return logits.argmax(1).numpy()


class MRMRClassifier:
    """Greedy MI relevance minus mean MI redundancy, fitted on training data."""
    def fit(self,X,y):
        from sklearn.feature_selection import mutual_info_classif,mutual_info_regression
        from sklearn.neural_network import MLPClassifier
        relevance=mutual_info_classif(X,y,random_state=SEED,n_neighbors=3)
        redundancy=np.array([mutual_info_regression(X,X[:,j],random_state=SEED,n_neighbors=3) for j in range(X.shape[1])])
        selected=[]
        for _ in range(min(12,X.shape[1])):
            scores=relevance.copy()
            if selected:scores-=redundancy[selected].mean(axis=0)
            scores[selected]=-np.inf;selected.append(int(scores.argmax()))
        self.selected_=selected
        self.model=MLPClassifier(hidden_layer_sizes=(16,),alpha=.01,solver='lbfgs',max_iter=500,random_state=SEED)
        self.model.fit(X[:,self.selected_],y);return self
    def predict(self,X):return self.model.predict(X[:,self.selected_])
