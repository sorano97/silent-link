"""Additional author SSL objectives, fitted only within an outer training fold."""
import sys
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier
from model_benchmark_extra import SOURCES,seed


def augment(x):
    weak=x*np.random.normal(2.,1.1,size=(len(x),1,x.shape[-1]))
    strong=[]
    for sample in x:
        pieces=np.array_split(np.arange(sample.shape[-1]),int(np.random.randint(1,8)))
        indices=np.concatenate([pieces[i] for i in np.random.permutation(len(pieces))])
        strong.append(sample[:,indices])
    return torch.tensor(weak,dtype=torch.float32),torch.tensor(np.array(strong)+np.random.normal(0,.8,size=x.shape),dtype=torch.float32)


class SSLMoreClassifier:
    def __init__(self,name):self.name=name
    def fit(self,X,y):
        seed()
        if self.name=='catcc':self.fit_catcc(X,y)
        elif self.name=='tfc':self.fit_tfc(X,y)
        elif self.name=='simmtm':self.fit_simmtm(X,y)
        elif self.name=='timesiam':self.fit_timesiam(X,y)
        elif self.name=='timesurl':self.fit_timesurl(X,y)
        else:raise ValueError(self.name)
        self.model.eval()
        self.head=make_pipeline(StandardScaler(),RidgeClassifier(alpha=1)).fit(self.transform(X),y)
        return self
    def fit_catcc(self,X,y):
        sys.path.insert(0,str(SOURCES/'CA-TCC-main'))
        from config_files.HAR_Configs import Config
        from models.model import base_Model
        from models.TC import TC
        from models.loss import NTXentLoss,SupConLoss
        cfg=Config();cfg.input_channels=X.shape[1];cfg.final_out_channels=32
        cfg.TC.hidden_dim=32;cfg.TC.timesteps=3;cfg.features_len=15;cfg.num_classes=len(np.unique(y))
        self.model=base_Model(cfg);temporal=TC(cfg,'cpu');a=torch.tensor(X,dtype=torch.float32)
        opt=torch.optim.Adam(list(self.model.parameters())+list(temporal.parameters()),lr=.0003)
        contrast=NTXentLoss('cpu',len(X),.2,True)
        for _ in range(40):
            self.model.train();temporal.train();w,s=augment(X)
            f1=nn.functional.normalize(self.model(w)[1],dim=1);f2=nn.functional.normalize(self.model(s)[1],dim=1)
            l1,z1=temporal(f1,f2);l2,z2=temporal(f2,f1)
            loss=l1+l2+.7*contrast(z1,z2)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        support=np.concatenate([np.random.permutation(np.flatnonzero(y==label))[:2] for label in np.unique(y)])
        target=torch.tensor(y,dtype=torch.long)
        opt=torch.optim.Adam(self.model.parameters(),lr=.0003)
        for _ in range(40):
            self.model.train();loss=nn.functional.cross_entropy(self.model(a[support])[0],target[support])
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        self.model.eval()
        with torch.no_grad():pseudo=self.model(a)[0].argmax(1)
        pseudo[support]=target[support]
        opt=torch.optim.Adam(list(self.model.parameters())+list(temporal.parameters()),lr=.0003)
        supervised=SupConLoss('cpu')
        for _ in range(40):
            self.model.train();temporal.train();w,s=augment(X)
            f1=nn.functional.normalize(self.model(w)[1],dim=1);f2=nn.functional.normalize(self.model(s)[1],dim=1)
            l1,z1=temporal(f1,f2);l2,z2=temporal(f2,f1)
            loss=.01*(l1+l2)+.1*supervised(torch.stack([z1,z2],dim=1),pseudo)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    def fit_tfc(self,X,y):
        sys.path.insert(0,str(SOURCES/'TFC-pretraining-main/code/TFC'))
        from model import TFC
        from loss import NTXentLoss_poly
        self.model=TFC(SimpleNamespace(TSlength_aligned=X.shape[-1]))
        flat=X.reshape(-1,1,X.shape[-1]);a=torch.tensor(flat,dtype=torch.float32)
        freq=torch.fft.fft(a,dim=-1).abs()
        criterion=NTXentLoss_poly('cpu',len(flat),.2,True)
        optimizer=torch.optim.Adam(self.model.parameters(),lr=.0003)
        self.model.train()
        for _ in range(40):
            aug=a+torch.randn_like(a)*.1
            freq_aug=freq*(torch.rand_like(freq)>.1)
            ht,zt,hf,zf=self.model(a,freq)
            hat,zat,haf,zaf=self.model(aug,freq_aug)
            loss=.2*(criterion(ht,hat)+criterion(hf,haf))+criterion(zt,zf)
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
    def fit_simmtm(self,X,y):
        sys.path.insert(0,str(SOURCES/'SimMTM-main/SimMTM_Classification/code'))
        from model import TFC
        from utils.augmentations import data_transform_masked4cl
        cfg=SimpleNamespace(input_channels=X.shape[1],kernel_size=8,stride=1,dropout=.35,
                            final_out_channels=32,CNNoutput_channel=15)
        args=SimpleNamespace(training_mode='pre_train',temperature=.2,positive_nums=2)
        self.model=TFC(cfg,args)
        dimension=32*15;self.model.head=nn.Linear(dimension,X.shape[1]*X.shape[-1])
        a=torch.tensor(X,dtype=torch.float32)
        optimizer=torch.optim.Adam(self.model.parameters(),lr=.0003)
        self.model.train()
        for _ in range(40):
            masked,_=data_transform_masked4cl(a,.5,3,2)
            loss,_,_=self.model(torch.cat([a,masked],0),pretrain=True)
            if not torch.isfinite(loss):raise ValueError('nonfinite SimMTM loss')
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
    def transform(self,X):
        a=torch.tensor(X,dtype=torch.float32)
        with torch.no_grad():
            if self.name=='catcc':return self.model(a)[1].flatten(1).numpy()
            if self.name=='simmtm':return self.model(a)[0].numpy()
            if self.name=='timesiam':
                representations=[]
                for half in [a[:,:,:50],a[:,:,50:]]:
                    values,_mu,_sd=self.model.norm(half.transpose(1,2).clone())
                    patches,c,_=self.model.patch_embedding(values.transpose(1,2))
                    patches=patches+self.model.token_0
                    z,_=self.model.encoder(patches,attn_mask=None)
                    representations.append(z.mean(1).reshape(len(a),-1))
                return torch.cat(representations,dim=1).numpy()
            if self.name=='timesurl':return self.model.encode(self.timesurl_data(X),encoding_window='full_series')
            result=[]
            # Preserve the author's transformer tensor convention during SSL.
            # Frozen probe features are computed independently for every channel
            # and example, so no other held-out case can change a prediction.
            for sample in a:
                channels=[]
                for channel in sample:
                    value=channel[None,None];_,zt,_,zf=self.model(value,torch.fft.fft(value,dim=-1).abs())
                    channels.append(torch.cat([zt,zf],dim=-1).flatten())
                result.append(torch.cat(channels))
            return torch.stack(result).numpy()
    def predict(self,X):return self.head.predict(self.transform(X))
    def fit_timesiam(self,X,y):
        sys.path.insert(0,str(SOURCES/'TimeSiam-main'))
        from models.PatchTST import Model
        cfg=SimpleNamespace(task_name='timesiam',seq_len=50,pred_len=50,stride=10,patch_len=10,
             lineage_tokens=1,current_token=True,d_model=32,d_ff=64,n_heads=4,e_layers=2,d_layers=1,
             dropout=.1,head_dropout=.0,output_attention=False,factor=1,activation='gelu')
        self.model=Model(cfg);a=torch.tensor(X.transpose(0,2,1),dtype=torch.float32)
        opt=torch.optim.Adam(self.model.parameters(),lr=.001)
        for _ in range(40):
            self.model.train();past=a[:,:50];current=a[:,50:]
            mask=torch.rand_like(current)>.5;masked=current*mask
            pred=self.model(past,None,masked,None,segment=torch.zeros(len(a),dtype=torch.long),mask=mask)
            loss=nn.functional.mse_loss(pred[~mask],current[~mask])
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    @staticmethod
    def timesurl_data(X):
        a=X.transpose(0,2,1).astype('float32')
        t=np.linspace(0,1,a.shape[1],dtype='float32').reshape(1,-1,1)
        return {'x':np.concatenate([a,np.broadcast_to(t,(len(a),a.shape[1],1))],axis=-1),'mask':np.ones_like(a)}
    def fit_timesurl(self,X,y):
        directory=SOURCES/'TimesURL-main/src';sys.path.insert(0,str(directory))
        source=directory/'timesurl.py';module=__import__('types').ModuleType('timesurl_cpu')
        code=source.read_text().replace('torch.cuda.FloatTensor','torch.FloatTensor')
        exec(compile(code,str(source),'exec'),module.__dict__)
        args=SimpleNamespace(batch_size=8,mask_ratio_per_seg=.15,segment_num=1,lmd=1.)
        self.model=module.TimesURL(input_dims=X.shape[1],output_dims=32,hidden_dims=16,depth=3,
                                  device='cpu',batch_size=8,args=args)
        self.model.fit(self.timesurl_data(X),n_iters=200,verbose=False,is_scheduler=False)
        self.model.eval=lambda:self.model.net.eval()
