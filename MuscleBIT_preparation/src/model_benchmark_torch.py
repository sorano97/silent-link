"""Small fixed classifiers; explicitly adaptations, not paper replications."""
import importlib
import inspect
import math
import numpy as np
import torch
from torch import nn
from model_benchmark_registry import SEED


class ImageNet(nn.Module):
    def __init__(self,c,k):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(c,16,3,padding=1),nn.ReLU(),nn.AvgPool2d(2),
                               nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(32,k))
    def forward(self,x):return self.net(x)


class Recurrent(nn.Module):
    def __init__(self,c,k,kind,width=32):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv1d(c,16,5,padding=2),nn.ReLU()) if kind.startswith('cnn_') else nn.Identity()
        module=nn.LSTM if 'lstm' in kind else nn.GRU
        self.rnn=module(16 if kind.startswith('cnn_') else c,width,batch_first=True,bidirectional=kind.startswith('bi'))
        self.fc=nn.Linear(width*(2 if kind.startswith('bi') else 1),k)
    def forward(self,x):
        z=self.conv(x).transpose(1,2)
        z,_=self.rnn(z)
        return self.fc(z.mean(1))


class CausalBlock(nn.Module):
    def __init__(self,c,out,dilation):
        super().__init__();self.pad=2*dilation
        self.conv=nn.Conv1d(c,out,3,padding=self.pad,dilation=dilation)
        self.skip=nn.Conv1d(c,out,1) if c!=out else nn.Identity()
    def forward(self,x):return torch.relu(self.conv(x)[:,:,:-self.pad]+self.skip(x))


class TemporalNet(nn.Module):
    def __init__(self,c,k,arch,width=32):
        super().__init__()
        if arch=='tcn':self.encoder=nn.Sequential(CausalBlock(c,width,1),CausalBlock(width,width,2),CausalBlock(width,width,4))
        else:self.encoder=nn.Sequential(nn.Conv1d(c,width,7,padding=3),nn.ReLU(),nn.Conv1d(width,width,5,padding=2),nn.ReLU())
        self.head=nn.Linear(width,k)
    def forward(self,x):return self.head(self.encoder(x).mean(-1))


class ConformerBlock(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.ff1=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d*2),nn.SiLU(),nn.Linear(d*2,d))
        self.norm=nn.LayerNorm(d);self.att=nn.MultiheadAttention(d,4,batch_first=True,dropout=.1)
        self.cnorm=nn.LayerNorm(d)
        self.conv=nn.Sequential(nn.Conv1d(d,d*2,1),nn.GLU(dim=1),nn.Conv1d(d,d,9,padding=4,groups=d),nn.BatchNorm1d(d),nn.SiLU(),nn.Conv1d(d,d,1))
        self.ff2=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d*2),nn.SiLU(),nn.Linear(d*2,d))
        self.out=nn.LayerNorm(d)
    def forward(self,x):
        x=x+.5*self.ff1(x);z=self.norm(x);a,_=self.att(z,z,z,need_weights=False);x=x+a
        x=x+self.conv(self.cnorm(x).transpose(1,2)).transpose(1,2)
        return self.out(x+.5*self.ff2(x))


class AttentionNet(nn.Module):
    def __init__(self,c,k,t,arch,width=32):
        super().__init__();self.project=nn.Linear(c,width)
        self.encoder=ConformerBlock(width) if arch=='conformer' else nn.TransformerEncoder(nn.TransformerEncoderLayer(width,4,width*2,dropout=.1,batch_first=True),num_layers=2,enable_nested_tensor=False)
        pos=torch.arange(t)[:,None];denom=torch.exp(torch.arange(0,width,2)*(-math.log(10000)/width))
        pe=torch.zeros(t,width);pe[:,0::2]=torch.sin(pos*denom);pe[:,1::2]=torch.cos(pos*denom)
        self.register_buffer('pos',pe[None]);self.fc=nn.Linear(width,k)
    def forward(self,x):return self.fc(self.encoder(self.project(x.transpose(1,2))+self.pos).mean(1))


class EEGNet(nn.Module):
    def __init__(self,c,k):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(1,8,(1,32),padding='same',bias=False),nn.BatchNorm2d(8),
            nn.Conv2d(8,16,(c,1),groups=8,bias=False),nn.BatchNorm2d(16),nn.ELU(),nn.AvgPool2d((1,4)),nn.Dropout(.25),
            nn.Conv2d(16,16,(1,16),padding='same',groups=16,bias=False),nn.Conv2d(16,16,1,bias=False),
            nn.BatchNorm2d(16),nn.ELU(),nn.AvgPool2d((1,8)),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(16,k))
    def forward(self,x):return self.net(x[:,None])


class GraphNet(nn.Module):
    def __init__(self,c,k,kind):
        super().__init__()
        from torch_geometric.nn import GCNConv,GATConv,SAGEConv,GINConv
        self.encoder=nn.Sequential(nn.Conv1d(1,16,7,padding=3),nn.ReLU(),nn.AdaptiveAvgPool1d(1),nn.Flatten())
        def layer():
            if kind=='gcn':return GCNConv(16,16)
            if kind=='gat':return GATConv(16,16,heads=1)
            if kind=='sage':return SAGEConv(16,16)
            return GINConv(nn.Sequential(nn.Linear(16,16),nn.ReLU(),nn.Linear(16,16)))
        self.g1=layer();self.g2=layer();self.fc=nn.Linear(16,k);self.c=c
    def forward(self,x):
        n,c,t=x.shape
        z=self.encoder(x.reshape(n*c,1,t))
        pairs=torch.cartesian_prod(torch.arange(c),torch.arange(c)).T
        edges=torch.cat([pairs+i*c for i in range(n)],dim=1).to(x.device)
        z=torch.relu(self.g1(z,edges));z=torch.relu(self.g2(z,edges))
        return self.fc(z.reshape(n,c,16).mean(1))


class SpikingCNN(nn.Module):
    def __init__(self,c,k):
        super().__init__()
        import snntorch as snn
        from snntorch import surrogate
        self.encoder=nn.Sequential(nn.Conv1d(c,16,5,padding=2),nn.ReLU(),nn.AdaptiveAvgPool1d(1),nn.Flatten())
        self.lif=snn.Leaky(beta=.9,spike_grad=surrogate.fast_sigmoid());self.fc=nn.Linear(16,k)
    def forward(self,x):
        mem=x.new_zeros((len(x),16));total=x.new_zeros((len(x),self.fc.out_features))
        for frame in x.chunk(20,dim=-1):
            spk,mem=self.lif(self.encoder(frame),mem);total=total+self.fc(spk)
        return total/20


class TorchClassifier:
    def __init__(self,spec):self.spec=spec
    def fit(self,X,y):
        torch.set_num_threads(1)
        torch.manual_seed(SEED);np.random.seed(SEED)
        self.classes_=np.unique(y);k=len(self.classes_);shape=X.shape
        self.scaling_=None
        if X.ndim==2:
            self.scaling_=(X.mean(0),np.maximum(X.std(0),1e-6))
            X=(X-self.scaling_[0])/self.scaling_[1]
        arch=self.spec['cls'];width=self.spec['params'].get('width',32)
        if self.spec['kind']=='tsai':
            mod,name=arch.rsplit('.',1);cls=getattr(importlib.import_module(mod),name)
            signature=inspect.signature(cls).parameters
            kw={'c_in':shape[1],'c_out':k}
            if 'seq_len' in signature or name=='MLSTM_FCN':kw['seq_len']=shape[-1]
            if name=='MLSTM_FCN':kw['hidden_size']=32
            for key,value in [('d_model',32),('n_heads',4),('n_layers',2),('d_ff',64),('depth',2),('hidden_size',32)]:
                if key in signature:kw[key]=value
            if name=='PatchTST':kw.update(revin=False)
            kw.update(self.spec['params'].get('architecture',{}))
            self.net=cls(**kw)
            if name=='PatchTST':
                self.net.model.head=nn.Sequential(nn.Flatten(1),nn.Linear(shape[1]*self.net.model.head_nf,k))
        elif arch=='mlp':self.net=nn.Sequential(nn.Linear(shape[1],32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,k))
        elif arch=='selu':self.net=nn.Sequential(nn.Linear(shape[1],32),nn.SELU(),nn.AlphaDropout(.1),nn.Linear(32,32),nn.SELU(),nn.AlphaDropout(.1),nn.Linear(32,k))
        elif arch in ['gcn','gat','sage','gin']:self.net=GraphNet(shape[1],k,arch)
        elif arch=='spike':self.net=SpikingCNN(shape[1],k)
        elif arch=='image':self.net=ImageNet(shape[1],k)
        elif arch in ['lstm','bilstm','gru','bigru','cnn_lstm','cnn_gru']:self.net=Recurrent(shape[1],k,arch,width)
        elif arch in ['transformer','conformer']:self.net=AttentionNet(shape[1],k,shape[-1],arch,width)
        elif arch=='eegnet':self.net=EEGNet(shape[1],k)
        else:self.net=TemporalNet(shape[1],k,arch,width)
        self.net=self.net.float().cpu()
        x=torch.as_tensor(np.ascontiguousarray(X),dtype=torch.float32)
        target=torch.as_tensor(y,dtype=torch.long)
        optimizer=torch.optim.AdamW(self.net.parameters(),lr=.001,weight_decay=.001)
        self.net.train()
        for epoch in range(self.spec['params'].get('epochs',40)):
            optimizer.zero_grad(set_to_none=True)
            pred=self.net(x)
            if not isinstance(pred,torch.Tensor) or pred.shape!=(len(y),k):
                raise ValueError(f'not a classification output: {type(pred)} {getattr(pred,"shape",None)}')
            loss=nn.functional.cross_entropy(pred,target)
            if not torch.isfinite(loss):raise ValueError('nonfinite training loss')
            loss.backward();nn.utils.clip_grad_norm_(self.net.parameters(),1.0);optimizer.step()
        self.training_loss_=float(loss.detach());return self
    def predict(self,X):
        self.net.eval()
        if self.scaling_ is not None:X=(X-self.scaling_[0])/self.scaling_[1]
        with torch.no_grad():p=self.net(torch.as_tensor(np.ascontiguousarray(X),dtype=torch.float32)).argmax(1).numpy()
        return self.classes_[p]
