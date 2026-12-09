"""CPU JAX adapter for the published S5SSM module."""
import sys
import numpy as np
from model_benchmark_registry import ROOT,SEED


class S5Classifier:
    def fit(self,X,y):
        import jax
        import jax.numpy as jnp
        import optax
        from flax import linen as nn
        # The original annotation predates jax.Array; this changes no tensors.
        if not hasattr(jnp,'DeviceArray'):jnp.DeviceArray=jax.Array
        sys.path.insert(0,str(ROOT/'.benchmark-sources/S5-main'))
        from s5.ssm import S5SSM
        from s5.ssm_init import make_DPLR_HiPPO
        eigen,_,_,V,_=make_DPLR_HiPPO(16)
        eigen=eigen[:8];V=V[:,:8];Vinv=V.conj().T;k=len(np.unique(y))
        BatchSSM=nn.vmap(S5SSM,in_axes=0,out_axes=0,variable_axes={'params':None},split_rngs={'params':False})
        class Network(nn.Module):
            @nn.compact
            def __call__(self,x):
                x=nn.Dense(16)(x)
                for _ in range(2):
                    z=BatchSSM(H=16,P=8,Lambda_re_init=eigen.real,Lambda_im_init=eigen.imag,V=V,Vinv=Vinv,
                        C_init='lecun_normal',discretization='zoh',dt_min=.001,dt_max=.1,
                        conj_sym=True,clip_eigs=True,bidirectional=False)(x)
                    x=nn.LayerNorm()(x+nn.gelu(z))
                return nn.Dense(k)(x.mean(1))
        self.model=Network();a=jnp.asarray(X.transpose(0,2,1),dtype=jnp.float32);target=jnp.asarray(y,dtype=jnp.int32)
        self.params=self.model.init(jax.random.PRNGKey(SEED),a)['params']
        optimizer=optax.adamw(.001,weight_decay=.001);state=optimizer.init(self.params)
        def objective(params):
            logits=self.model.apply({'params':params},a)
            return optax.softmax_cross_entropy_with_integer_labels(logits,target).mean()
        @jax.jit
        def update(params,state):
            loss,grad=jax.value_and_grad(objective)(params)
            updates,state=optimizer.update(grad,state,params)
            return optax.apply_updates(params,updates),state,loss
        for _ in range(40):
            self.params,state,loss=update(self.params,state)
            if not np.isfinite(float(loss)):raise ValueError('nonfinite S5 loss')
        return self
    def predict(self,X):
        import jax.numpy as jnp
        logits=self.model.apply({'params':self.params},jnp.asarray(X.transpose(0,2,1),dtype=jnp.float32))
        return np.asarray(logits.argmax(-1))
