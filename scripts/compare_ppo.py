"""Independent float64 autograd reference for the Rust PPO optimizer."""
import numpy as np
import torch
from embuddies._native import RustPpo
from embuddies.learn import network

torch.set_num_threads(1)
d,n,T=3,8,32
trainer=RustPpo(d,n,T,9)
pi,vf=network(d,d).double(),network(d,1).double()


def weights(net,raw=None):
    offset=0
    chunks=[]
    with torch.no_grad():
        for layer in net:
            if not isinstance(layer,torch.nn.Linear):
                continue
            rows,cols=layer.weight.shape
            end=offset+rows*(cols+1)
            if raw is not None:
                m=torch.tensor(raw[offset:end],dtype=torch.float64).reshape(rows,cols+1)
                layer.weight.copy_(m[:,:cols])
                layer.bias.copy_(m[:,cols])
            offset=end
            chunks.append(torch.cat((layer.weight,layer.bias[:,None]),1).numpy().ravel())
    return np.concatenate(chunks)


def actor():
    return np.frombuffer(trainer.checkpoint(),dtype="<f8",offset=9)


weights(pi,actor())
weights(vf,trainer.critic_weights())
params=list(pi.parameters())+list(vf.parameters())
optim=torch.optim.Adam(params,lr=.003)
rng=np.random.default_rng(28)
for iteration in range(3):
    std=.32-.03*iteration
    x=rng.uniform(-.7,.7,(T,n,3*d))
    r=rng.normal(size=(T,n))
    actions=[]
    for row,rew in zip(x,r):
        actions.append(trainer.act(row.ravel().tolist(),std))
        trainer.reward(rew.tolist())
    s=torch.tensor(x.reshape(n*T,-1))
    z=torch.tensor(np.arctanh(actions).reshape(n*T,d))
    with torch.no_grad():
        old=torch.distributions.Normal(pi(s),std).log_prob(z).sum(-1)
        v=vf(s).reshape(T,n)
        adv=torch.zeros_like(v)
        gae=nxt=torch.zeros_like(v[0])
        for t in reversed(range(T)):
            gae=torch.tensor(r[t])+.97*nxt-v[t]+.97*.95*gae
            adv[t]=gae
            nxt=v[t]
        value=(adv+v).flatten()
        adv=((adv-adv.mean())/(adv.std()+1e-8)).flatten()
    clipped=0
    for _ in range(4):
        ratio=(torch.distributions.Normal(pi(s),std).log_prob(z).sum(-1)-old).exp()
        clipped+=int((abs(ratio-1)>.2).sum())
        loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()+.5*(vf(s).flatten()-value).square().mean()
        optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,.5)
        optim.step()
    stats=trainer.update(.003)
    assert clipped>0 and stats[3]==clipped/(4*n*T)
    for model,raw in [(pi,actor()),(vf,trainer.critic_weights())]:
        diff=max(abs(weights(model)-raw))
        print(iteration,clipped,diff)
        assert diff<1e-8
