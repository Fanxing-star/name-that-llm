import numpy as np
import torch
from torch import nn

def word_signals(a,b,off):
    def channels(d):
        lp,h,sq,r=d.T
        z=np.clip((lp+h)/np.sqrt(np.maximum(sq-h*h,.05)),-6,6)
        return np.column_stack([lp/4,h/3,(lp+h)/3,np.log1p(r)/3,z,r==0,r<5,np.exp(lp),np.sqrt(np.maximum(0,sq-h*h))/2])
    x,y=channels(a),channels(b)
    u=np.column_stack([x,y,x-y,np.abs(x-y),np.sign(x-y)])
    out=np.zeros((len(off)-1,384,u.shape[1]+2),np.float32)
    for i,(l,r) in enumerate(zip(off,off[1:])):
        n=r-l
        out[i,:n,:-2]=u[l:r]
        out[i,:n,-2]=np.linspace(-1,1,n)
        out[i,:n,-1]=1
    return out

class Readout(nn.Module):
    def __init__(self,width,target=3):
        super().__init__()
        self.transform=nn.Sequential(nn.Linear(width,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU())
        self.head=nn.Sequential(nn.LayerNorm(64),nn.Dropout(.18),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,target))
    def forward(self,z):
        mask=z[:,:,-1:]
        act=self.transform(z)*mask
        n=mask.sum(1).clamp(min=1)
        mean=act.sum(1)/n
        sd=(((act-mean[:,None]).square()*mask).sum(1)/n+1e-6).sqrt()
        return self.head(torch.cat([mean,sd],1))

def neural_vote(features,labels,query,seed,epochs=18):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(seed)
    xx=torch.as_tensor(features,device=device)
    yy=torch.as_tensor(labels,dtype=torch.long,device=device)
    n_classes=int(labels.max())+1
    model=Readout(xx.shape[2],n_classes).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0025)
    weights=torch.bincount(yy).float().reciprocal()
    for epoch in range(epochs):
        for i in torch.randperm(len(labels),device=device).split(96):
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(model(xx[i]),yy[i],weight=weights)
            loss.backward()
            opt.step()
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(batch) for batch in torch.as_tensor(query,device=device).split(128)]).cpu().numpy()
