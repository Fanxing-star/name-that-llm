from v8_final import *
from scipy.special import logsumexp,softmax
V=Path('runs/v9')
start8=candidate+.0875*(deep[1]-deep[0])
def mask(mat,k=5):
    s=apply_marks(mat,t,c)
    top=np.sort(s,axis=1)
    return (np.argsort(-s,axis=1).argsort(1)[:,9:11].min(1)<k)[:,None]*(1-.25*np.minimum(top[:,-1]-top[:,-2],1)[:,None])
joint=np.load(B/'joint.npy')
def native(mat,delta=joint,k=5):
    return mat+.55*delta*mask(mat,k)
v8=native(start8)
def batch(seed=0):
    if not seed:return samples
    rng=np.random.default_rng(seed)
    return np.array([np.concatenate([rng.choice(r,2,replace=False) for r in rows]) for _ in range(40)])
class Suite:
    def __init__(self,seed=0,strict=False):
        ix=batch(seed)
        self.ix=ix
        self.ys=y[ix]
        self.ww=1/np.take_along_axis(np.array([np.bincount(v,minlength=18) for v in self.ys]),self.ys,axis=1)/18/40
        S=(terms@terms.T).toarray()
        np.fill_diagonal(S,-1)
        if strict:S[fid[:,None]!=fid[None,:]]=-1
        nei=[];trust=[]
        for j in ix:
            v=S[np.ix_(j,j)]
            k=v.argmax(1)
            nei.append(j[k])
            trust.append((k[k]==np.arange(len(j)))*v.max(1))
        self.other=np.stack(nei)
        self.conf=np.stack(trust)
    def calc(self,scores,floor=.15,ps=.25,contrast=.5,lda=.16,temperature=5):
        a=apply_marks(scores,t,c)
        x=a[self.ix].copy()
        keep=self.conf>=floor
        ix=self.ix[keep];j=self.other[keep]
        unique,pair,rev=np.unique(np.stack([ix,j],1),axis=0,return_inverse=True,return_counts=True)
        m,n=unique.T
        def first(m,n):
            return a[m]+ps*np.log1p(-np.minimum(.999,softmax(temperature*a[n],1)))+contrast*(q[m]-q[n])
        r=first(m,n)
        d=proj[fid[m],m]-proj[fid[m],n]
        e=.5*(d[:,:,None]-d[:,None,:])-.25*cost[m]
        partner=5*first(n,m)[:,None,:]
        correction=logsumexp(partner+e,axis=2)-logsumexp(partner,axis=2)
        r+=lda*np.clip(correction,-3,3)
        x[keep]=r[pair]
        pred=x.argmax(2)
        return float(np.sum((self.ys==pred)*self.ww)),pred
suite=Suite()
ref=suite.calc(v8)
assert abs(ref[0]-.702869755164687)<1e-7,ref[0]
def report(name,mat,change,timing='',**kw):
    start=time.perf_counter()
    score,pred=suite.calc(mat,**kw)
    assess(name,mat,change,timing+f' cached replay {time.perf_counter()-start:.3f}s',sampled=pred)
    return score
if __name__=='__main__':
    for tag in ['tri','fable']:
        net=np.load(V/(tag+'_seeds.npy')).mean(0)
        v=np.zeros_like(v8)
        v[:,9:11]=np.clip(net[:,1:3]-net[:,:1],-7,7)
        if tag=='fable':v[:,0]=np.clip(net[:,3]-net[:,0],-7,7)
        for w in [.25,.5,1.]:
            mat=native(start8,(1-w)*joint+w*v)
            report(f'v9_net_{tag}_{w}',mat,f'GLM neural scores {tag} x {w}',(V/(tag+'.time')).read_text()+'s')
    for key,values in [('ps',[.1,.4,.6]),('contrast',[0,1,1.5]),('lda',[0,.08,.24,.32]),('floor',[.05,.1,.2,.25]),('temperature',[3,7,10])]:
        for value in values:report(f'v9_pair_{key}_{value}',v8,f'V8 pair {key}={value}',**{key:value})
