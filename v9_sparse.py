from v9_eval import *
from sklearn.preprocessing import normalize
def subsets(mode,seed):
    if mode=='k2':return batch(seed)
    rng=np.random.default_rng(seed)
    return [np.concatenate([rng.choice(r,k,replace=False) for r,k in zip(rows,rng.choice([1,2,3],len(rows),p=mode))]) for _ in range(40)]
def calc(scores,lists,semantic,strict=False):
    marked=apply_marks(scores,t,c)
    cases=[]
    for ix in lists:
        S=(terms[ix]@terms[ix].T).toarray()
        if strict:S[fid[ix,None]!=fid[ix][None,:]]=-1
        np.fill_diagonal(S,-1)
        k=S.argmax(1)
        mutual=k[k]==np.arange(len(k))
        val=S.max(1)
        near=ix[k]
        sem=np.sum(semantic[ix]*semantic[near],axis=1)
        match=g[ix]==g[near]
        ys=y[ix]
        weights=1/np.bincount(ys)[ys]/len(np.unique(ys))/len(lists)
        cases.append((ix,near,mutual,val,sem,match,weights))
    i,j,valid,s,h,ok,w=map(np.concatenate,zip(*cases))
    def first(m,n):
        return marked[m]+.25*np.log1p(-np.minimum(.999,softmax(5*marked[n],1)))+.5*(q[m]-q[n])
    d=proj[fid[i],i]-proj[fid[i],j]
    e=.5*(d[:,:,None]-d[:,None,:])-.25*cost[i]
    partner=5*first(j,i)[:,None,:]
    corr=logsumexp(partner+e,axis=2)-logsumexp(partner,axis=2)
    update=first(i,j)+.16*np.clip(corr,-3,3)
    base=marked[i]
    result={}
    for name,keep in [('old',s>=.15),('loose',s>=.05),('medium',s>=.1)]+[('hybrid'+str(x),(s>=.15)|((s>=.05)&(h>=x))) for x in [.05,.15,.25,.35]]:
        accept=valid&keep
        pred=np.where(accept,update.argmax(1),base.argmax(1))
        result[name]=[float(((pred==y[i])*w).sum()),round(accept.mean(),4),round((accept&~ok).mean(),4)]
    return result
if __name__=='__main__':
    for src in ['public','qwen']:
        x=np.load(D/(src+'.npy'),mmap_mode='r')[:,7]
        semantic=normalize(x-x.mean(0))
        out={}
        for key,mode in [('k2','k2'),('single',[1,0,0]),('mixed',[.25,.5,.25]),('triple',[0,0,1])]:
            out[key]=calc(v8,subsets(mode,0 if key=='k2' else 234),semantic)
            print(src,key,[(i,round(v[0],5),v[2]) for i,v in out[key].items()],flush=True)
        (V/(src+'_sparse.json')).write_text(json.dumps(out))
