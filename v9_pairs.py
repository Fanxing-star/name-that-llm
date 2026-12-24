import numpy as np

def select_pairs(terms,rule='gap'):
    n=terms.shape[0]
    nearest=np.arange(n)
    if n<2:return nearest,np.zeros(n,bool)
    first=np.zeros(n)
    second=np.zeros(n)
    for i in range(0,n,256):
        sim=(terms[i:i+256]@terms.T).toarray()
        idx=np.arange(len(sim))
        sim[idx,i+idx]=-1
        nearest[i+idx]=sim.argmax(1)
        first[i+idx]=sim[idx,nearest[i+idx]]
        sim[idx,nearest[i+idx]]=-1
        second[i+idx]=np.maximum(0,sim.max(1))
    mutual=nearest[nearest]==np.arange(n)
    gap=first-second
    if rule=='gap':use=(gap>.05)&(gap[nearest]>.05)
    if rule=='ratio':use=(gap>.5*first)&(gap[nearest]>.5*first)
    if rule=='min':use=(first>=.1)&(gap>.025)&(gap[nearest]>.025)
    if rule=='batch':use=np.mean(mutual&(first>=.15))>.20
    if rule=='adaptive':use=(np.mean(mutual&(first>=.15))>.20)&(gap>.025)&(gap[nearest]>.025)
    return nearest,mutual&((first>=.15)|((first>=.05)&use))
