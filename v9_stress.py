from v9_hold import *
from sklearn.metrics import balanced_accuracy_score
def stress(mat,mode,seed,adaptive):
    a=apply_marks(mat,t,c)
    values=[]
    for ix in subsets(mode,seed):
        z=terms[ix]
        n,use=select_pairs(z,'adaptive')
        b=contrast_scores(pair_scores(a[ix],z,floor=.05),z,q[ix],floor=.05)
        b=pair_lda_update(b,z,proj[:,ix],cost[ix],.16,floor=.05,folds=fid[ix])
        if not adaptive:
            use=(z@z.T).toarray()
            np.fill_diagonal(use,-1)
            use=use.max(1)>=.15
        r=np.where(use[:,None],b,a[ix])
        values.append(balanced_accuracy_score(y[ix],r.argmax(1)))
    return float(np.mean(values))
if __name__=='__main__':
    s=new_suite()
    mat=after(gem())
    print('CI',stats(ref[1],s.calc(mat)[1]))
    out={}
    for profile in [[1,0,0],[.5,.5,0],[.25,.5,.25],[0,0,1]]:
        out[str(profile)]=[stress(m,profile,234,adapt) for m,adapt in [(v8,False),(mat,True)]]
        print(profile,out[str(profile)],flush=True)
    (V/'stress.json').write_text(json.dumps(out))
    for key,sc in [('native',mat),('fallback',gem().copy())]:
        if key=='fallback':sc[:,16]+=.15
        r=assess('v9_'+key,sc,'V9 '+key,sampled=s.calc(sc)[1])
        r=assess('v9_'+key+'_strict',sc,'V9 same fold '+key,sampled=new_suite(0,True).calc(sc)[1])
