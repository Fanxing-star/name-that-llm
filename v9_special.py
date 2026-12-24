from v9_compare import *
def modifications(z):
    ze=native(z)
    diff=ze-z
    for a in [.1,.15,.2]:
        out=ze.copy()
        out[:,16]+=a
        yield f'kimi{a}',out
    for share in [.1,.2,.3,.5]:
        out=ze.copy()
        out[:,0]-=share*np.maximum(diff[:,9],diff[:,10])
        yield f'fable_residual_{share}',out
    for w in [.25,.5,1.]:
        out=ze.copy()
        delta=softmax(4*apply_marks(z,t,c),axis=1)-softmax(4*apply_marks(ze,t,c),axis=1)
        out[:,0]+=w*delta[:,9:11].sum(1)
        yield f'fable_shift_{w}',out
    for w in [.25,.5,.75]:
        out=ze.copy()
        out[:,9:11]-=w*np.maximum(0,np.min(diff[:,9:11],axis=1,keepdims=True))
        yield f'common_{w}',out
if __name__=='__main__':
    ss=[new_suite(seed) for seed in [0,101,202,303,404,505]]
    strict1=new_suite(0,True)
    for name,mat in [('base',native(base9)),*modifications(base9)]:
        start=time.perf_counter()
        res=[s.calc(mat)[0] for s in ss]
        print(name,round(np.mean(res),6),round(strict1.calc(mat)[0],6),flush=True)
        report9='v9_special_'+name
        assess(report9,mat,name,f'cached 6 batches of 40 {time.perf_counter()-start:.2f}s',sampled=ss[0].calc(mat)[1])
