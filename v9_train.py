from v5_eval import *
from v9_neural import *
p=Path('runs/v9')
ab=[np.load(next(Path('runs/v6').glob('glm*/'+name+'_prefix_scores.npz'))) for name in ['glm53flash','glm53']]
assert all(np.array_equal(train.id,item['ids']) for item in ab)
X=word_signals(ab[0]['scores'],ab[1]['scores'],ab[0]['offsets'])
np.save(p/'signals.npy',X)
for tag,target in [('tri',np.where(y==9,1,np.where(y==10,2,0))),('fable',np.where(y==0,3,np.where(y==9,1,np.where(y==10,2,0))))]:
    start=time.perf_counter()
    vals=[]
    for seed in [43,74,97]:
        v=np.zeros((len(X),target.max()+1))
        for tr,va in folds:
            v[va]=neural_vote(X[tr],target[tr],X[va],seed)
        vals.append(v)
        np.save(p/(tag+'_seeds.npy'),np.array(vals))
        (p/(tag+'.time')).write_text(str(time.perf_counter()-start))
        print(tag,seed,time.perf_counter()-start,flush=True)
