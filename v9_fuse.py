from v9_eval import *
import v9_eval as e
if __name__=='__main__':
    for src in ['pool3','q14_features']:
        bank=np.load(D/('pair_lda_'+src+'_scores.npz'))
        assert np.array_equal(bank['folds'],fid)
        for w in [.25,.5,1.]:
            e.proj=(1-w)*proj+w*bank['projected']
            e.cost=(1-w)*cost+w*bank['costs']
            report(f'v9_lda_{src}_{w}',v8,'floor .05, LDA fusion '+src+' x'+str(w),floor=.05)
    e.proj=proj;e.cost=cost
    for src in ['pool3_center','qwen_all','pool3_late','public_late']:
        for w in [.5,1.]:
            e.q=(1-w)*q+w*np.load(D/(src+'.npy'))
            report(f'v9_center_{src}_{w}',v8,'floor .05, contrast mix '+src+' x'+str(w),floor=.05)
    e.q=q
    for seed in [0,101,202,303,404]:
        S=Suite(seed)
        print(seed,[(round(S.calc(v8,thr)[0],5),round(S.calc(native(start8-.2*np.load(D/'match_direct.npy')),thr)[0],5)) for thr in [.15,.05]],flush=True)
