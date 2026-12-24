from v9_hold import *
nb=json.loads(Path('name_that_llm_v9.ipynb').read_text(encoding='utf8'))
scope={}
for cell in nb['cells'][:-1]:
    if cell['cell_type']=='code':exec(compile(''.join(cell['source']),cell['id'],'exec'),scope)
src=next(''.join(cell['source']) for cell in nb['cells'] if 'def submit(' in ''.join(cell['source']))
assert '.2 if q14_bundle else .4' in src and 'score[:,16]+=.15' in src
dense=np.load(D/'public.npy')[:,6:9].reshape(len(t),-1)
start=time.perf_counter()
mat=base9.copy()
mat[:,7:9]+=scope['gemini_adjustment'](dense,Path('upload/ntl-v9-gemini/gem_v9.npz'),c)
assert np.allclose(mat,gem(),atol=1.e-6)
fallback=mat.copy()
fallback[:,16]+=.15
with np.load('upload/ntl-v8-glm/glm_v8_train.npz') as z:
    assert np.array_equal(z['ids'],train.id)
    x=z['x']
with threadpool_limits(4):
    for tr,va in folds:
        assert not set(g[tr])&set(g[va])
        ix=scope['select_glm'](mat[va],t[va],c)
        mat[va]=scope['correct_glm'](mat[va],ix,x[tr],y[tr],x[va[ix]],t[va],c)
mat[:,16]+=.15
fit=time.perf_counter()-start
for label,values in [('native',mat),('fallback',fallback)]:
    a=apply_marks(values,t,c)
    for restricted in [False,True]:
        name='v9_'+label+('_strict' if restricted else '')
        start=time.perf_counter()
        pred=np.empty_like(samples)
        for repeat,ix in enumerate(samples):
            for sub in ([fid[ix]==f for f in range(5)] if restricted else [np.ones(len(ix),bool)]):
                i=ix[sub]
                r=scope['sparse_postprocess'](a[i],terms[i],q[i],proj[:,i],cost[i],folds=fid[i])
                pred[repeat,sub]=r.argmax(1)
        expected=json.loads((D/'results.json').read_text(encoding='utf8'))[name]['k2']
        print(name,ba(pred==Y),expected,flush=True)
        assert abs(ba(pred==Y)-expected)<1e-7
        assess(name,values,name+' notebook OOF',f'cached GLM fits {fit:.2f}s, replay {time.perf_counter()-start:.2f}s' if label=='native' else f'cached replay {time.perf_counter()-start:.2f}s',sampled=pred)
np.save(V/'v9_native.npy',mat)
