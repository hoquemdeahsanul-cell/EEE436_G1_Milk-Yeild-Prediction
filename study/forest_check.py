from study import *
def verify():
 a=pd.read_csv('data/grouped_train.csv')
 outrows=[]
 for i,(u,v) in enumerate(folds(a,7,SEED)):
    tr,va=a.iloc[u],a.iloc[v]
    default=pipe(RandomForestRegressor(random_state=SEED,n_jobs=1))
    tuned=search(default,'Forest',folds(tr,3,437+i),tr[F],tr.milk).best_estimator_
    default.fit(tr[F],tr.milk)
    limits=[m[1].get_params() for m in [default,tuned]]
    leaves=[[e.get_n_leaves() for e in m[1].estimators_] for m in [default,tuned]]
    outrows.append([i+1,*[limits[1][k] for k in grids['Forest']],min(leaves[0]),min(leaves[1]),max(abs(default.predict(va[F])-tuned.predict(va[F])))])
 frame=pd.DataFrame(outrows,columns=['fold',*grids['Forest'],'default_min_leaves','tuned_min_leaves','max_gap'])
 print(frame.to_string(index=False));frame.to_csv(out/'forest_audit.csv',index=False)
if __name__=='__main__':verify()
