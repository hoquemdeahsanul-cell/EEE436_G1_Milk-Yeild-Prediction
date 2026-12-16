import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from study import SEED,F,folds,pipe,out
def run():
 a=pd.read_csv('data/grouped_train.csv');p=pd.read_csv(out/'predictions.csv')
 b=pd.read_csv('data/grouped_test.csv')
 assert np.allclose(p.milk,b.milk) and not set(a.cow)&set(p.cow)
 z=a.groupby('group').milk.agg(['size','mean','std','median','min','max'])
 g=a.groupby(F).milk
 q1,q3=[g.transform('quantile',q) for q in [.25,.75]]
 flag=~a.milk.between(q1-1.5*(q3-q1),q3+1.5*(q3-q1))
 z['flags']=flag.groupby(a.group).sum()
 print(z);z.to_csv(out/'eda.csv')
 a[flag].to_csv(out/'flags.csv',index=False)
 def lookup(u,v):
    return v[F].merge(u.groupby(F,as_index=False).milk.mean(),how='left',on=F,validate='many_to_one').milk.values
 def mat(z,mode):
    hf=z.group.map({'Local':0,'HF50':.50,'HF62.5':.625,'HF75':.75,'HF87.5':.875}).to_numpy()
    group=np.array([z.group==t for t in ['HF62.5','HF75','HF87.5','Local']]).T
    band=np.array([z.band==t for t in ['T1','T2']]).T
    return {'Group':group,'THI':band,'Numeric HF':np.c_[hf,band],'Linear':np.c_[group,band],'Interaction':np.c_[group,band,(group[:,:,None]*band[:,None,:]).reshape(len(z),-1)]}[mode]
 rows=[]
 for u,v in folds(a,7,SEED):
    tr,va=a.iloc[u],a.iloc[v];ref=lookup(tr,va)
    rec={'Lookup':abs(va.milk-ref).mean()}
    for mode in ['Group','THI','Numeric HF','Linear','Interaction']:
        pred=LinearRegression().fit(mat(tr,mode),tr.milk).predict(mat(va,mode))
        if mode=='Interaction':assert np.allclose(ref,pred)
        rec[mode]=abs(pred-va.milk).mean()
    rows.append(rec)
 t=pd.DataFrame(rows);print(t.agg(['mean','std']).T);t.to_csv(out/'feature_cv.csv',index=False)
 p['Lookup']=lookup(a,b)
 x=p[['Mean','Lookup','Linear','Forest','XGB']].sub(p.milk,axis=0)
 rng=np.random.default_rng(SEED)
 names=['Local','HF50','HF62.5','HF75','HF87.5']
 ids=np.array([sorted(p[p.group==g].cow.unique()) for g in names])
 samples=np.stack([rng.choice(k,size=(20000,3)) for k in ids],axis=1)
 mae=abs(x).groupby(p.cow).mean();mse=(x**2).groupby(p.cow).mean()
 def means(z,idx):return z.loc[idx.ravel()].to_numpy().reshape(len(idx),-1,5).mean(axis=1)
 def ci(z):return list(np.quantile(z,[.025,.975]))
 rows=[]
 for i,k in enumerate(names+['Crossbred','All']):
    idx=samples[:,i] if i<5 else samples[:,1:] if i==5 else samples
    mask=p.group==k if i<5 else p.group!='Local' if i==5 else p.cow.notna()
    am=means(mae,idx);rm=np.sqrt(means(mse,idx))
    for j,n in enumerate(x.columns):
        e=x.loc[mask,n]
        rows.append([k,n,abs(e).mean(),*ci(am[:,j]),np.sqrt((e**2).mean()),*ci(rm[:,j]),r2_score(p.milk[mask],p[n][mask])])
 print('linear minus lookup',ci(am[:,2]-am[:,1]))
 r=pd.DataFrame(rows,columns=['Group','Model','MAE','ML','MU','RMSE','RL','RU','R2'])
 print(r[(r.Model=='Linear')|(r.Group=='All')].round(5).to_string(index=False));r.to_csv(out/'intervals.csv',index=False)
 p.to_csv(out/'all_predictions.csv',index=False)
 default=pipe(RandomForestRegressor(random_state=SEED,n_jobs=1)).fit(a[F],a.milk)
 print('Max forest diff',abs(default.predict(b[F])-p.Forest).max())
 print('fold diff',abs(pd.read_csv(out/'folds.csv').eval('Forest - `Forest default`')).max())
 print('model review',p.groupby('cow').absolute.mean().gt(.55).sum())
if __name__=='__main__':run()
