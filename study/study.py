from pathlib import Path
import pandas as pd,numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import RandomizedSearchCV,cross_val_score
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from threadpoolctl import threadpool_limits
SEED=436
F=['group','band']
out=Path('results');out.mkdir(exist_ok=True)
def split():
 d=pd.read_csv('data/records.csv')
 assert len(d)==750 and not d.isna().any().any() and not d.duplicated(['cow','band','rep']).any()
 assert d.groupby('cow').group.nunique().eq(1).all() and d.groupby(['cow','band']).size().eq(5).all()
 assert d.groupby('group').cow.nunique().eq(10).all() and d.milk.gt(0).all()
 raw=pd.concat([pd.read_csv('data/source_'+i+'.csv') for i in ['train','test']])
 assert sorted(zip(raw.THI_Range.str[:2],raw.Genetic_Group.str.replace('_',''),raw.Milk_Yield_L_per_day_per_cow))==sorted(zip(d.band,d.group,d.milk))
 rng=np.random.default_rng(SEED)
 ids=np.concatenate([rng.permutation(sorted(z.cow.unique()))[:3] for _,z in d.groupby('group')])
 a,b=[d[d.cow.isin(ids)==flag].reset_index(drop=True) for flag in [False,True]]
 assert set(a.cow).isdisjoint(b.cow) and (len(a),len(b))==(525,225)
 for name,z in [('train',a),('test',b)]:z.to_csv('data/grouped_'+name+'.csv',index=False)
 print('holdout IDs',sorted(ids.tolist()),'repeated triples',d.duplicated(F+['milk']).sum())
 print(a.milk.describe(),a.groupby('band').milk.describe(),a.groupby(F).milk.mean())
 return a,b
def folds(d,k,seed):
 rng=np.random.default_rng(seed)
 m={c:j%k for _,z in d.groupby('group') for j,c in enumerate(rng.permutation(sorted(z.cow.unique())))}
 f=d.cow.map(m).values
 pairs=[(np.where(f!=i)[0],np.where(f==i)[0]) for i in range(k)]
 for a,b in pairs:assert set(d.iloc[a].cow).isdisjoint(d.iloc[b].cow)
 return pairs
def pipe(m):
 return make_pipeline(OneHotEncoder(drop='first' if isinstance(m,LinearRegression) else None,sparse_output=False),m)
grids={'Forest':dict(n_estimators=[50,100,200],max_depth=[2,3,5,None],min_samples_split=[2,6,12],min_samples_leaf=[1,4,10]),'XGB':dict(n_estimators=[40,80,160],max_depth=[1,2,3,5],learning_rate=[.03,.1,.2],subsample=[.75,1.],colsample_bytree=[.75,1.])}
def search(m,name,cv,x,y):
 prefix=m.steps[-1][0]+'__'
 return RandomizedSearchCV(m,{prefix+k:v for k,v in grids[name].items()},n_iter=12,cv=cv,scoring='neg_mean_absolute_error',random_state=SEED,n_jobs=1,error_score='raise').fit(x,y)
def fit(a):
 x,y=a[F],a.milk
 cv=folds(a,7,SEED)
 models={'Mean':DummyRegressor(),'Linear':pipe(LinearRegression()),'Forest':pipe(RandomForestRegressor(random_state=SEED,n_jobs=1)),'XGB':pipe(XGBRegressor(random_state=SEED,n_jobs=1,objective='reg:squarederror'))}
 scores={}
 for n,m in models.items():
    scores[n]=-cross_val_score(m,x,y,cv=cv,scoring='neg_mean_absolute_error')
    if n in grids:
        scores[n+' default']=scores[n]
        err=[]
        for j,(u,v) in enumerate(cv):
            t=search(m,n,folds(a.iloc[u],3,SEED+j+1),x.iloc[u],y.iloc[u])
            err.append(mean_absolute_error(y.iloc[v],t.predict(x.iloc[v])))
        scores[n]=err
        t=search(m,n,cv,x,y)
        pd.DataFrame(t.cv_results_).drop(columns=['mean_fit_time','std_fit_time','mean_score_time','std_score_time']).to_csv(out/(n+'_search.csv'),index=False)
        print(n,t.best_params_)
        models[n]=t.best_estimator_
    else:m.fit(x,y)
 s=pd.DataFrame(scores);s.to_csv(out/'folds.csv',index=False)
 best=s[list(models)].mean().idxmin()
 print('Selected',best,s.agg(['mean','std']))
 print('feature checks',[(f,-cross_val_score(pipe(LinearRegression()),a[[f]],y,cv=cv,scoring='neg_mean_absolute_error').mean()) for f in F])
 return models,s,best
def evaluate(a,b,models,s,best):
 p=b.copy(); rows=[];imp=[]
 for n,m in models.items():
    p[n]=m.predict(b[F])
    y=b.milk
    rows.append([n,s[n].mean(),s[n].std(),mean_absolute_error(y,p[n]),mean_squared_error(y,p[n])**.5,r2_score(y,p[n]),best==n])
    if n in grids:
        r=permutation_importance(m,b[F],y,scoring='neg_mean_absolute_error',random_state=SEED,n_repeats=30)
        for j,f in enumerate(F):imp.append([n,f,r.importances_mean[j],r.importances_std[j]])
 table=pd.DataFrame(rows,columns=['Model','CV','SD','MAE','RMSE','R2','Selected'])
 table.to_csv(out/'comparison.csv',index=False)
 importance=pd.DataFrame(imp,columns=['model','feature','increase','SD']);importance.to_csv(out/'importance.csv',index=False)
 p['residual']=p.milk-p[best];p['absolute']=p.residual.abs()
 p.to_csv(out/'predictions.csv',index=False)
 print(table,importance)
 for key in ['cow','group','band']:
    z=p.groupby(key).agg(n=('milk','size'),MAE=('absolute','mean'),bias=('residual','mean'))
    z.to_csv(out/(key+'.csv'));print(z)
 h=p[p.group!='Local'];print('mean',p.milk.mean(),'crossbred',h.absolute.mean(),r2_score(h.milk,h[best]),'largest',p.nlargest(2,'absolute').to_string())
 l=models['Linear'];print(l[1].intercept_,l[0].get_feature_names_out(),l[1].coef_)
 c=a.groupby(F).milk.mean().reset_index();c['estimate']=models[best].predict(c[F]);c.to_csv(out/'cells.csv',index=False)
 return p,table,importance
if __name__=='__main__':
 with threadpool_limits(1):
    a,b=split()
    models,s,best=fit(a)
    p,table,importance=evaluate(a,b,models,s,best)
