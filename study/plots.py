from study import out
import matplotlib.pyplot as plt
import pandas as pd,numpy as np
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
navy,teal,red='#204569','#00857b','#ba5127'
groups=['Local','HF50','HF62.5','HF75','HF87.5']
colors=[navy,teal,red,'#725399','#657124']
def pair():
 return plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
def save(f,name):
 f.savefig(out/(name+'.png'),dpi=260);plt.close(f)
def eda(a):
 f,(l,r)=pair()
 l.hist(a.milk,bins=np.arange(0,11.1,.5),color=navy,edgecolor='white')
 l.set(xlabel='Milk yield (L/day/cow)',ylabel='Records')
 r.boxplot([a[a.band==b].milk for b in ['T0','T1','T2']],tick_labels=['T0','T1','T2'])
 r.set(xlabel='THI band',ylabel='Milk yield (L/day/cow)')
 save(f,'distribution')
 f,(l,r)=pair()
 for g,c in zip(groups,colors):
    t=a[a.group==g]
    l.plot(t.groupby('band').milk.mean(),'o-',label=g,color=c)
 l.set(ylabel='Mean yield (L/day/cow)',xlabel='THI band',ylim=(0,12.5))
 l.legend(ncol=3,fontsize=8,frameon=False,loc='upper center')
 r.bar(range(5),[a[a.group==g].milk.mean() for g in groups],color=colors)
 r.set_xticks(range(5),groups,rotation=28);r.set(ylabel='Mean yield (L/day/cow)')
 save(f,'means')
 f,l=plt.subplots(figsize=(9,2.9),layout='constrained')
 ids=[i for g in groups for i in sorted(a[a.group==g].cow.unique())]
 l.boxplot([a[a.cow==i].milk for i in ids],tick_labels=ids)
 l.tick_params(axis='x',rotation=90,labelsize=9)
 for j,g in enumerate(groups):l.text(4+j*7,11,g,ha='center',color=colors[j])
 for i in [7.5,14.5,21.5,28.5]:l.axvline(i,ls=':',color='silver')
 l.set(ylim=(0,12),xlabel='Training cow ID',ylabel='Yield (L/day/cow)')
 save(f,'cowbox')
def charts(p,t,imp):
 best=t.loc[t.Selected,'Model'].iloc[0]
 f,(l,r)=pair()
 for j,(k,c) in enumerate([('CV',navy),('MAE',teal)]):
    l.barh(np.arange(4)+j*.36,t[k],height=.34,color=c,label=['Validation','Test'][j])
 l.set_yticks(np.arange(4)+.18,t.Model);l.legend(frameon=False,fontsize=9)
 l.set(xlabel='MAE (L/day/cow)')
 folds=pd.read_csv(out/'folds.csv')
 for m,marker in zip(t.Model[1:],['o','x','s']):r.plot(range(1,8),folds[m],marker=marker,label=m)
 r.set(xlabel='Outer fold',ylabel='MAE (L/day/cow)');r.legend(fontsize=8,frameon=False,ncol=3,loc='lower center');r.set_ylim(bottom=folds[t.Model[1:]].min().min()-.05)
 save(f,'models')
 f,(l,r)=pair()
 for g,c in zip(groups,colors):
    q=p[p.group==g];l.scatter(q.milk,q[best],label=g,s=15,alpha=.65,color=c);r.scatter(q[best],q.residual,s=15,alpha=.65,color=c)
 l.plot([0,11],[0,11],'--',color='gray');l.legend(frameon=False,fontsize=8)
 r.axhline(0,color='gray',ls='--');l.set(xlabel='Observed yield (L)',ylabel='Predicted yield (L)');r.set(xlabel='Predicted yield (L)',ylabel='Observed − predicted (L)')
 save(f,'fit')
 f,(l,r)=pair()
 l.hist(p.residual,bins=16,color=teal,edgecolor='white');l.axvline(0,ls='--',color=navy)
 l.set(xlabel='Residual (L/day/cow)',ylabel='Records')
 z=p.groupby('cow').absolute.mean();r.bar(range(15),z,color=navy);r.set_xticks(range(15),z.index,rotation=90)
 r.set(xlabel='Held-out cow ID',ylabel='MAE (L/day/cow)')
 save(f,'errors')
 f,l=plt.subplots(figsize=(8,2.4),layout='constrained')
 for j,m in enumerate(['Forest','XGB']):
    a=imp[imp.model==m];bars=l.barh(np.arange(2)+.36*j,a.increase,height=.34,color=[navy,teal][j],label=m)
    l.bar_label(bars,fmt='%.3f',padding=3)
 l.set_yticks([.18,1.18],['Genetic group','THI band']);l.legend(frameon=False,loc='upper right');l.set(xlabel='Increase in MAE after permutation (L/day/cow)',xlim=(0,imp.increase.max()*1.2))
 save(f,'importance')
if __name__=='__main__':
 eda(pd.read_csv('data/grouped_train.csv'))
 charts(*[pd.read_csv(out/(n+'.csv')) for n in ['predictions','comparison','importance']])
