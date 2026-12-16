import pandas as pd,sys
from sklearn.model_selection import train_test_split
def extract(path):
 d=pd.read_excel(path).iloc[:,[0,1,2,3,5]]
 d.columns=['cow','group','band','rep','milk']
 for name,x in zip(['train','test'],train_test_split(d,random_state=42,test_size=.30,stratify=d[['band','group']])):
    y=pd.read_csv('data/source_'+name+'.csv')
    assert list(zip(y.THI_Range.str[:2],y.Genetic_Group.str.replace('_',''),y.Milk_Yield_L_per_day_per_cow))==list(zip(x.band,x.group,x.milk))
    print(name,len(x),x.cow.nunique())
 d.to_csv('data/records.csv',index=False)
if __name__=='__main__': extract(sys.argv[1])
