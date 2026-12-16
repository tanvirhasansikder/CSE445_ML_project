"""Review check: repeated cross-validation baselines and the Country target-encoding leakage test.

Usage: python scripts/review/baselines_cv.py [path/to/csv]   (defaults to data/raw/Students-Social-Media-Addiction-1.csv)
"""
from pathlib import Path
import pandas as pd, numpy as np, sys, warnings; warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split, RepeatedKFold, cross_val_score, KFold
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_absolute_error, f1_score
from sklearn.dummy import DummyRegressor
CSV=sys.argv[1] if len(sys.argv)>1 else Path(__file__).resolve().parents[2]/'data'/'raw'/'Students-Social-Media-Addiction-1.csv'
df=pd.read_csv(CSV)
y=df.Addicted_Score.values.astype(float)
vc=df.Country.value_counts(); print("countries",len(vc),"singletons",(vc==1).sum(),"<5:",(vc<5).sum())
def prep(Xtr,Xte,ytr,country='train'):
    Xtr=Xtr.copy();Xte=Xte.copy()
    for X in (Xtr,Xte):
        X['Gender']=(X.Gender=='Male').astype(int); X['Affects_Academic_Performance']=(X.Affects_Academic_Performance=='Yes').astype(int)
        X['Academic_Level']=X.Academic_Level.map({'High School':0,'Undergraduate':1,'Graduate':2})
        X['Relationship_Status']=X.Relationship_Status.map({'Single':0,'In Relationship':1,'Complicated':2})
    if country=='train':
        m=pd.Series(ytr,index=Xtr.index).groupby(Xtr.Country).mean()
        Xtr['Country']=Xtr.Country.map(m); Xte['Country']=Xte.Country.map(m).fillna(ytr.mean())
    elif country=='oof':
        oof=np.zeros(len(Xtr)); kf=KFold(5,shuffle=True,random_state=0); s=pd.Series(ytr,index=Xtr.index)
        for a,b in kf.split(Xtr):
            m=s.iloc[a].groupby(Xtr.Country.iloc[a]).mean(); oof[b]=Xtr.Country.iloc[b].map(m).fillna(s.iloc[a].mean()).values
        m=s.groupby(Xtr.Country).mean(); Xte['Country']=Xte.Country.map(m).fillna(ytr.mean()); Xtr['Country']=oof
    else:
        Xtr=Xtr.drop(columns='Country'); Xte=Xte.drop(columns='Country')
    d=pd.get_dummies(pd.concat([Xtr,Xte]),columns=['Most_Used_Platform'],dtype=float)
    return d.iloc[:len(Xtr)].values.astype(float), d.iloc[len(Xtr):].values.astype(float), list(d.columns)
X=df.drop(columns=['Addicted_Score','Student_ID'])
# their split
Xt,Xs,yt,ys=train_test_split(X,y,test_size=0.2,random_state=42)
Xtr,Xv,ytr,yv=train_test_split(Xt,yt,test_size=0.125,random_state=42)
print("test unseen-country rows:", (~Xs.Country.isin(Xtr.Country)).sum(), "of",len(Xs))
A,B,cols=prep(Xtr,Xs,ytr,'train')
rf=RandomForestRegressor(100,random_state=42,n_jobs=-1).fit(A,ytr); p=rf.predict(B)
print("RF their split R2 %.4f MAE %.4f"%(r2_score(ys,p),mean_absolute_error(ys,p)))
imp=sorted(zip(rf.feature_importances_,cols),reverse=True)[:6]; print("RF importances",[(c,round(v,3)) for v,c in imp])
ci=cols.index('Country'); print("train corr(Country_enc,y)=%.3f test corr=%.3f"%(np.corrcoef(A[:,ci],ytr)[0,1],np.corrcoef(B[:,ci],ys)[0,1]))
print("dummy R2", r2_score(ys,np.full_like(ys,ytr.mean())))
# 2-feature linear
for feats in (['Mental_Health_Score','Conflicts_Over_Social_Media'],['Mental_Health_Score','Conflicts_Over_Social_Media','Avg_Daily_Usage_Hours','Sleep_Hours_Per_Night']):
    lr=LinearRegression().fit(Xtr[feats],ytr); print("LinReg",feats,"R2 %.4f"%r2_score(ys,lr.predict(Xs[feats])))
# repeated CV, with different country handling
res={}
rkf=RepeatedKFold(n_splits=5,n_repeats=5,random_state=1)
models={'Linear':lambda:LinearRegression(),'RF':lambda:RandomForestRegressor(200,random_state=0,n_jobs=-1),'GB':lambda:GradientBoostingRegressor(random_state=0),
 'MLP (scaled)':lambda:make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(128,64),max_iter=2000,early_stopping=True,random_state=0))}
for ch in ('train','oof','drop'):
  for name,mk in models.items():
    sc=[];f1=[]
    for a,b in rkf.split(X):
        A,B,_=prep(X.iloc[a],X.iloc[b],y[a],ch); m=mk().fit(A,y[a]); p=m.predict(B)
        sc.append(r2_score(y[b],p)); f1.append(f1_score(y[b]>=6,p>=6))
    print(f"country={ch:5s} {name:13s} R2 {np.mean(sc):.4f} ± {np.std(sc):.4f}  F1@6 {np.mean(f1):.4f} ± {np.std(f1):.4f}")
# unscaled MLP on their split to mimic StablePFN raw input issue
A,B,_=prep(Xtr,Xs,ytr,'train')
for nm,m in [('MLP raw inputs',MLPRegressor(hidden_layer_sizes=(128,64),max_iter=2000,early_stopping=True,random_state=0)),('MLP scaled',make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(128,64),max_iter=2000,early_stopping=True,random_state=0)))]:
    m.fit(A,ytr); print(nm,"their split R2 %.4f"%r2_score(ys,m.predict(B)))
