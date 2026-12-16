"""Review check: StablePFN ablation (checkpoint selection, loss, scaling, MB gate), 3 seeds each.

Usage: python scripts/review/stablepfn_ablation.py [path/to/csv]   (defaults to data/raw/Students-Social-Media-Addiction-1.csv)
"""
from pathlib import Path
import sys, numpy as np, pandas as pd, torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
torch.set_num_threads(4)
CSV=sys.argv[1] if len(sys.argv)>1 else Path(__file__).resolve().parents[2]/'data'/'raw'/'Students-Social-Media-Addiction-1.csv'
df=pd.read_csv(CSV); y=df.Addicted_Score.values.astype(np.float32); X=df.drop(columns=['Addicted_Score','Student_ID'])
Xt,Xs,yt,ys=train_test_split(X,y,test_size=0.2,random_state=42); Xtr,Xv,ytr,yv=train_test_split(Xt,yt,test_size=0.125,random_state=42)
def enc(Xtr,others,ytr):
    out=[]
    m=pd.Series(ytr,index=Xtr.index).groupby(Xtr.Country).mean()
    for Z in [Xtr]+others:
        Z=Z.copy(); Z['Gender']=(Z.Gender=='Male').astype(int); Z['Affects_Academic_Performance']=(Z.Affects_Academic_Performance=='Yes').astype(int)
        Z['Academic_Level']=Z.Academic_Level.map({'High School':0,'Undergraduate':1,'Graduate':2}); Z['Relationship_Status']=Z.Relationship_Status.map({'Single':0,'In Relationship':1,'Complicated':2})
        Z['Country']=Z.Country.map(m).fillna(ytr.mean()); out.append(Z)
    plats=sorted(Xtr.Most_Used_Platform.unique())
    res=[]
    for Z in out:
        for p in plats: Z['P_'+p]=(Z.Most_Used_Platform==p).astype(int)
        res.append(Z.drop(columns='Most_Used_Platform').values.astype(np.float32))
    return res
A,V,T=enc(Xtr,[Xv,Xs],ytr)
class StablePFN(nn.Module):
    def __init__(s,n,d=128,h=4,L=2,ff=256,dr=0.1):
        super().__init__(); s.n=n; s.inp=nn.Linear(1,d); s.fid=nn.Embedding(n,d)
        s.enc=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,h,ff,dr,batch_first=True),L)
        s.disc=nn.Linear(d,1); s.dec=nn.Sequential(nn.Linear(d,d//2),nn.ReLU(),nn.Linear(d//2,1))
        s.head=nn.Sequential(nn.Linear(d,ff),nn.ReLU(),nn.Dropout(dr),nn.Linear(ff,ff//2),nn.ReLU(),nn.Dropout(dr),nn.Linear(ff//2,1)); s.ln=nn.LayerNorm(d)
    def forward(s,x,gate=True):
        t=s.inp(x.unsqueeze(-1))+s.fid.weight.unsqueeze(0); t=s.ln(t)
        lg=s.disc(t).squeeze(-1); mb=torch.sigmoid(lg)
        if gate: t=t*mb.unsqueeze(-1)
        p=s.enc(t).mean(1); w=torch.softmax(s.dec(p).squeeze(-1),-1)
        return s.head(p).squeeze(-1), mb.mean(0), w, lg.mean(0)
def run(seed, orig_loss=True, scale=False, gate=True, select='total'):
    torch.manual_seed(seed); np.random.seed(seed)
    a,v,t=A.copy(),V.copy(),T.copy(); ym,ysd=0.,1.
    if scale:
        mu,sd=a.mean(0),a.std(0)+1e-6; a,v,t=(a-mu)/sd,(v-mu)/sd,(t-mu)/sd; ym,ysd=ytr.mean(),ytr.std()
    m=StablePFN(a.shape[1]); opt=optim.AdamW(m.parameters(),lr=1e-4); sch=optim.lr_scheduler.CosineAnnealingLR(opt,100,1e-6)
    dl=DataLoader(TensorDataset(torch.tensor(a),torch.tensor((ytr-ym)/ysd)),batch_size=32,shuffle=True)
    vt,yvt=torch.tensor(v),torch.tensor((yv-ym)/ysd)
    best=1e9;bad=0;state=None;ep_stop=None
    def L(yp,yy,mb,w,lg,l2):
        if not orig_loss: return ((yp-yy)**2).mean()
        return 0.1*(-(w*torch.log(w+1e-8)).sum())+l2*torch.mean(4*mb*(1-mb))+(w*(yp-yy)**2).sum()+0.5*mb.mean()+0.01*(lg**2).mean()
    for ep in range(100):
        l2=0 if ep<5 else 2.0*min(1,(ep-5)/15)
        m.train()
        for xb,yb in dl:
            yp,mb,w,lg=m(xb,gate); loss=L(yp,yb,mb,w,lg,l2); opt.zero_grad(); loss.backward(); opt.step()
        sch.step(); m.eval()
        with torch.no_grad():
            tot=0
            for i in range(0,len(vt),32):
                yp,mb,w,lg=m(vt[i:i+32],gate); tot+=L(yp,yvt[i:i+32],mb,w,lg,l2).item()
            vl=tot/((len(vt)+31)//32) if select=='total' else ((m(vt,gate)[0]-yvt)**2).mean().item()
        if vl<best: best=vl;bad=0;state={k:x.clone() for k,x in m.state_dict().items()};ep_best=ep+1
        else:
            bad+=1
            if bad>=15: ep_stop=ep+1;break
    m.load_state_dict(state); m.eval()
    with torch.no_grad(): p=m(torch.tensor(t),gate)[0].numpy()*ysd+ym; mb=m(torch.tensor(t),gate)[1].numpy()
    return r2_score(ys,p), ep_best, (mb>=0.5).sum()
cfgs=[('Original StablePFN (as in notebook)',dict()),
      ('+ select checkpoint on val MSE',dict(select='mse')),
      ('+ plain MSE loss (no learned sample weights / MB terms)',dict(orig_loss=False,select='mse')),
      ('+ standardize X and y',dict(orig_loss=False,select='mse',scale=True)),
      ('+ no MB gate',dict(orig_loss=False,select='mse',scale=True,gate=False))]
for name,kw in cfgs:
    r=[run(s,**kw) for s in range(3)]
    print(f"{name:58s} R2 {np.mean([x[0] for x in r]):.4f} ± {np.std([x[0] for x in r]):.4f}  per-seed {[round(x[0],3) for x in r]} best-epoch {[x[1] for x in r]} gates>=0.5 {[int(x[2]) for x in r]}",flush=True)
