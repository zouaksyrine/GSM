import numpy as np, pandas as pd, time, sys
sys.path.insert(0,'/home/claude/work')
from common import *
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
t0=time.time(); D='/home/claude/out/data/'
z=np.load('/home/claude/work/feat.npz'); f={k:z[k] for k in z.files}
good=f['good']; NDAYS=397; OBS=np.unique(f['day'])
dur=np.clip(f['dur'],0,86400)
ids=f['L0'][good]; u,inv=np.unique(ids,return_inverse=True)
tot=np.bincount(inv)
cells=np.flatnonzero(tot>=3000); m=len(cells); print('cells',m)
remap=-np.ones(len(u),int); remap[cells]=np.arange(m)
ci=remap[inv]; ok=ci>=0
day=f['day'][good][ok].astype(np.int64); hr=f['hour'][good][ok].astype(np.int64); cc=ci[ok]
key=(cc*NDAYS+day)*24+hr
Y=np.bincount(key,minlength=m*NDAYS*24).reshape(m,NDAYS,24)[:,OBS,:]
YD=(np.bincount(key,dur[good][ok],minlength=m*NDAYS*24)/60).reshape(m,NDAYS,24)[:,OBS,:]
q=(u[cells]//(1<<21))-OFF; r=(u[cells]%(1<<21))-OFF; clon,clat=hex_center(q,r,LEVELS['L0'])
dates=pd.Timestamp('2023-03-01')+pd.to_timedelta(OBS,unit='D')
RAM=[('2023-03-23','2023-04-20'),('2024-03-11','2024-04-09'),('2025-03-01','2025-03-29'),('2026-02-18','2026-03-19'),('2027-02-08','2027-03-09'),('2028-01-28','2028-02-25')]
def is_ram(ds): 
    o=np.zeros(len(ds),bool)
    for a,b in RAM: o|=(ds>=pd.Timestamp(a))&(ds<=pd.Timestamp(b))
    return o
ram=is_ram(dates); dow=dates.dayofweek.to_numpy(); mon=dates.month.to_numpy(); doy=dates.dayofyear.to_numpy()
train_d=dates<pd.Timestamp('2024-02-01'); test_d=~train_d
def encodings(mask):
    Yt=Y[:,mask,:]; dt=dow[mask]
    rate=Yt.mean((1,2)); hrate=Yt.mean(1)
    dfac=np.stack([Yt[:,dt==k,:].mean((1,2)) for k in range(7)],1)/np.maximum(rate[:,None],1e-6)
    drate=YD[:,mask,:].mean((1,2))
    return rate,hrate,dfac,drate
def build(dsel,enc):
    rate,hrate,dfac,drate=enc
    nd=dsel.sum(); ii,jj,hh=np.meshgrid(np.arange(m),np.flatnonzero(dsel),np.arange(24),indexing='ij')
    ii,jj,hh=ii.ravel(),jj.ravel(),hh.ravel()
    X=np.column_stack([clon[ii],clat[ii],hh,dow[jj],mon[jj],np.sin(doy[jj]/365.25*2*np.pi),np.cos(doy[jj]/365.25*2*np.pi),
       np.isin(dow[jj],[4,5]),ram[jj],np.log1p(rate[ii]),np.log1p(hrate[ii,hh]),dfac[ii,dow[jj]],np.log1p(drate[ii])]).astype(np.float32)
    return X,Y[ii,jj,hh],YD[ii,jj,hh],ii,jj,hh
FEAT=['longitude','latitude','hour','weekday','month','season (sin)','season (cos)','weekend (Fri/Sat)','Ramadan','cell base rate','cell hourly profile','cell weekday factor','cell base duration']
enc=encodings(train_d)
Xtr,ytr,ydtr,_,_,_=build(train_d,enc); Xte,yte,ydte,ii,jj,hh=build(test_d,enc)
print('rows',len(ytr),len(yte),time.time()-t0)
P=dict(loss='poisson',learning_rate=0.08,max_iter=350,max_leaf_nodes=63,min_samples_leaf=80,l2_regularization=1.0,random_state=0)
mc=HistGradientBoostingRegressor(**P).fit(Xtr,ytr); md=HistGradientBoostingRegressor(**P).fit(Xtr,ydtr)
pc=mc.predict(Xte); pdd=md.predict(Xte); print('fit',time.time()-t0)
# baseline: cell x hour x weekday mean on train
Ytr=Y[:,train_d,:]; dtr=dow[train_d]
base=np.stack([Ytr[:,dtr==k,:].mean(1) for k in range(7)],1)  # m,7,24
bc=base[ii,dow[jj],hh]
def mets(y,p):
    y=y.astype(float); mae=np.abs(y-p).mean(); rmse=np.sqrt(((y-p)**2).mean()); r2=1-((y-p)**2).sum()/((y-y.mean())**2).sum()
    wape=np.abs(y-p).sum()/y.sum()
    return {'mae':round(mae,3),'rmse':round(rmse,3),'r2':round(r2,4),'wape':round(wape,4)}
res={'cellHour':{'model':mets(yte,pc),'baseline':mets(yte,bc)}}
# aggregate levels
ntd=test_d.sum()
def agg(v): return v.reshape(m,ntd,24)
A=agg(yte); PC=agg(pc); BC=agg(bc)
res['cellDay']={'model':mets(A.sum(2).ravel(),PC.sum(2).ravel()),'baseline':mets(A.sum(2).ravel(),BC.sum(2).ravel())}
res['national']={'model':mets(A.sum(0).ravel(),PC.sum(0).ravel()),'baseline':mets(A.sum(0).ravel(),BC.sum(0).ravel())}
AD=agg(ydte); PD=agg(pdd)
res['durCellHour']={'model':mets(ydte,pdd)}
res['durCellDay']={'model':mets(AD.sum(2).ravel(),PD.sum(2).ravel())}
# hotspot precision@10 per test hour
hits=[];hb=[]
for d in range(ntd):
    for h in range(24):
        a=A[:,d,h]
        if a.sum()<50: continue
        ta=set(np.argsort(-a)[:10]); hits.append(len(ta&set(np.argsort(-PC[:,d,h])[:10]))/10); hb.append(len(ta&set(np.argsort(-BC[:,d,h])[:10]))/10)
res['hotspotP10']={'model':round(float(np.mean(hits)),3),'baseline':round(float(np.mean(hb)),3)}
# calibration deciles at cell-day
cd_a=A.sum(2).ravel(); cd_p=PC.sum(2).ravel(); o=np.argsort(cd_p); bins=np.array_split(o,10)
res['calib']=[[round(float(cd_p[b].mean()),1),round(float(cd_a[b].mean()),1)] for b in bins]
# per-cell reliability (WAPE on cell-day)
cw=np.abs(A.sum(2)-PC.sum(2)).sum(1)/np.maximum(A.sum(2).sum(1),1)
# backtest national hourly
test_dates=dates[test_d]
bt={'dates':[str(d.date()) for d in test_dates],'actual':A.sum(0).ravel().astype(int).tolist(),'pred':np.round(PC.sum(0).ravel(),1).tolist(),'base':np.round(BC.sum(0).ravel(),1).tolist()}
# per-cell daily backtest
btc={'a':A.sum(2).astype(int).tolist(),'p':np.round(PC.sum(2),1).tolist()}
Xs=Xte[np.random.default_rng(0).choice(len(Xte),60000,replace=False)]
ys=yte[np.random.default_rng(0).choice(len(Xte),60000,replace=False)]
pi=permutation_importance(mc,Xs,ys,n_repeats=3,random_state=0,scoring='neg_mean_absolute_error')
res['importance']=sorted([[FEAT[i],round(float(pi.importances_mean[i]),4)] for i in range(len(FEAT))],key=lambda x:-x[1])
print(res,time.time()-t0)
# retrain on all data, export grid month x dow x hour (Ramadan=0) + Ramadan multiplier per hour
encA=encodings(np.ones(len(OBS),bool))
XA,yA,ydA,_,_,_=build(np.ones(len(OBS),bool),encA)
mcA=HistGradientBoostingRegressor(**P).fit(XA,yA); mdA=HistGradientBoostingRegressor(**P).fit(XA,ydA)
rate,hrate,dfac,drate=encA
G=np.zeros((m,12,7,24)); GD=np.zeros((m,12,7,24))
ii,mm,dd,hh=[a.ravel() for a in np.meshgrid(np.arange(m),np.arange(12),np.arange(7),np.arange(24),indexing='ij')]
mdoy=np.array([15,46,74,105,135,166,196,227,258,288,319,349])[mm]
def gx(rm):
    return np.column_stack([clon[ii],clat[ii],hh,dd,mm+1,np.sin(mdoy/365.25*2*np.pi),np.cos(mdoy/365.25*2*np.pi),np.isin(dd,[4,5]),np.full(len(ii),rm),
        np.log1p(rate[ii]),np.log1p(hrate[ii,hh]),dfac[ii,dd],np.log1p(drate[ii])]).astype(np.float32)
X0=gx(0); X1=gx(1)
g0=mcA.predict(X0); g1=mcA.predict(X1); gd0=mdA.predict(X0); gd1=mdA.predict(X1)
sel=(mm==2)|(mm==3)|(mm==1)
ramMul=[round(float(g1[sel&(hh==h)].sum()/g0[sel&(hh==h)].sum()),3) for h in range(24)]
ramMulD=[round(float(gd1[sel&(hh==h)].sum()/gd0[sel&(hh==h)].sum()),3) for h in range(24)]
cz,_=nearest_city(clon,clat)
dump({'cells':{'q':q.tolist(),'r':r.tolist(),'lon':np.round(clon,4).tolist(),'lat':np.round(clat,4).tolist(),'zone':cz.tolist(),'name':[place_name(a,b) for a,b in zip(clon,clat)],
   'wape':np.round(cw,3).tolist(),'n':tot[cells].tolist(),'rate':np.round(rate,3).tolist(),'drate':np.round(drate,2).tolist()},
  'grid':np.round(g0*10).astype(int).tolist(),'gridD':np.round(gd0).astype(int).tolist(),'ramMul':ramMul,'ramMulD':ramMulD,'ramadan':RAM,
  'metrics':res,'backtest':bt,'btCells':btc,'features':FEAT,'trainEnd':'2024-01-31','testStart':'2024-02-01',
  'observedMonths':[3,4,5,6,7,8,9,12,1,2],'level':'L0','s':LEVELS['L0']},D+'predict.json')
print('done',time.time()-t0)
