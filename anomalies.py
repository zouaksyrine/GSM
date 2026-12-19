import numpy as np, pandas as pd, time, sys
sys.path.insert(0,'/home/claude/work')
from common import *
from sklearn.ensemble import IsolationForest
t0=time.time(); D='/home/claude/out/data/'
z=np.load('/home/claude/work/feat.npz'); f={k:z[k] for k in z.files}
n=len(f['t']); good=f['good']; NDAYS=397; OBS=np.unique(f['day'])
dur=f['dur']; cls=f['cls']; flags=f['flags']
T0=int(pd.Timestamp('2023-03-01').value//10**9)
def ev(i):
    return {'t':int(f['t'][i]),'sl':None if np.isnan(f['slon'][i]) else round(float(f['slon'][i]),5),'sa':None if np.isnan(f['slat'][i]) else round(float(f['slat'][i]),5),
      'el':None if np.isnan(f['elon'][i]) else round(float(f['elon'][i]),5),'ea':None if np.isnan(f['elat'][i]) else round(float(f['elat'][i]),5),
      'dur':int(dur[i]),'dist':None if np.isnan(f['dist'][i]) else round(float(f['dist'][i]),3),'v':None if np.isnan(f['speed'][i]) else round(float(f['speed'][i]),1),
      'z':int(f['zone'][i]),'val':int(f['val'][i])}
rng=np.random.default_rng(3)
# A. rule-based data-quality checks
rules=[(1,'Missing start position','StartLongLat is empty: the event cannot be placed as a segment, only at its end point.'),
 (8,'Physically impossible move','Straight-line speed between start and end exceeds 250 km/h: at least one GPS fix is wrong.'),
 (4,'Coordinates outside Algeria','A position falls outside the national bounding box (e.g. sign flip or swapped lat/long).'),
 (16,'Zero or negative duration','TotalDuration is 0 s or the end time precedes the start time.'),
 (32,'Duration over 24 h','A single event lasting more than a day is more likely a stuck session than a real outage.'),
 (64,'Duration does not match timestamps','TotalDuration differs from EventEnd − EventStart by more than 2 s.'),
 (128,'Exact duplicate record','Same start time, positions and duration appear twice.'),
 (256,'Signal value outside 0–30%','EventValue should be below the 30% threshold that defines the alert.')]
dq=[]
for b,name,expl in rules:
    m=(flags&b)>0; idx=np.flatnonzero(m)
    ex=[ev(i) for i in (rng.choice(idx,min(12,len(idx)),replace=False) if len(idx) else [])]
    if b==8: ex=[ev(i) for i in idx[np.argsort(-f['speed'][idx])[:12]]]
    if b==32: ex=[ev(i) for i in idx[np.argsort(-dur[idx])[:12]]]
    dq.append({'flag':b,'name':name,'expl':expl,'n':int(m.sum()),'share':float(m.mean()),'ex':ex})
print('dq',time.time()-t0)
# B. surges at L1 cell-day and zone-day
def surges(key, valid, names_fn, minc, topk, rmin=3, zmin=6, bmin=2):
    u,inv=np.unique(key[valid],return_inverse=True); m=len(u)
    M=np.bincount(inv.astype(np.int64)*NDAYS+f['day'][valid],minlength=m*NDAYS).reshape(m,NDAYS)[:,OBS].astype(float)
    df=pd.DataFrame(M.T)
    base=df.shift(1).rolling(28,min_periods=14).median()
    mad=(df.shift(1)-base).abs().rolling(28,min_periods=14).median()
    B=base.to_numpy().T; MAD=mad.to_numpy().T
    ratio=M/np.maximum(B,1); zsc=(M-B)/np.maximum(1.4826*MAD,1)
    flag=(M>=minc)&(ratio>=rmin)&(zsc>=zmin)&(B>=bmin)
    ci,di=np.nonzero(flag); sc=np.log(ratio[ci,di])*np.log(M[ci,di])
    o=np.argsort(-sc)[:topk]; res=[]
    for j in o:
        c,dd=ci[j],di[j]
        res.append({'key':int(u[c]),'day':int(OBS[dd]),'n':int(M[c,dd]),'base':round(float(B[c,dd]),1),'ratio':round(float(ratio[c,dd]),1),'z':round(float(zsc[c,dd]),1),
          'name':names_fn(u[c]),'series':M[c,max(0,dd-28):dd+8].astype(int).tolist(),'sdays':OBS[max(0,dd-28):dd+8].tolist()})
    return res, int(flag.sum())
def l1name(k):
    q=(k//(1<<21))-OFF; r=(k%(1<<21))-OFF; lo,la=hex_center(q,r,LEVELS['L1']); return place_name(lo,la)
cell_s,ncell=surges(f['L1'],good,l1name,40,150)
for s in cell_s:
    q=(s['key']//(1<<21))-OFF; r=(s['key']%(1<<21))-OFF; lo,la=hex_center(q,r,LEVELS['L1']); s['lon']=float(lo); s['lat']=float(la); s['q']=int(q); s['r']=int(r)
zone_s,nzone=surges(f['zone'].astype(np.int64),good,lambda k:CITIES[k][0],80,60,rmin=1.8,zmin=5,bmin=10)
print('surges',ncell,nzone,time.time()-t0)
# global hourly spikes vs same hour-of-week median over prior 8 weeks
hb=((f['t']-T0)//3600).astype(np.int64); H=np.bincount(hb,minlength=NDAYS*24).astype(float)
obs_h=np.zeros(NDAYS*24,bool)
for d in OBS: obs_h[d*24:(d+1)*24]=True
Hs=pd.Series(np.where(obs_h,H,np.nan))
exp=np.full(len(H),np.nan)
for lag in range(1):
    pass
arr=np.stack([Hs.shift(168*k).to_numpy() for k in range(1,9)],1)
exp=np.nanmedian(arr,1)
hr=[]
okk=obs_h&~np.isnan(exp)&(np.sum(~np.isnan(arr),1)>=4)
rat=np.where(okk&(exp>=150),H/np.maximum(exp,1),0)
for i in np.argsort(-rat)[:40]:
    if rat[i]<1.6: break
    hr.append({'h':int(i),'n':int(H[i]),'exp':round(float(exp[i]),1),'ratio':round(float(rat[i]),2)})
drops=[]
ratd=np.where(okk&(exp>300),H/np.maximum(exp,1),9)
for i in np.argsort(ratd)[:25]:
    if ratd[i]>0.45: break
    drops.append({'h':int(i),'n':int(H[i]),'exp':round(float(exp[i]),1),'ratio':round(float(ratd[i]),2)})
print('hourly',time.time()-t0)
# C. Isolation Forest on events with both positions
cand=np.flatnonzero(good&(cls!=4)&(dur>0))
samp=rng.choice(cand,1_500_000,replace=False)
hr_share=np.bincount(f['hour'][cand],minlength=24)/len(cand)
def X_(i):
    h=f['hour'][i]
    return np.column_stack([np.log1p(dur[i]),np.log1p(f['dist'][i]*1000),np.log1p(f['speed'][i]),f['val'][i],np.sin(h/24*2*np.pi),np.cos(h/24*2*np.pi)])
Xs=X_(samp)
iso=IsolationForest(n_estimators=150,max_samples=4096,contamination='auto',random_state=0,n_jobs=2).fit(Xs[:300000])
sc=-iso.score_samples(Xs)
thr=np.quantile(sc,0.99)
srt=np.sort(dur[cand]); srd=np.sort(f['dist'][cand]); srv=np.sort(f['speed'][cand]); srval=np.sort(f['val'][cand])
def pct(sorted_,x): return min(99.99,np.searchsorted(sorted_,x)/len(sorted_)*100)
def fmt_d(s):
    return f"{s/3600:.1f} h" if s>=3600 else (f"{s/60:.0f} min" if s>=60 else f"{s:.0f} s")
def fmt_km(k): return f"{k:.1f} km" if k>=1 else f"{k*1000:.0f} m"
top=np.argsort(-sc)[:2000]
# keep diverse: at most 300 with distinct reasons
ml=[]
for j in top:
    i=samp[j]; reasons=[]
    pdur=pct(srt,dur[i]); pdi=pct(srd,f['dist'][i]); psp=pct(srv,f['speed'][i]); pv=pct(srval,f['val'][i]); hs=hr_share[f['hour'][i]]*100
    if pdur>99: reasons.append(f"duration {fmt_d(dur[i])} is longer than {pdur:.2f}% of events")
    elif pdur<1: reasons.append(f"duration {fmt_d(dur[i])} is unusually short")
    if pdi>99: reasons.append(f"moved {fmt_km(f['dist'][i])}, more than {pdi:.2f}% of events")
    if psp>99.5: reasons.append(f"implied speed {f['speed'][i]:.0f} km/h")
    if f['dist'][i]<0.02 and dur[i]>3600: reasons.append("no movement at all during the outage")
    if pv<1: reasons.append(f"signal at {f['val'][i]:.0f}%, among the weakest {max(pv,0.01):.2f}%")
    if hs<2.5: reasons.append(f"occurred at {int(f['hour'][i]):02d}h, an hour with only {hs:.1f}% of events")
    if not reasons: reasons.append("rare combination of duration, movement and signal level")
    e=ev(i); e['score']=round(float(sc[j]),3); e['why']='; '.join(reasons); e['c']=int(cls[i])
    ml.append(e)
    if len(ml)>=300: break
# anomaly rate per L1 cell (in sample) and per zone
an=sc>=thr
zr=np.bincount(f['zone'][samp],an,minlength=len(CITIES))/np.maximum(np.bincount(f['zone'][samp],minlength=len(CITIES)),1)
u,inv=np.unique(f['L1'][samp],return_inverse=True)
cn=np.bincount(inv); ca=np.bincount(inv,an)
q=(u//(1<<21))-OFF; r=(u%(1<<21))-OFF
keep=cn>=50
cells={'q':q[keep].tolist(),'r':r[keep].tolist(),'n':cn[keep].tolist(),'a':ca[keep].astype(int).tolist()}
# score histogram
hist=np.histogram(sc,bins=40)
dump({'dq':dq,'cellSurges':cell_s,'nCellSurges':ncell,'zoneSurges':zone_s,'nZoneSurges':nzone,'hourSpikes':hr,'hourDrops':drops,
 'ml':ml,'mlThr':float(thr),'mlRateZone':np.round(zr*100,2).tolist(),'mlCells':cells,'scoreHist':[hist[0].tolist(),np.round(hist[1],3).tolist()],
 'mlSample':len(samp),'mlFeatures':['log duration','log distance','log speed','signal value','hour (sin)','hour (cos)']},D+'anomalies.json')
print('done',time.time()-t0)
print(ml[0]['why']); print(ml[50]['why']); print(cell_s[0]['name'],cell_s[0]['n'],cell_s[0]['base'])
