import numpy as np, pandas as pd, time, sys
sys.path.insert(0,'/home/claude/work')
from common import *
t0=time.time(); D='/home/claude/out/data/'
z=np.load('/home/claude/work/feat.npz'); f={k:z[k] for k in z.files}
n=len(f['t']); good=f['good']; NDAYS=397; OBS=np.unique(f['day'])
dur=np.clip(f['dur'],0,86400).astype('f8'); cls=f['cls']
gmean=dur[good].mean()
meta={'n':int(n),'nGood':int(good.sum()),'days':int(len(OBS)),'start':'2023-03-01','end':'2024-03-31',
 'obsDays':OBS.tolist(),'totalDurH':float(dur.sum()/3600),'meanDur':float(dur.mean()),'medianDur':float(np.median(dur)),
 'globalMeanDur':float(gmean),'levels':LEVELS,'KX':KX,'KY':KY,'cities':CITIES,
 'clsShare':(np.bincount(cls,minlength=5)/n).tolist(),'clsN':np.bincount(cls,minlength=5).tolist()}
mon_idx=((pd.to_datetime(f['t'],unit='s').year.to_numpy()-2023)*12+f['mon']-3).astype(np.int16)  # 0..12
persist=(cls==0)&(dur>=600)
hexes={}
for L,s in LEVELS.items():
    ids=f[L][good]; u,inv=np.unique(ids,return_inverse=True); m=len(u)
    dg=dur[good]; cg=cls[good]
    N=np.bincount(inv,minlength=m); SD=np.bincount(inv,dg,minlength=m)
    pd_=np.unique(inv.astype(np.int64)*1000+f['day'][good]); rec=np.bincount((pd_//1000).astype(np.int64),minlength=m)
    C=[np.bincount(inv,cg==k,minlength=m) for k in range(5)]
    P=np.bincount(inv,persist[good],minlength=m)
    V=np.bincount(inv,f['val'][good],minlength=m)
    q=(u//(1<<21))-OFF; r=(u%(1<<21))-OFF
    lon,lat=hex_center(q,r,s)
    keep=N>=(3 if L=='L3' else 1)
    k=20
    o={'q':q[keep],'r':r[keep],'n':N[keep],'sd':np.round(SD[keep]/60).astype(int),
       'md':np.round(SD[keep]/N[keep]).astype(int),'eb':np.round((SD[keep]+k*gmean)/(N[keep]+k)).astype(int),
       'rec':rec[keep],'loc':np.round(C[0][keep]/N[keep]*100).astype(int),'sh':np.round(C[1][keep]/N[keep]*100).astype(int),
       'pm':np.round(C[2][keep]/N[keep]*100).astype(int),'gps':np.round(C[3][keep]/N[keep]*1000).astype(int),
       'inc':np.round(C[4][keep]/N[keep]*100).astype(int),'per':P[keep].astype(int),'val':np.round(V[keep]/N[keep],1)}
    if L in('L0','L1'):
        hp=np.bincount(inv*24+f['hour'][good].astype(np.int64),minlength=m*24).reshape(m,24)[keep]
        mp=np.bincount(inv*13+mon_idx[good],minlength=m*13).reshape(m,13)[keep]
        o['hp']=hp; o['mp']=mp
    hexes[L]=dict(o,lon=lon[keep],lat=lat[keep],inv=inv,u=u,keep=keep)
    out={kk:(vv.tolist()) for kk,vv in o.items()}
    out['s']=s; dump(out,D+f'hex_{L}.json'); print(L,keep.sum(),time.time()-t0)
# priority (L1)
h=hexes['L1']; N=h['n']; ok=N>=300
def pr(x): return pd.Series(x).rank(pct=True).to_numpy()
score=np.where(ok,(pr(h['sd'])+pr(h['rec'])+pr(h['per'])+pr(h['eb']))/4,0)
top=np.argsort(-score)[:20]
pri=[]
for i in top:
    hp=np.array(h['hp'][i]); 
    pri.append({'q':int(h['q'][i]),'r':int(h['r'][i]),'lon':float(h['lon'][i]),'lat':float(h['lat'][i]),'name':place_name(h['lon'][i],h['lat'][i]),
     'score':round(float(score[i])*100,1),'n':int(N[i]),'sdH':round(h['sd'][i]/60,1),'md':int(h['md'][i]),'rec':int(h['rec'][i]),'per':int(h['per'][i]),
     'loc':int(h['loc'][i]),'pm':int(h['pm'][i]),'sh':int(h['sh'][i]),'peak':int(hp.argmax())})
meta['priority']=pri
# zones
zg=f['zone']; Z=len(CITIES); zz=zg[good]
zN=np.bincount(zz,minlength=Z); zSD=np.bincount(zz,dur[good],minlength=Z)
zday=np.bincount(zz.astype(np.int64)*NDAYS+f['day'][good],minlength=Z*NDAYS).reshape(Z,NDAYS)
zhow=np.bincount(zz.astype(np.int64)*168+f['dow'][good].astype(np.int64)*24+f['hour'][good],minlength=Z*168).reshape(Z,168)
zdur_day=np.bincount(zz.astype(np.int64)*NDAYS+f['day'][good],dur[good],minlength=Z*NDAYS).reshape(Z,NDAYS)
zcls=np.bincount(zz.astype(np.int64)*5+cls[good],minlength=Z*5).reshape(Z,5)
zones=[{'name':CITIES[i][0],'lat':CITIES[i][1],'lon':CITIES[i][2],'n':int(zN[i]),'sdH':round(zSD[i]/3600,1),'md':round(zSD[i]/max(zN[i],1)),
  'rec':int((zday[i]>0).sum()),'cls':zcls[i].tolist(),'day':zday[i].tolist(),'dayDur':np.round(zdur_day[i]/60).astype(int).tolist(),'how':zhow[i].tolist()} for i in range(Z)]
dump(zones,D+'zones.json')
# temporal 10-min bins
b=((f['t']-int(pd.Timestamp('2023-03-01').value//10**9))//600).astype(np.int64); NB=NDAYS*144
t10n=np.bincount(b,minlength=NB); t10d=np.round(np.bincount(b,dur,minlength=NB)/60).astype(int)
# duration histogram per month (log bins)
edges=np.array([0,15,30,60,120,300,600,1200,1800,3600,7200,1e9])
dh=np.zeros((13,len(edges)-1),int)
bi=np.clip(np.searchsorted(edges,dur,side='right')-1,0,len(edges)-2)
np.add.at(dh,(mon_idx,bi),1)
cls_day=np.bincount(f['day'].astype(np.int64)*5+cls,minlength=NDAYS*5).reshape(NDAYS,5)
dump({'n':t10n.tolist(),'d':t10d.tolist(),'durEdges':edges[:-1].tolist(),'durHist':dh.tolist(),'clsDay':cls_day.tolist()},D+'temporal.json')
# mobility 2D histogram log10 distance (m) x log10 duration (s)
both=(cls!=4)&(f['dur']>0)
ld=np.log10(np.clip(f['dist'][both]*1000,1,1e6)); lt=np.log10(np.clip(f['dur'][both],1,1e5))
NBX,NBY=56,50
ix=np.clip((ld/6*NBX).astype(int),0,NBX-1); iy=np.clip((lt/5*NBY).astype(int),0,NBY-1)
H=np.zeros((4,NBY,NBX),np.int64)
np.add.at(H,(cls[both],iy,ix),1)
# speed dist + segment sample
rng=np.random.default_rng(7); seg=[]
idx_all=np.arange(n)
for k,cnt in [(0,900),(1,900),(2,900),(3,500)]:
    pool=idx_all[(cls==k)&good]
    pick=rng.choice(pool,min(cnt,len(pool)),replace=False); seg.append(pick)
pool=idx_all[(cls==0)&good&(dur>=1800)]; seg.append(rng.choice(pool,min(300,len(pool)),replace=False))
seg=np.unique(np.concatenate(seg))
segs={'t':f['t'][seg].tolist(),'sl':np.round(f['slon'][seg],5).tolist(),'sa':np.round(f['slat'][seg],5).tolist(),
 'el':np.round(f['elon'][seg],5).tolist(),'ea':np.round(f['elat'][seg],5).tolist(),'dur':f['dur'][seg].astype(int).tolist(),
 'dist':np.round(f['dist'][seg],3).tolist(),'v':np.round(f['speed'][seg],1).tolist(),'c':cls[seg].tolist(),'z':f['zone'][seg].tolist(),'val':f['val'][seg].astype(int).tolist()}
sp_edges=[0,1,3,10,30,60,90,130,250,1e9]
sph=[np.histogram(f['speed'][(cls==k)],bins=sp_edges)[0].tolist() for k in range(4)]
pers_dur=np.histogram(dur[cls==0],bins=edges)[0].tolist()
mob_dur=[np.histogram(dur[cls==k],bins=edges)[0].tolist() for k in range(5)]
dump({'H':H.tolist(),'nbx':NBX,'nby':NBY,'seg':segs,'spEdges':sp_edges[:-1],'sph':sph,'durByCls':mob_dur,
      'medDist':[float(np.nanmedian(f['dist'][cls==k])) if k<4 else None for k in range(5)],
      'medDur':[float(np.median(dur[cls==k])) for k in range(5)]},D+'mobility.json')
dump(meta,D+'meta.json')
np.save('/home/claude/work/L1keep.npy',hexes['L1']['u'][hexes['L1']['keep']])
print('done',time.time()-t0)
