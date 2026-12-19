import numpy as np, pandas as pd, time, sys
sys.path.insert(0,'/home/claude/work')
from common import *
t0=time.time()
z=np.load('/home/claude/work/events.npz'); d={k:z[k] for k in z.files}
n=len(d['t']); print(n)
slon,slat,elon,elat=d['slon'],d['slat'],d['elon'],d['elat']
dur=np.nan_to_num(d['dur'],nan=-1).astype(np.float32); dur2=np.nan_to_num(d['dur2'],nan=-1)
ms=np.isnan(slon)|np.isnan(slat); me=np.isnan(elon)|np.isnan(elat)
lon=np.where(ms,elon,slon).astype(np.float32); lat=np.where(ms,elat,slat).astype(np.float32)
def outb(a,b): return ~((a>=BBOX[0])&(a<=BBOX[2])&(b>=BBOX[1])&(b<=BBOX[3]))
ob=(outb(slon,slat)&~ms)|(outb(elon,elat)&~me)
dist=np.where(ms|me,np.nan,haversine(slon.astype('f8'),slat.astype('f8'),elon.astype('f8'),elat.astype('f8'))).astype(np.float32)
speed=(dist/np.maximum(dur,1)*3600).astype(np.float32)
imp=(speed>250)&(dist>1)
flags=np.zeros(n,np.int16)
flags|=ms*1; flags|=me*2; flags|=ob*4; flags|=imp*8; flags|=(dur<=0)*16; flags|=(dur>86400)*32
flags|=((np.abs(dur-dur2)>2)|(dur2<0))*64
val=np.nan_to_num(d['val'],nan=-1); flags|=((val<0)|(val>=30))*256
df=pd.DataFrame({'t':d['t'],'a':slon,'b':slat,'c':elon,'e':elat,'dur':dur})
dup=df.duplicated().to_numpy(); flags|=dup*128; del df
cls=np.full(n,2,np.int8)
cls[dur<120]=1
cls[(dist<0.3)|(speed<3)]=0
cls[ob|imp|(dist>400)]=3
cls[ms|me]=4
ts=pd.to_datetime(d['t'],unit='s')
day=((d['t']-int(pd.Timestamp('2023-03-01').value//10**9))//86400).astype(np.int16)
hour=ts.hour.to_numpy().astype(np.int8); dow=ts.dayofweek.to_numpy().astype(np.int8); mon=ts.month.to_numpy().astype(np.int8)
good=~me|~ms
good&=~outb(lon,lat)
zone,zd=nearest_city(np.nan_to_num(lon),np.nan_to_num(lat))
zone[~good]=-1
out=dict(t=d['t'],dur=dur,val=val.astype(np.float32),lon=lon,lat=lat,slon=slon,slat=slat,elon=elon,elat=elat,dist=dist,speed=speed,
 flags=flags,cls=cls,day=day,hour=hour,dow=dow,mon=mon,zone=zone,good=good)
for L,s in LEVELS.items():
    q,r=hex_id(np.nan_to_num(lon),np.nan_to_num(lat),s)
    out[L]=np.where(good,(q+OFF)*(1<<21)+(r+OFF),-1)
np.savez('/home/claude/work/feat.npz',**out)
print('done',time.time()-t0)
print('class shares',np.bincount(cls)/n)
for b,name in [(1,'miss start'),(2,'miss end'),(4,'out bbox'),(8,'impossible'),(16,'dur<=0'),(32,'dur>24h'),(64,'mismatch'),(128,'dup'),(256,'val')]:
    print(name,int(((flags&b)>0).sum()))
for L in LEVELS: print(L,len(np.unique(out[L][good])))
print('days observed',len(np.unique(day)))
