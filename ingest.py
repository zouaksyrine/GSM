import sys, os, glob, numpy as np, pandas as pd, time
root=sys.argv[1]; out=sys.argv[2]
files=sorted(glob.glob(os.path.join(root,'*','*.csv')))
cols=['desc','sd','st','ed','et','val','dur','s','e']
parts=[]; t0=time.time(); bad=0
def ll(s):
    sp=s.str.split(',',n=1,expand=True)
    if sp.shape[1]<2: return np.full(len(s),np.nan,'f4'),np.full(len(s),np.nan,'f4')
    return pd.to_numeric(sp[0].str.strip(),errors='coerce').to_numpy('f4'), pd.to_numeric(sp[1].str.strip(),errors='coerce').to_numpy('f4')
def hms(s):
    sp=s.str.split(':',expand=True)
    sp=sp.apply(pd.to_numeric,errors='coerce')
    if sp.shape[1]==3: return (sp[0]*3600+sp[1]*60+sp[2]).to_numpy()
    return np.full(len(s),np.nan)
for f in files:
    with open(f,'rb') as fh: first=fh.readline().decode('utf-8-sig','replace')
    sep=';' if first.count(';')>first.count(',') else ','
    df=pd.read_csv(f,sep=sep,header=0,names=cols,dtype=str,encoding='utf-8-sig',on_bad_lines='skip',engine='c')
    df=df[df.sd.notna()&df.st.notna()]
    start=pd.to_datetime(df.sd+' '+df.st,format='%d/%m/%Y %H:%M:%S',errors='coerce')
    end=pd.to_datetime(df.ed+' '+df.et,format='%d/%m/%Y %H:%M:%S',errors='coerce')
    ok=start.notna().to_numpy(); bad+=(~ok).sum()
    sl,sa=ll(df.s.fillna('')); el,ea=ll(df.e.fillna(''))
    d=hms(df.dur.fillna(''))
    d2=((end-start).dt.total_seconds()).to_numpy()
    d=np.where(np.isnan(d),d2,d)
    parts.append(pd.DataFrame({'t':start.to_numpy()[ok].astype('datetime64[s]').astype('int64'),
      'dur':d[ok].astype('f4'),'dur2':d2[ok].astype('f4'),'val':pd.to_numeric(df.val,errors='coerce').to_numpy('f4')[ok],
      'slon':sl[ok],'slat':sa[ok],'elon':el[ok],'elat':ea[ok]}))
all_=pd.concat(parts,ignore_index=True)
print(len(all_),'rows; bad dates',bad,'time',time.time()-t0)
np.savez(out,**{c:all_[c].to_numpy() for c in all_.columns})
