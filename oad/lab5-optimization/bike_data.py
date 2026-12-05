"""Train-only preprocessing shared by labs 5 and 6; no target leakage."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd

R=Path(__file__).resolve().parent
FEATURES=['Hour','Temperature','Humidity','Wind','WorkingDay','Holiday','Year']
SOURCE='https://www.kaggle.com/datasets/lakshmi25npathi/bike-sharing-dataset'

def prepare_data():
    path=R/'data/hour.csv';raw=pd.read_csv(path)
    assert len(raw)>=10000
    duplicates=int(raw.duplicated().sum())
    assert duplicates==0
    # Domain constraints, not deletion of merely rare observations.
    checks={'hr':(0,23),'temp':(0,1),'hum':(0,1),'windspeed':(0,1),
            'workingday':(0,1),'holiday':(0,1),'yr':(0,1),'cnt':(0,np.inf)}
    invalid={c:int((~raw[c].between(lo,hi)&raw[c].notna()).sum()) for c,(lo,hi) in checks.items()}
    assert invalid['cnt']==0 and raw.cnt.notna().all()
    clean=raw.copy()
    for c,(lo,hi) in checks.items():
        if c!='cnt':clean.loc[~clean[c].between(lo,hi),c]=np.nan
    X=pd.DataFrame({'Hour':clean.hr,'Temperature':clean.temp*41,'Humidity':clean.hum*100,
        'Wind':clean.windspeed*67,'WorkingDay':clean.workingday,'Holiday':clean.holiday,'Year':clean.yr}).astype(float)
    # Split dates as groups: no hour of a validation/test day appears in train.
    # A random date split estimates similar-day interpolation, not future forecasting.
    dates=np.sort(raw.dteday.unique());rng=np.random.default_rng(24);rng.shuffle(dates)
    a=int(.7*len(dates));b=int(.85*len(dates))
    ids=tuple(np.flatnonzero(raw.dteday.isin(ds)) for ds in [dates[:a],dates[a:b],dates[b:]])
    tr,va,te=ids
    med=X.iloc[tr].median();X=X.fillna(med)
    mean=X.iloc[tr].mean();std=X.iloc[tr].std(ddof=0);assert (std>0).all()
    scaled=(X-mean)/std;y=raw.cnt.to_numpy()/1000
    data={name:{s:frame.iloc[ix].to_numpy() for s,ix in zip(['train','val','test'],ids)}
          for name,frame in [('unscaled',X),('scaled',scaled)]}
    assert all(np.isfinite(z).all() for v in data.values() for z in v.values())
    for i in range(3):
        for j in range(i):assert not set(raw.iloc[ids[i]].dteday)&set(raw.iloc[ids[j]].dteday)
    meta={'source':SOURCE,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'rows':len(raw),
          'features':FEATURES,'split_counts':dict(zip(['train','val','test'],map(len,ids))),
          'split':'random day groups, seed 24; similar days, not future forecasting',
          'missing_raw':int(raw.isna().sum().sum()),'duplicates':duplicates,'invalid':invalid,
          'medians':med.to_dict(),'mean':mean.to_dict(),'std':std.to_dict(),
          'target_unit':'thousand rentals/hour','epsilon':1e-6,'seed':24,
          'zero_wind_count':int(raw.windspeed.eq(0).sum()),'missing_hours':int(len(dates)*24-len(raw))}
    # Statistical extreme counts are descriptive; no automatic clipping.
    q=X.iloc[tr].quantile([.25,.75]);iqr=q.loc[.75]-q.loc[.25]
    meta['iqr_flags']={c:int(((X[c]<q.loc[.25,c]-1.5*iqr[c])|(X[c]>q.loc[.75,c]+1.5*iqr[c])).sum())
                       for c in ['Temperature','Humidity','Wind']}
    return data,dict(zip(['train','val','test'],[y[ix] for ix in ids])),meta,ids,X,scaled

if __name__=='__main__':
    d,y,m,ids,x,z=prepare_data();out=R/'output';out.mkdir(exist_ok=True)
    (out/'data_audit.json').write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(m,ensure_ascii=False,indent=2))
