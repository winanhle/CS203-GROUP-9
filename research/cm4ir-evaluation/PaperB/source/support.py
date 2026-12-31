"""Post hoc design diagnostic for a later equal-displacement experiment.
Only measured first-input displacement enters this calculation.
"""
from pathlib import Path
import pandas as pd
P=Path(__file__).resolve().parents[1]/'analysis'
def support():
    x=pd.read_csv(P/'observations.csv')
    x=x[x.direction.isin(['plus','minus'])].copy()
    x['input_rms']=x.input_energy**0.5
    key=['noise','identity','draw','operator','solver','direction']
    t=x.groupby(key+['stage']).input_rms.agg(['min','max','size']).unstack('stage')
    assert len(t)==168 and (t['size']==3).all().all()
    y=t['min'].add_suffix('_min').join(t['max'].add_suffix('_max'))
    y['lower']=t['min'].max(axis=1)
    y['upper']=t['max'].min(axis=1)
    y['overlap']=y.lower<=y.upper
    y['max_late_over_min_early']=t['max'][4]/t['min'][2]
    y.to_csv(P/'support_by_direction.csv')
    print(y.groupby(['noise','operator','solver']).agg(
        rays=('overlap','size'),overlaps=('overlap','sum'),
        low=('max_late_over_min_early','min'),high=('max_late_over_min_early','max')))
if __name__=='__main__':support()
