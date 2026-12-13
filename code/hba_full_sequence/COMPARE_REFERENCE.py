"""Compare fresh baseline summaries with archived reference numbers; no pass gate."""
from pathlib import Path
import csv
import common as io
from settings import SETTINGS
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def main():
    root=Path(SETTINGS['output_dir']);ref=Path(__file__).parent/'provenance';result=[]
    for name,old,new,keys,metrics in [
        ('global',ref/'reference_global_local_metrics.csv',root/'joint_products/global_local_metrics.csv',['frame','region'],['mean_attenuation_median','spatial_sd_median','fixed_support_change_from_first_median']),
        ('interpolation',ref/'reference_interpolation_scores.csv',root/'validation/interpolation/prediction_scores.csv',['domain','frame'],['RMSE','predictive_interval_coverage','mean_predictive_interval_width']),
        ('forecast',ref/'reference_forecast_scores.csv',root/'validation/forecast/prediction_scores.csv',['domain','frame'],['RMSE','predictive_interval_coverage','mean_predictive_interval_width'])]:
        if not new.exists():continue
        lookup={tuple(r[k] for k in keys):r for r in read(old)}
        for r in read(new):
            key=tuple(r[k] for k in keys)
            if key not in lookup:continue
            for m in metrics:
                try:a=float(lookup[key][m]);b=float(r[m])
                except (ValueError,KeyError):continue
                result.append(dict(task=name,identity=str(key),metric=m,reference=a,current=b,difference=b-a))
    io.write_csv(root.parent/'reference_comparison.csv',result)
    print('Reference comparison written. Monte Carlo differences are not a model-improvement test.')
if __name__=='__main__':main()
