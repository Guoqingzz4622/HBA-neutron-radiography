from pathlib import Path
import sys,tempfile,csv
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from common import files_and_times
from paper_export import evidence,raster
def check():
    with tempfile.TemporaryDirectory() as temp:
        p=Path(temp)
        for i in range(4):(p/('%04d.tif'%i)).touch()
        cfg=dict(input_dir=str(p),expected_frames=4,times_file='',allow_fixed_dt=False,fallback_dt_seconds=30)
        try:files_and_times(cfg)
        except ValueError:pass
        else:raise AssertionError('Silent exposure-time fallback accepted.')
        f=p/'times.csv';f.write_text('frame,time_seconds\n1,0\n2,37\n3,75\n4,112\n')
        cfg['times_file']=str(f);_,t,_=files_and_times(cfg);assert np.array_equal(t,[0,37,75,112])
        f.write_text('frame,time_seconds\n2,0\n1,37\n3,75\n4,112\n')
        try:files_and_times(cfg)
        except ValueError:pass
        else:raise AssertionError('Reordered time-frame mapping accepted.')
    p=np.array([.99,.01,.5,.99,np.nan,.99]);pair=np.array([1,1,1,0,1,1],bool);ref=np.array([0,0,0,0,0,1],bool)
    assert np.array_equal(evidence(p,pair,ref),[1,2,3,0,0,4])
    yy=np.array([3,4]);xx=np.array([7,8]);a=raster(np.array([True,False]),yy,xx,(7,3,9,5),fill=False)
    assert a.dtype==bool and a[0,0] and not a[1,1]
    print('PASS: explicit time policy, frame mapping, evidence support and cropped coordinate masks.')
if __name__=='__main__':check()
