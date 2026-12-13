"""Small synthetic input-to-output exercise; short chains are not publication runs."""
from pathlib import Path
import tempfile
from threadpoolctl import threadpool_limits
from checks.check_standalone_pipeline import check
def main():
    with tempfile.TemporaryDirectory(prefix='neutron_smoke_') as temp,threadpool_limits(limits=1):
        root=Path(temp);check(root)
        from paper_export import export
        export(root/'output')
        import common as io
        ss=io.read_json(root/'output/run_identity.json')['settings']
        import numpy as np
        a=np.load(root/'output/model/segment_posterior/mean.npy',mmap_mode='r');b=np.load(root/'output/model/segment_posterior/sd.npy',mmap_mode='r')
        rm=np.load(root/'output/fit_review/review_mean.npy');rs=np.load(root/'output/fit_review/review_sd.npy')
        frames=sorted({int(t)-1 for t in ss['review_frames'] if 1<=int(t)<=len(a)})
        for j,t in enumerate(frames):
            assert np.allclose(a[t],rm[j],equal_nan=True,rtol=1e-5,atol=1e-7)
            assert np.allclose(b[t],rs[j],equal_nan=True,rtol=1e-5,atol=1e-7)
        a._mmap.close();b._mmap.close()
        print('PASS: full export and review marginal means/SD agree for identical parameter subsets.')
if __name__=='__main__':main()
