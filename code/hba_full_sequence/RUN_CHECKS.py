"""Exact numerical and data-leakage checks, not scientific validation."""
from threadpoolctl import threadpool_limits
def main():
    from checks import check_exactness,check_v59_model,check_release
    with threadpool_limits(limits=1):
        for mode in ['independent','exponential']:
            check_exactness.BENCHMARK['individual_increment_correlation']=mode
            check_exactness.check()
        check_v59_model.check()
        check_release.check()
if __name__=='__main__':main()
