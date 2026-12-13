"""One reproducible entry; fitting, export and plotting remain separate stages."""
from pathlib import Path
from contextlib import redirect_stdout,redirect_stderr
import argparse,datetime,sys,traceback
import CONFIG as C
import common as io
from release_meta import RELEASE
class Tee:
    def __init__(self,*streams):self.streams=streams
    def write(self,s):
        for f in self.streams:f.write(s);f.flush()
        return len(s)
    def flush(self):
        for f in self.streams:f.flush()

def main(only=None):
    from settings import SETTINGS,MCMC,VALIDATION,TAG
    from benchmark_settings import BENCHMARK
    from threadpoolctl import threadpool_limits
    mode=only or argparse.ArgumentParser().parse_args().__dict__.get('only','all')
    root=Path(C.OUTPUT_ROOT)/TAG;root.mkdir(parents=True,exist_ok=True)
    real=Path(SETTINGS['output_dir']);broot=Path(BENCHMARK['output_dir'])/BENCHMARK['profile']
    def enabled(name,flag):return mode==name or (mode=='all' and flag)
    with (root/'execution.log').open('a',encoding='utf-8') as log:
      with redirect_stdout(Tee(sys.stdout,log)),redirect_stderr(Tee(sys.stderr,log)),threadpool_limits(limits=C.BLAS_THREADS):
        print('\n[START]',datetime.datetime.now().isoformat(),RELEASE,'mode',mode,flush=True)
        try:
            if mode=='preflight' or enabled('real',C.RUN_REAL_ANALYSIS) or enabled('validation',C.RUN_REAL_VALIDATION):
                from preflight import check
                check(dict(SETTINGS),dict(MCMC))
            if enabled('real',C.RUN_REAL_ANALYSIS):
                from workflow import run
                run(dict(SETTINGS),dict(MCMC))
                from paper_export import export
                export(real)
            if mode=='export':
                from RUN_EXPORT_REFIT import run
                run(real)
                from paper_export import export
                export(real)
            if enabled('validation',C.RUN_REAL_VALIDATION):
                from workflow import validate
                validate(dict(SETTINGS),dict(MCMC),dict(VALIDATION))
            if enabled('benchmark',C.RUN_SYNTHETIC_BENCHMARK):
                from benchmark_current import run
                broot=run(dict(BENCHMARK))
            if mode=='figures' or (mode in ['all','real','export'] and C.MAKE_FIGURES):
                from plot_publication import make_all
                try:
                    figures=make_all(real,broot)
                    io.write_json(root/'plotting_status.json',dict(completed=True,output=str(figures)))
                except Exception as e:
                    print('[PLOTTING ONLY FAILED]',repr(e),'Numerical results are retained. Run PLOT_RESULTS.py after correcting the plotting/font issue.',flush=True)
                    io.write_json(root/'plotting_status.json',dict(completed=False,error=repr(e)))
                    if mode=='figures':raise
            if mode!='preflight':
                from paper_export import review_packet
                review_packet(real,broot)
            io.write_json(root/'pipeline_status.json',dict(completed=True,release=RELEASE,mode=mode,
                real_output=str(real),benchmark_output=str(broot),
                scope='Completion is not a statement that MCMC/PPC/coverage pass. Read per-task diagnostics.'))
            print('[COMPLETE]',root,flush=True)
        except Exception as e:
            io.write_json(root/'pipeline_status.json',dict(completed=False,release=RELEASE,mode=mode,error=repr(e)))
            traceback.print_exc();raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--only',choices=['all','real','validation','benchmark','figures','export','preflight'],default='all')
    main(p.parse_args().only)
