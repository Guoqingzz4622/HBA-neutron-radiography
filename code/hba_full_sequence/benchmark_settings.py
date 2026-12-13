from pathlib import Path
import CONFIG as C
from settings import TAG
BENCHMARK=dict(output_dir=str(Path(C.OUTPUT_ROOT)/TAG/'benchmark'),
 profile=C.BENCHMARK_PROFILE,seeds=list(C.BENCHMARK_SEEDS),
 jobs=[['model_consistent','fit'],['model_consistent','forecast'],
 ['missing_observations','interpolation'],['retreating_texture_stress','fit']],
 individual_increment_correlation=C.MODEL_MODE,frames=40,height=64,width=40,
 chains=4,warmup=1500,draws=8000,parameter_draws=C.POSTERIOR_DRAWS,
 pixel_chunk=128,max_rhat=1.01,min_ess=100.,run_geometry=True)
COMPLETE=dict(run_processing=C.RUN_REAL_ANALYSIS,
 run_real_validation=C.RUN_REAL_VALIDATION,run_benchmark=C.RUN_SYNTHETIC_BENCHMARK)
