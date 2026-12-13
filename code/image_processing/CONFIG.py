# -*- coding: utf-8 -*-
"""Edit only this file. Inputs are corrected quantitative transmission TIFFs."""
INPUT_DIR = r'G:\Bayesian_Unet\Bayesian\升华_crop'
ROI_MASK = r'G:\Bayesian_Unet\Bayesian\chamber_roi.tif'
OUTPUT_ROOT = r'G:\Bayesian_Unet\Unet\continuous_analysis_V58R2_results'
TIMES_FILE = ''  # optional one-column CSV, or frame,time_seconds with a header
TRANSMISSION_SCALE = 1.0
MODEL_MODE = 'independent'  # V5.8 equations; 'exponential' selects the V5.9 candidate
EXPECTED_FRAMES = 40
POSTERIOR_DRAWS = 128
RUN_REAL_ANALYSIS = True
RUN_REAL_VALIDATION = False
RUN_SYNTHETIC_BENCHMARK = False
MAKE_FIGURES = True
BENCHMARK_SEEDS = [20261031]  # add independent seeds for further checks
BENCHMARK_PROFILE = 'standard'  # quick = software check only
EXPORT_ALL_NATIVE_TIFFS = False  # full NPY fields retained; selected native TIFFs always exported
SELECTED_FRAMES = [1, 20, 40]
PIXEL_CHUNK = 2048
BLAS_THREADS = 1

# V58R2 sampler repair: old draws inform proposals only; all output draws are NEW.
SAMPLER_PILOT_DIR = r'G:\Bayesian_Unet\Unet\continuous_analysis_V58R1_results\baseline_independent\real\model'
SAMPLER_WARMUP = 6000
SAMPLER_DRAWS = 8000
SAMPLER_JUMP_EVERY = 5
SAMPLER_JUMP_DF = 7.0
SAMPLER_JUMP_SCALE = 1.15
REQUIRE_SAMPLING_PASS = True
