"""Release identity is separate from statistical-model identity."""
from pathlib import Path
RELEASE = 'V58R2-20261114'
INFERENCE_FILES = ['common.py','data_io.py','domain_geometry.py','layered_dataset.py',
 'layered_model.py','exact_gradient.py','stable_sampler.py','pilot_proposal.py','sampler_primitives.py',
 'conditioning.py','joint_states.py','noise_calibration.py','workflow.py','release_meta.py']
def model_id(cfg):
 return 'FIXED-FIELD-'+RELEASE+'-'+cfg.get('individual_increment_correlation','independent').upper()
def description(cfg):
 mode=cfg.get('individual_increment_correlation','independent')
 return ('V5.8-equation reproduction' if mode=='independent' else 'V5.9 correlated-increment candidate')+'; fixed-coordinate Gaussian collapse; full-metric MALA; optional frozen same-target block independence proposals'
def source_hashes():
 import common as io
 root=Path(__file__).parent
 return {n:io.sha(root/n) for n in INFERENCE_FILES}
