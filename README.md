# HBA analysis of neutron radiographs of ice-bearing lunar regolith simulant

This repository contains analysis scripts and raw detector data for a time-resolved neutron radiography experiment conducted at the Energy-Resolved Neutron Imaging instrument of the China Spallation Neutron Source (user proposal P132025122800120).

- `raw_data/raw_count/` contains the 40 time-stamped sample exposures in acquisition order, with their original TIFF filenames.
- `raw_data/bright_field/` contains the three bright-field exposures used in the transmission correction.
- `code/` contains archived Python scripts for image processing, hierarchical Bayesian analysis, and postprocessing.

For the flat-field correction in ImageJ, subtract 600 detector counts from each sample image and the pixelwise median of the three bright-field images. Divide the corrected sample counts by the corrected bright-field median to obtain transmission. The analysis uses the negative natural logarithm of finite, positive transmission values.
