[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20644556-blue)](https://doi.org/10.5281/zenodo.20644556)

# SOLERwave

SOLERwave is a python tool developed to facilitate the investigation of large-scale coronal waves and Moreton waves.
It consists of the wave tracing tool itself and accompanying functions for file loading and handeling.

## Setup
SOLERwave requires a Python installation of 3.12. 

Further, required packages are

* jupyter 1.1. 
* numpy 2.4.
* astropy 7.2.
* sunpy 7.1. [all] 
* numba 0.65.1 
* aiapy 0.12.0 
* moviepy 2.2.

Installation of all packages with correct version can be done using the requirement.txt file using the **pip install -r requirements.txt** in the terminal. 
NOTE: it is recommended to run SOLERwave in its own virtual environment to avoid conflicts with other packages/package version.



## Download Observations

To Download new Observations, follow the Load_new_event Jupyter Notebook. ** !! DO NOT EXECUTE the whole Notebook at once, but cell by cell !!**.
It contains multiple examples, you might not want to download and preprocess all of them at the same time. 

Currently the following Instruments are supported/ have been tested:
- SDO/AIA
- STEREO/SECHII
- SOLO/EUI/FSI <sup>1</sup>
- GONG H-alpha <sup>2</sup>
- Kanzelhoehe H-alpha

<sup>1</sup> (Due to its low observation cadence of ~ 10 min, wave tracing is often not possible) <br>
<sup>2</sup> (Download is observatory specific)

## Wave Tracing Tool
In order to use the tool on the downloaded data, one of the pre-programmed Jupyter notebooks for 
events should be used. Currently two are included: for the EUV observations based on a wave observed

- One for the wave observed on the 6th September 2011 by SDO/AIA in 211 Angstrom (SOLERwave_Event_Study_Notebook)
- One demonstrating the observation of a Moreton Wave on March 29th, 2014 in H-alpha (SOLERwave_Event_Study_Notebook_H-alpha)

## Citation

If you use the tool, please cite "Baumgartner-Steinleitner et al. 2026 "**[ADS/SciX](https://scixplorer.org/abs/2026SoPh..301..102B/abstract)**, (doi = 10.1007/s11207-026-02690-6) 

Please also refer to the used Release Version of the tool (i.e. vx.x) with its Zenodo doi to allow reproducibility. (Zenodo doi = 10.5281/zenodo.20644556)

Release V1.0 (SOLERwave tool with Single-Sector Analysis) of the tool can be also cited via zenodo: [10.5281/zenodo.20644556](https://doi.org/10.5281/zenodo.20644556) 

**Note that this git repo holds a newer, unreleased version!**

## Miscellaneous
This project has received funding from the European Union's Horizon Europe research and innovation program under grant agreement No 101134999.  As part of the grant agreement the tool will be made public.
