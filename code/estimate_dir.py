"""The folder of the distributional estimate's run that every table and figure draws, in one place.

code/figstyle.py and the scripts of Figure 3 (paper/figures/concept/lib/mixture.py, which runs without the
plotting libraries) both read ESTIMATE_DIR from here: "data/estimate" for the run of Liang and colleagues' version,
"data/estimate/adapted" for the adapted version. The variable RLUM_ESTIMATE_DIR names another run, such as a
rehearsal, without changing this file. Standard library only.
"""
import os

ESTIMATE_DIR = "data/estimate/adapted"   # the paper reports the adapted estimate
if os.environ.get("RLUM_ESTIMATE_DIR"):
    ESTIMATE_DIR = os.environ["RLUM_ESTIMATE_DIR"].replace("\\", "/").rstrip("/")
