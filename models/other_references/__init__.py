"""OISST Reference collection. Importing this package does not launch a job."""
import json
from pathlib import Path

NAMES=json.loads(Path(__file__).with_name("catalog.json").read_text())
SEEDS=(41,73,101)
GEN=("ddpm","latent","dyffusion","residual")
LEADS=(1,3,7,14,30)
MEMBERS={k:24 if k in GEN or k=="clim24" else 3 if k=="deep" else 1 for k in NAMES}

def tag(name,seed=None):
    if name not in NAMES or (seed not in SEEDS if name in GEN else seed is not None):
        raise ValueError((name,seed))
    return "ref_sst_"+name+("" if seed is None else f"_s{seed}")
