"""python -m diffneusim_experiments.score CONFIG_OR_TASK --refs LIST --out DIR [--mode sto|det] [--seeds ...] [--ema] CKPT [CKPT ...]"""
from diffneusim_experiments.score.imitation import main

main()
