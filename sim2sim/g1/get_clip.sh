#!/bin/bash
# The G1 side-kick reference clip, made the way the paper's runs got it: InstantMimic's own prepare_beyondmimic.py on PBHC's Side_kick.pkl
# with mjlab at InstantMimic's pinned revision. The motion is PBHC's (TeleHuman/PBHC at ffac5cde), CC BY-NC 4.0, so neither it nor the clip
# made from it is shipped here; this script fetches the three sources at the pinned commits, checks the input by sha256, and leaves the clip
# at OUT/side_kick_motion.npz, comparing it with the paper's clip: the conversion runs mujoco_warp kernels on the CPU, so its bytes can
# depend on the CPU, and a differing clip is copied with a warning (a G1 run records its clip's sha256 in meta.json and says whether it is
# the paper's).
#   bash sim2sim/g1/get_clip.sh WORK_DIR OUT_DIR        (needs git and uv; installs mjlab's cu128 environment, several GB; the
#   conversion itself runs on the CPU)
set -euo pipefail
W=${1:?WORK_DIR}; O=${2:?OUT_DIR}
IM_COMMIT=947430eeb70df65eab0595585f357b198f510cc5      # InstantMimic, https://github.com/Scripter36/InstantMimic (Apache-2.0)
MJ_COMMIT=15ebce8840ee2205f4c62d0c20df65dd1794cab4      # mjlab, https://github.com/mujocolab/mjlab (Apache-2.0)
PB_COMMIT=ffac5cded61fe78b39b051f09ac2ed0f6a1ccea0      # PBHC, https://github.com/TeleHuman/PBHC (the motion: CC BY-NC 4.0)
PKL_SHA=3152b3b53537e426bba57c5c3e04bd5dff74b00a38ee3a33a9c8dc1de7228821
NPZ_SHA=5e269b6d2d2a3b45ed2f30aa36aaddabcff34f63be90144939df04290a8aaeaa
IM=$W/InstantMimic
mkdir -p $W $O
[ -d $IM/.git ] || git clone -q https://github.com/Scripter36/InstantMimic.git $IM
git -C $IM checkout -q --detach $IM_COMMIT
[ "$(git -C $IM rev-parse HEAD)" = $IM_COMMIT ]
mkdir -p $IM/external
[ -d $IM/external/mjlab/.git ] || git clone -q https://github.com/mujocolab/mjlab $IM/external/mjlab
git -C $IM/external/mjlab checkout -q --detach $MJ_COMMIT
[ -d $IM/external/PBHC/.git ] || git clone -q --filter=blob:none https://github.com/TeleHuman/PBHC $IM/external/PBHC
git -C $IM/external/PBHC checkout -q --detach $PB_COMMIT
echo "$PKL_SHA  $IM/external/PBHC/example/motion_data/Side_kick.pkl" | sha256sum -c -
( cd $IM && uv run --project external/mjlab --frozen --no-dev --extra cu128 --with joblib \
    python src/instantmimic/tools/prepare_beyondmimic.py --mjlab-source external/mjlab \
    --side-kick-pkl external/PBHC/example/motion_data/Side_kick.pkl --output-dir data/unitree_g1/beyondmimic )
N=$IM/data/unitree_g1/beyondmimic/motions/converted/side_kick_motion.npz
cp $N $O/side_kick_motion.npz
GOT=$(sha256sum $N | cut -d' ' -f1)
if [ "$GOT" = $NPZ_SHA ]; then
  echo "the side-kick clip: $O/side_kick_motion.npz (sha256 $NPZ_SHA, the paper's clip)"
else
  # the conversion runs mujoco_warp kernels on the CPU, so the clip's last bits can depend on the CPU (README)
  echo "WARNING: the side-kick clip $O/side_kick_motion.npz has sha256 $GOT, not the paper's $NPZ_SHA: same layout, other bytes;" \
       "a G1 run from it is not bitwise with the paper's" >&2
fi
