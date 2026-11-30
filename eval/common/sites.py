"""MuscleMimic's 17 mimic sites on the M356C-SRC body, from joint coordinates, on the CPU.

The body's own forward kinematics (diffneusim.model.monitor.DnModelMonitor on the shipped M356C-SRC body) and the site placement of
the imitation task (diffneusim_experiments.rl.imitation.ImitationTask._mm_sites): p = body position + R_body site.pos, on the last body of a
split stack. The site spec is the one diffneusim_experiments ships (diffneusim_experiments/data/reference/musclemimic/myofullbody_mimic_sites.json).
"""
import hashlib
import json

import torch
from diffneusim.model import body_path
from diffneusim.model import monitor as MON
from diffneusim_experiments._paths import LEARN_ROOT

BODY = body_path("M356C-SRC")
assert hashlib.md5(BODY.read_bytes()).hexdigest()[:8] == "c93fe419", "not the M356C-SRC body the scorers used"
SPEC = json.loads((LEARN_ROOT / "data" / "reference" / "musclemimic" / "myofullbody_mimic_sites.json").read_text())["sites"]
assert SPEC[0]["site"] == "pelvis_mimic" and len(SPEC) == 17

mon = MON.DnModelMonitor(str(BODY), device="cpu")
_last = {b["name"]: i for i, b in enumerate(mon.bodies)}
_BODY = [_last[s["body"]] for s in SPEC]
_SPOS = torch.tensor([s["pos"] for s in SPEC], dtype=torch.float32)        # (17, 3)


def sites(q):
    """q (n, 40) float32 -> world site positions (n, 17, 3) as float64, as _mm_sites places them"""
    pos, quat = mon.body_poses(torch.as_tensor(q, dtype=torch.float32).t().contiguous())
    out = []
    for k, b in enumerate(_BODY):
        off = MON._quat_rotate(quat[b], _SPOS[k].view(3, 1).expand(3, q.shape[0]).contiguous())
        out.append((pos[b] + off).t())
    return torch.stack(out, 1).double().numpy()
