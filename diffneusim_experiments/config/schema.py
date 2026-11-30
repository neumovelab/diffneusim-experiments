"""The typed training config: one dataclass per TOML section, one field per setting the reference package reads (its environment
name is the field's `legacy`) and per trainer argument (`argv`: the flag, per trainer).

A field's metadata:
  doc       one line: what it is, with its unit
  legacy    the environment name (settings) or the flag(s) (trainer arguments)
  default   the reference code's default (None where the code tests presence, has no default, or its read sites disagree)
  codec     the type: how the TOML value is checked, written as the legacy string, and read back from it
  required  the trainers for which the field must be set (names whose read sites disagree on the default, and unconditional
            reads without a default)
  argv      {trainer: flag} for a trainer argument (None for a setting); `invert` = the flag is passed when the value is false

A field left unset (None) is not passed: the trainer then runs on the code default named in `default`, as a task file that leaves
a setting out does today. Types follow each name's conversion at its read sites: float(...) is a float (a TOML integer is accepted
and kept, so "870" round-trips as "870"), int(...) an int, a "0"/"1" flag a bool, a comma list a list, a string compared as a
string a str.
"""
import dataclasses
import re
import struct
from typing import Optional, Union

SCHEMA = "diffneusim-experiments/1"
TRAINERS = ("walking", "imitation", "g1_sapo", "g1_ppo")
WI = ("walking", "imitation")
WALK = ("walking",)
IMIT = ("imitation",)
G1S = ("g1_sapo",)
G1P = ("g1_ppo",)
ALL = TRAINERS


# ---------------------------------------------------------------------------------------------------------------- TOML literals

def toml_str(s):
    out = []
    for ch in s:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"\\u{ord(ch):04X}")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def toml_lit(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v)                   # repr is the shortest round-trip text; TOML parses it to the same double
    if isinstance(v, str):
        return toml_str(v)
    if isinstance(v, list):
        return "[" + ", ".join(toml_lit(x) for x in v) + "]"
    if isinstance(v, Schedule):
        parts = [f"{k} = {toml_lit(getattr(v, k))}" for k, _, _ in SCHEDULE_KEYS if getattr(v, k) is not None]
        return "{ " + ", ".join(parts) + " }"
    raise AssertionError(f"no TOML literal for {v!r}")


# ------------------------------------------------------------------------------------------------------------------------ codecs

def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _bits(x):
    return struct.pack("<d", float(x))


def fmt_num(v):
    """the legacy text of a float field's value: an int as written, a float as its shortest round-trip repr"""
    assert _is_num(v), v
    return str(v) if isinstance(v, int) else repr(v)


def parse_num(s):
    """a float field's legacy text as a TOML number: canonical integer text stays an int (so "870" writes back as "870"), anything
    else is float(s), the conversion the reference code applies"""
    assert isinstance(s, str), s
    if re.fullmatch(r"-?[0-9]+", s) and str(int(s)) == s:
        v = int(s)
    else:
        v = float(s)
    assert _bits(v) == _bits(float(s)), (s, v)
    return v


class Codec:
    type_name = "?"
    exact = True                         # the legacy text round-trips string for string

    def check(self, v, where="value"):
        raise NotImplementedError

    def text(self, v):
        raise NotImplementedError

    def parse(self, s, where="value"):
        raise NotImplementedError

    def conv(self, s):
        """the reference code's conversion of a legacy string (what same_value compares); exact codecs compare the string"""
        return s


class Str(Codec):
    def __init__(self, choices=None):
        self.choices = None if choices is None else tuple(choices)
        self.type_name = "str" if choices is None else "str (" + " | ".join(repr(c) for c in choices) + ")"

    def check(self, v, where="value"):
        assert isinstance(v, str), f"{where}: a string, not {v!r}"
        assert self.choices is None or v in self.choices, f"{where}: {v!r} is not one of {self.choices}"

    def text(self, v):
        return v

    def parse(self, s, where="value"):
        self.check(s, where)
        return s


class Flag01(Codec):
    """a "0" / "1" flag: false writes "0", true writes "1"; the legacy value must be exactly one of the two"""
    type_name = "bool (0/1 flag)"

    def check(self, v, where="value"):
        assert isinstance(v, bool), f"{where}: true or false, not {v!r}"

    def text(self, v):
        return "1" if v else "0"

    def parse(self, s, where="value"):
        assert s in ("0", "1"), f"{where}: a 0/1 flag, not {s!r}"
        return s == "1"


class Truthy(Codec):
    """a flag the code tests for a non-empty string: true writes "1", false writes "" (a "0" would read as on)"""
    type_name = "bool (presence flag)"

    def check(self, v, where="value"):
        assert isinstance(v, bool), f"{where}: true or false, not {v!r}"

    def text(self, v):
        return "1" if v else ""

    def parse(self, s, where="value"):
        assert s in ("", "1"), f"{where}: a presence flag ('' or '1'), not {s!r}"
        return s == "1"


class Int(Codec):
    def __init__(self, string_compared=False):
        self.string_compared = string_compared
        self.type_name = "int"

    def check(self, v, where="value"):
        assert isinstance(v, int) and not isinstance(v, bool), f"{where}: an integer, not {v!r}"

    def text(self, v):
        return str(v)

    def parse(self, s, where="value"):
        assert re.fullmatch(r"-?[0-9]+", s), f"{where}: {s!r} is not an integer (the read site's int() refuses it)"
        v = int(s)
        assert str(v) == s, f"{where}: canonical integer text, not {s!r}"
        return v

    def conv(self, s):
        return s if self.string_compared else int(s)


class Float(Codec):
    def __init__(self, string_compared=False):
        self.string_compared = string_compared   # a read site compares the string itself: the text must round-trip exactly
        self.exact = string_compared
        self.type_name = "float"

    def check(self, v, where="value"):
        assert _is_num(v), f"{where}: a number, not {v!r}"

    def text(self, v):
        return fmt_num(v)

    def parse(self, s, where="value"):
        v = parse_num(s)
        assert not self.string_compared or fmt_num(v) == s, f"{where}: {s!r} is compared as a string: write it as {fmt_num(v)!r}"
        return v

    def conv(self, s):
        return s if self.string_compared else ("f", _bits(float(s)))


class FloatOr(Codec):
    """a number, or one word the code tests first ("none": no value; "": not set)"""
    exact = False

    def __init__(self, word, lower=False):
        self.word, self.lower = word, lower
        self.type_name = f"float | {word!r}"

    def check(self, v, where="value"):
        assert _is_num(v) or v == self.word, f"{where}: a number or {self.word!r}, not {v!r}"

    def text(self, v):
        return v if v == self.word and isinstance(v, str) else fmt_num(v)

    def parse(self, s, where="value"):
        return s if s == self.word else parse_num(s)

    def conv(self, s):
        return ("w",) if (s.lower() if self.lower else s) == self.word else ("f", _bits(float(s)))


class Bool(Codec):
    """a trainer flag without a value"""
    type_name = "bool (flag)"

    def check(self, v, where="value"):
        assert isinstance(v, bool), f"{where}: true or false, not {v!r}"


class ListC(Codec):
    """a list written as one string joined by `sep`; `conv` is the reference code's parse of the string"""

    def __init__(self, elem, sep=",", conv=None):
        self.elem, self.sep, self._conv = elem, sep, conv
        self.exact = conv is None or elem.exact
        self.type_name = f"list[{elem.type_name}]"

    def check(self, v, where="value"):
        assert isinstance(v, list), f"{where}: a list, not {v!r}"
        for x in v:
            self.elem.check(x, where)
            if isinstance(x, str):
                assert x and x == x.strip() and self.sep not in x, f"{where}: list item {x!r}: non-empty, no spaces around, no {self.sep!r}"

    def text(self, v):
        return self.sep.join(self.elem.text(x) for x in v)

    def parse(self, s, where="value"):
        v = [] if s == "" else [self.elem.parse(x, where) for x in s.split(self.sep)]
        self.check(v, where)
        return v

    def conv(self, s):
        return s if self._conv is None else self._conv(s)


class Pairs(Codec):
    """X14_MILLARD_EQUIL_SCHEDULE: "rounds:dt,rounds:dt" as [[rounds, dt], ...]"""
    type_name = "list[[int, float]]"
    exact = False

    def check(self, v, where="value"):
        assert isinstance(v, list), f"{where}: a list of [rounds, dt] pairs, not {v!r}"
        for p in v:
            assert isinstance(p, list) and len(p) == 2, f"{where}: a [rounds, dt] pair, not {p!r}"
            Int().check(p[0], where)
            Float().check(p[1], where)

    def text(self, v):
        return ",".join(f"{r}:{fmt_num(d)}" for r, d in v)

    def parse(self, s, where="value"):
        v = []
        for x in (s.split(",") if s else []):
            r, d = x.split(":")
            v.append([Int().parse(r, where), parse_num(d)])
        self.check(v, where)
        return v

    def conv(self, s):                   # engine14.py:145, env/cpu14.py:46
        return [(int(r), _bits(float(d))) for r, d in (x.split(":") for x in s.split(","))] if s else None


class Weight(Codec):
    """a reward weight: a number, or a Schedule (inline table)"""
    type_name = "float | {start, end, steps, after, end2, steps2, after2}"
    exact = False

    def check(self, v, where="value"):
        if isinstance(v, Schedule):
            assert any(getattr(v, k) is not None for k, _, _ in SCHEDULE_KEYS), f"{where}: an empty schedule"
            for k, _, c in SCHEDULE_KEYS:
                if getattr(v, k) is not None:
                    c.check(getattr(v, k), f"{where}.{k}")
        else:
            assert _is_num(v), f"{where}: a number or a schedule table, not {v!r}"


# the reference code's parses of the list-valued settings (same_value compares these)
def _units(s):                           # train/rl_algorithm_suite.py:93-95
    return tuple(int(x) for x in s.split(",") if x.strip()) if s else None


def _wall(s):                            # train/rl_algorithm_suite.py:624
    return sorted(_bits(float(x)) for x in s.split(",") if x)


def _floats(s):                          # rl/imitation.py:543, 1729
    return tuple(_bits(float(x)) for x in s.split(","))


def _lt_joints(s):                       # rl/task_walk_reward.py:1781-1782
    s = s.strip()
    return tuple(x.strip() for x in s.split(",") if x.strip()) if s else None


def _stop_joints(s):                     # rl/task_walk_reward.py:1823
    return [p.strip() for p in s.split(",") if p.strip()]


# ------------------------------------------------------------------------------------------------------------------ field helpers

def S(legacy, doc, codec, default=None, required=()):
    """a setting (today an environment variable)"""
    return dataclasses.field(default=None, metadata=dict(legacy=legacy, doc=doc, codec=codec, default=default,
                                                         required=tuple(required), argv=None, invert=False))


def A(argv, doc, codec, default=None, required=(), invert=False):
    """a trainer argument; argv = {trainer: flag}"""
    legacy = ", ".join(f"{f} ({t})" for t, f in argv.items()) if len(set(argv.values())) > 1 else next(iter(argv.values()))
    return dataclasses.field(default=None, metadata=dict(legacy=legacy, doc=doc, codec=codec, default=default,
                                                         required=tuple(required), argv=dict(argv), invert=invert))


def T(cls, doc):
    """a subsection"""
    return dataclasses.field(default_factory=cls, metadata=dict(section=True, doc=doc))


def _for(trainers, flag):
    return {t: flag for t in trainers}


# ------------------------------------------------------------------------------------------------------------- reward schedules

@dataclasses.dataclass
class Schedule:
    """a reward weight walked from `start` to `end` over `steps` control steps from step `after`, then on to `end2` over `steps2`
    from `after2` (rl/task_walk_env.py:95-120); a key left out is not passed"""
    start: Optional[float] = None
    end: Optional[float] = None
    steps: Optional[int] = None
    after: Optional[int] = None
    end2: Optional[float] = None
    steps2: Optional[int] = None
    after2: Optional[int] = None


# (key, legacy suffix, codec): the weight's own name carries `start`
SCHEDULE_KEYS = (("start", "", Float()), ("end", "_END", Float()), ("steps", "_STEPS", Int()), ("after", "_AFTER", Int()),
                 ("end2", "_END2", Float()), ("steps2", "_STEPS2", Int()), ("after2", "_AFTER2", Int()))
SCHEDULE_DOC = {"start": "the weight's value at step 0", "end": "the value the first segment ends at",
                "steps": "the first segment's length (control steps, > 0)", "after": "the first segment's start (control step)",
                "end2": "the value the second segment ends at", "steps2": "the second segment's length (control steps, > 0)",
                "after2": "the second segment's start (control step, >= after + steps)"}


# ------------------------------------------------------------------------------------------------------------------------- [run]

@dataclasses.dataclass
class RunDebug:
    dnrec_mtu: Optional[bool] = S("DN_DNREC_MTU", "write the muscle-tendon channels into an eval record (.dnrec)", Flag01(), True)
    dnrec_vec: Optional[bool] = S("DN_DNREC_VEC", "build an eval record's frames vectorised (all frames at once)", Flag01(), False)
    geom_debug: Optional[str] = S("DN_GEOM_DEBUG", "renderer geometry debug output (any non-empty string turns it on)", Str())
    render_look: Optional[str] = S("DN_RENDER_LOOK", "renderer look: 'paper' for the paper's figure style", Str())
    render_selfcol: Optional[bool] = S("DN_RENDER_SELFCOL", "renderer self-collision display (read sites disagree when unset: "
                                       "dnrec_io.py:295 off, :384 on)", Flag01())
    view_cpu_f64: Optional[bool] = S("DN_VIEW_CPU_F64", "the viewer's live CPU simulation in float64", Flag01(), False)
    view_fiber_init_iters: Optional[int] = S("DN_VIEW_FIBER_INIT_ITERS", "the viewer's live reset fibre-equilibrium rounds", Int(), 8)
    p4_check: Optional[bool] = S("E0_P4_CHECK", "the masked reset's gate check (must be off with E0_P4B)", Truthy(), False)
    p4_stats: Optional[bool] = S("E0_P4_STATS", "the masked reset's statistics (must be off with E0_P4B)", Flag01(), False)
    log_terms: Optional[bool] = S("TASKWALK_LOG_TERMS", "log the walking reward's terms (host syncs)", Flag01(), False)
    log_vtgt_every: Optional[int] = S("TASKWALK_LOG_VTGT_EVERY", "log the commanded speed every N control steps (0: never)", Int(), 0)
    dry_epochs: Optional[int] = S("TW14_DRY_EPOCHS", "walking: stop after this epoch's callback (0: the full run)", Int(), 0)
    parse_only: Optional[bool] = S("TW14_PARSE_ONLY", "walking: print the resolved loop and exit before building anything", Flag01(), False)
    log_cmd: Optional[bool] = A({"walking": "--tw1-log-cmd"}, "walking: log the speed command", Bool(), False)
    log_weights: Optional[bool] = A({"walking": "--tw1-log-weights"}, "walking: log the scheduled reward weights", Bool(), False)
    stamps: Optional[str] = A({"walking": "--tw1-stamps"}, "walking: write CLOCK_MONOTONIC_RAW stamps to this path at exit", Str())


@dataclasses.dataclass
class Run:
    trainer: Optional[str] = dataclasses.field(default=None, metadata=dict(
        legacy="trainer (task file key)", doc="the trainer: walking | imitation | g1_sapo | g1_ppo", codec=Str(TRAINERS),
        default=None, required=ALL, argv=None, invert=False))
    path: Optional[str] = S("DN_PATH", "the implementation path: fused (the fast settings added where unset) or paper (exactly the "
                            "config's own)", Str(("fused", "paper")), "fused")
    seed: Optional[int] = A(_for(ALL, "--seed"), "the run's seed (argparse default 1 for walking / imitation, 42 for the G1 runners)",
                            Int())
    envs: Optional[str] = A(_for(WI, "--envs"), "the suite's env name", Str(), "fullbody")
    algos: Optional[str] = A(_for(WI, "--algos"), "the suite's algorithm", Str(), "sapo")
    n_env: Optional[int] = A(_for(WI, "--n-env"), "parallel worlds (0: the env config's own)", Int(), 0)
    steps_num: Optional[int] = A(_for(WI, "--steps-num"), "the suite's horizon override in control steps (0: the env config's own)",
                                 Int(), 0)
    epochs: Optional[int] = A(_for(WI, "--epochs"), "training epochs (0: the env config's own)", Int(), 0)
    substeps: Optional[int] = A(_for(WI, "--substeps"), "the suite's physics substep override (0: the env config's own)", Int(), 0)
    profile: Optional[str] = A(_for(WI, "--profile"), "the suite's profile", Str(("default", "smoke")), "default")
    out_dir: Optional[str] = A(_for(WI, "--out-dir"), "the suite's run directory (usually {out}/run)", Str(), None, required=WI)
    final_eval: Optional[bool] = A({"walking": "--tw1-no-final-eval"}, "walking: run the suite's end-of-run eval (false passes "
                                   "--tw1-no-final-eval)", Bool(), True, invert=True)
    save_ckpts: Optional[bool] = S("SUITE_SAVE_CKPTS", "save checkpoints", Truthy(), False)
    ckpt_every: Optional[int] = S("SUITE_SAVE_CKPTS_EVERY", "save a checkpoint every N epochs (0: every logged epoch)", Int(), 0)
    ckpt_at_wall_s: Optional[list] = S("SUITE_CKPT_AT_WALL_S", "save a checkpoint once the run's wall clock passes each of these (s)",
                                       ListC(Float(), conv=_wall), [])
    skip_eval_record: Optional[bool] = S("SUITE_SKIP_DNREC", "skip the eval record (.dnrec) and its render", Truthy(), False)
    heartbeat: Optional[str] = S("LEARN_HEARTBEAT", "imitation: the heartbeat file (a STOP file beside it stops the run)", Str(),
                                 None, required=IMIT)
    heartbeat_max_s: Optional[float] = S("LEARN_HB_MAX_S", "imitation: save and exit when the heartbeat is older than this (s)",
                                         Float(), 300.0)
    stop_at: Optional[int] = S("LEARN_STOP_AT", "imitation: save and exit once this absolute epoch is done (0: never)", Int(), 0)
    debug: "RunDebug" = T(RunDebug, "viewer, tool and diagnostic switches")


# ----------------------------------------------------------------------------------------------------------------------- [model]


@dataclasses.dataclass
class ModelOptReset:
    rounds: Optional[int] = S("DN_FIBER_INIT_ITERS", "reset fibre-equilibrium rounds (masked_reset.py compares the string to '8')",
                              Int(string_compared=True), 8)
    millard_schedule: Optional[list] = S("X14_MILLARD_EQUIL_SCHEDULE", "a Millard case's reset as [rounds, dt (s)] launches (unset: "
                                         "the default equilibrium)", Pairs(), None)
    millard_f32: Optional[bool] = S("X14_MILLARD_RESET_F32", "run the Millard schedule's rounds at the engine's precision (float32) "
                                    "instead of float64 copies", Flag01(), False)
    initial_fibre_state: Optional[str] = S("DN_INIT_FIBRE_STATE", "a recorded fibre state (npz, diffneusim-fibre-state/1) for the "
                                           "construction reset, used in place of its equilibrium (unset: the equilibrium); a relative path is read from the "
                                           "config's folder", Str(), None)


@dataclasses.dataclass
class ModelOpt:
    fibre_newton_iters: Optional[int] = S("ENGINE14_KFIB", "the fibre solver's Newton iterations per substep", Int(), 6)
    reset: "ModelOptReset" = T(ModelOptReset, "the reset's fibre equilibrium")


@dataclasses.dataclass
class Model:
    build: Optional[str] = S("D16_BODY", "the body's engine build tag (the generated body header; a contact floor variant)", Str(),
                             None, required=WI)
    case: Optional[str] = S("E0_MUSCLE_CASE", "the muscle case directory ({case}: the body's shipped case)", Str(), None, required=WI)
    dnmodel: Optional[str] = S("FULLBODY_DNMODEL", "the body file (.dnmodel, under models/)", Str(), None, required=WI)
    qk: Optional[str] = S("FULLBODY_QK", "the per-joint table beside the body file (under models/; unset: <body>_qk.txt)", Str())
    variant: Optional[str] = S("X14_VARIANT", "the contact set compiled into the engine", Str(("mm", "e0")), None, required=WI)
    g1_law: Optional[str] = S("D16_G1_LAW", "the G1 soft-law file (unset: the shipped law)", Str())
    opt: "ModelOpt" = T(ModelOpt, "runtime options of the model")


# ------------------------------------------------------------------------------------------------------------------------ [task]

@dataclasses.dataclass
class TaskCommand:
    v_fixed: Optional[Union[float, str]] = S("TASKWALK_V_FIXED", "pin the commanded speed (m/s; '' = not pinned)", FloatOr(""), "")
    v_lo: Optional[float] = S("TASKWALK_V_LO", "the commanded speed draw's floor (m/s)", Float(), 0.7)
    v_hi: Optional[float] = S("TASKWALK_V_HI", "the commanded speed draw's ceiling (m/s)", Float(), 1.5)
    v_cyclic: Optional[bool] = S("TASKWALK_V_CYCLIC", "the cyclic speed schedule (v_lo to v_hi and back)", Flag01(), False)
    v_period: Optional[int] = S("TASKWALK_V_PERIOD", "the cyclic schedule's period (control steps)", Int(), 400)
    v_hi_end: Optional[float] = S("TASKWALK_V_HI_END", "ramp the ceiling to this (m/s; unset: no ramp)", Float())
    v_hi_steps: Optional[int] = S("TASKWALK_V_HI_STEPS", "the ceiling ramp's length (control steps)", Int(), 0)
    v_hi_after: Optional[int] = S("TASKWALK_V_HI_AFTER", "the ceiling ramp's start (control step)", Int(), 0)
    v_lo_end: Optional[float] = S("TASKWALK_V_LO_END", "ramp the floor to this (m/s; unset: no ramp)", Float())
    v_lo_steps: Optional[int] = S("TASKWALK_V_LO_STEPS", "the floor ramp's length (control steps)", Int(), 0)
    v_lo_after: Optional[int] = S("TASKWALK_V_LO_AFTER", "the floor ramp's start (control step)", Int(), 0)


@dataclasses.dataclass
class TaskTerrain:
    slope_lo_deg: Optional[float] = S("TASKWALK_SLOPE_LO_DEG", "the slope curriculum's lowest slope (deg; the reward compares the "
                                      "string to '0')", Float(string_compared=True), None, required=WALK)
    slope_hi_deg: Optional[float] = S("TASKWALK_SLOPE_HI_DEG", "the slope curriculum's highest slope (deg; the reward compares the "
                                      "string to '0')", Float(string_compared=True), None, required=WALK)
    slope_n: Optional[int] = S("TASKWALK_SLOPE_N", "the number of slopes between lo and hi", Int(), 11)


@dataclasses.dataclass
class TaskTermination:
    fall_foot_geom: Optional[bool] = S("TASKWALK_FALL_FOOT_GEOM", "the fall test on the foot geoms' contact", Flag01(), False)
    lane_half_w: Optional[float] = S("TASKWALK_LANE_HALF_W", "end an episode when the root leaves a lane this half-wide (m; 0: off)",
                                     Float(), 0.0)
    bolt_lane_toes_w: Optional[float] = S("TASKWALK_BOLT_LANE_TOES_W", "the toes' lane termination width (m; 0: off)", Float(), 0.0)
    bolt_heading_deg: Optional[float] = S("TASKWALK_BOLT_HEADING_DEG", "the heading termination limit (deg; 0: off)", Float(), 0.0)
    speed_term_grace_s: Optional[float] = S("TASKWALK_SPEED_TERM_GRACE_S", "the speed-shortfall termination's grace (s; needs the "
                                            "termination, which this release has off)", Float())
    speed_term_win_s: Optional[float] = S("TASKWALK_SPEED_TERM_WIN_S", "the speed-shortfall termination's window (s)", Float())


@dataclasses.dataclass
class TaskMimic:
    on: Optional[bool] = S("DN_IM_MIMIC", "MuscleMimic's tracking MDP (reward, termination)", Flag01(), None, required=IMIT)
    ref: Optional[str] = S("DN_REF", "the reference clip list ({refs})", Str(), None, required=IMIT)
    rsi_no_noise: Optional[bool] = S("DN_RSI_NO_NOISE", "reference-state init without reset noise", Truthy(), False)
    rsi_window: Optional[list] = S("DN_RSI_WINDOW", "[T0 (s), T1 (s), P]: a fraction P of RSI starts drawn from clip time [T0, T1]; "
                                   "under the masked reset (trainer p4b) it applies only to the initial reset and to resets made with "
                                   "gradients disabled, since the masked reset draws its own uniform starts",
                                   ListC(Float(), conv=_floats))
    mm_et: Optional[list] = S("DN_MM_ET", "the early-termination thresholds [site (m), root (m), angle (rad)]",
                              ListC(Float(), conv=_floats))


@dataclasses.dataclass
class TaskApex:
    on: Optional[bool] = S("E0_APEX", "the jump's apex reward in place of tracking", Flag01(), False)
    max_steps: Optional[int] = S("E0_APEX_MAX_STEPS", "the apex episode's length (control steps)", Int(), 250)


@dataclasses.dataclass
class Task:
    walk: Optional[bool] = S("DN_TASKWALK", "the reference-free walking task", Flag01(), None, required=WALK)
    imitation: Optional[bool] = S("DN_IMITATION", "the imitation task (clip tracking)", Flag01(), False)
    control_hz: Optional[float] = S("DN_CONTROL_HZ", "the control rate (Hz)", Float(), 30.0)
    substeps: Optional[int] = S("DN_SUBSTEPS", "physics substeps per control step", Int(), 20)
    episode_steps: Optional[int] = S("DN_EPISODE", "the episode length (control steps)", Int(), None, required=WI)
    reset: Optional[str] = S("D16_TW_RESET", "walking: the reset (keyframe, a pinned clip, a pose set or a state list)", Str(), None,
                             required=WALK)
    init_ref: Optional[str] = S("TASKWALK_INIT_REF", "walking: the reset's start-state file (compared as a string to the pinned path)",
                                Str(), None, required=WALK)
    mirror: Optional[bool] = S("DN_MIRROR_SYM", "mirror-symmetric policy (walking)", Flag01(), None, required=WALK)
    upright_min: Optional[float] = S("FULLBODY_UPRIGHT_MIN", "toppled below this upright cosine (-1.01: never)", Float(), 0.5)
    dynsyn: Optional[bool] = S("DN_DYNSYN", "DynSyn synergy actions: not part of the release, must be 0", Flag01(), False)
    engine_activation: Optional[bool] = S("E0_ENV14_ACT14", "the activation dynamics run by the engine's own kernel (with its VJP) "
                                          "instead of the reward node", Flag01(), None, required=WALK)
    lce_dot_coupled: Optional[bool] = S("TASKWALK_LCE_DOT_COUPLED", "the fibre velocity's value-free gradient coupling", Flag01(), False)
    termination_set: Optional[str] = S("E0_TERM", "imitation termination set: '' (height and upright checks) or 'mm' (MuscleMimic's "
                                       "deviations only)", Str(("", "mm")), "")
    command: "TaskCommand" = T(TaskCommand, "walking: the speed command")
    terrain: "TaskTerrain" = T(TaskTerrain, "walking: the slope curriculum")
    termination: "TaskTermination" = T(TaskTermination, "walking: termination rules")
    mimic: "TaskMimic" = T(TaskMimic, "imitation: the reference and its MDP")
    apex: "TaskApex" = T(TaskApex, "imitation: the apex jump")


# ---------------------------------------------------------------------------------------------------------------------- [reward]

def W(name, doc, default):
    return S("TASKWALK_W_" + name, doc, Weight(), default)


@dataclasses.dataclass
class RewardWeights:
    action_rate: Optional[float] = W("ACTION_RATE", "action-rate penalty", 0.0)
    activation: Optional[float] = W("ACTIVATION", "activation effort penalty (on the mean over muscles)", 10.0)
    alive_bonus: Optional[float] = W("ALIVE_BONUS", "per-step alive bonus", 0.0)
    brake: Optional[float] = W("BRAKE", "braking ground-reaction hinge penalty (walking requires 0)", 0.0)
    com_floor: Optional[float] = W("COM_FLOOR", "penalty for the COM height below com_floor_h", 0.0)
    com_pos_work: Optional[float] = W("COM_POS_WORK", "positive COM work penalty", 0.0)
    fall_penalty: Optional[float] = W("FALL_PENALTY", "penalty on a fall", 250.0)
    head_accel: Optional[float] = W("HEAD_ACCEL", "head acceleration penalty", 0.0)
    hip_adduction: Optional[float] = W("HIP_ADDUCTION", "hip adduction penalty", 0.0)
    hip_rotation: Optional[float] = W("HIP_ROTATION", "hip rotation penalty (outside hip_rotation_band)", 0.0)
    joint_limit: Optional[float] = W("JOINT_LIMIT", "joint range-of-motion penalty", 25.0)
    knee_load: Optional[float] = W("KNEE_LOAD", "knee-spanning muscle tension penalty", 0.0)
    limit_power: Optional[float] = W("LIMIT_POWER", "joint-limit power penalty", 0.0)
    limit_torque: Optional[float] = W("LIMIT_TORQUE", "joint-limit stop torque penalty", 0.0)
    metabolic_rate: Optional[float] = W("METABOLIC_RATE", "metabolic rate penalty", 0.0)
    metabolic_sq: Optional[float] = W("METABOLIC_SQ", "squared metabolic rate penalty", 0.0)
    mid_lane: Optional[float] = W("MID_LANE", "lane-centre reward", 0.0)
    root_heading: Optional[float] = W("ROOT_HEADING", "root heading reward", 0.0)
    root_up: Optional[float] = W("ROOT_UP", "upright reward on up_body", 0.0)
    speed_max: Optional[float] = W("SPEED_MAX", "forward speed reward without a target (sprint)", 0.0)
    speed_track: Optional[float] = W("SPEED_TRACK", "commanded speed tracking reward", 10.0)
    toe_spring: Optional[float] = W("TOE_SPRING", "toe spring penalty", 0.0)


@dataclasses.dataclass
class Reward:
    apex_scale: Optional[float] = S("E0_APEX_SCALE", "imitation apex: the apex reward's scale (required with task.apex.on)", Float())
    rew14_rv_ang: Optional[float] = S("E0_REW14_RV_ANG", "the fused reward node's root-velocity angular coefficient (per (rad/s)^2; "
                                      "compiled in)", Float())
    accel_coupled: Optional[bool] = S("TASKWALK_ACCEL_COUPLED", "the acceleration terms' value-free gradient coupling", Flag01(), False)
    activation_exp: Optional[float] = S("TASKWALK_ACTIVATION_EXP", "the activation effort's exponent", Float(), 2.0)
    activation_weighting: Optional[str] = S("TASKWALK_ACTIVATION_WEIGHTING", "the activation effort's per-muscle weighting", Str(),
                                            "unit")
    brake_thr_bw: Optional[float] = S("TASKWALK_BRAKE_THR_BW", "the braking hinge's threshold (body weights)", Float(), 0.35)
    com_floor_h: Optional[float] = S("TASKWALK_COM_FLOOR_H", "the COM floor height (m; required with a non-zero com_floor weight)",
                                     Float())
    com_rate_coupled: Optional[bool] = S("TASKWALK_COM_RATE_COUPLED", "the COM rate terms' value-free gradient coupling", Flag01(),
                                         False)
    effort_speed_gate_k: Optional[float] = S("TASKWALK_EFFORT_SPEED_GATE_K", "the speed reward's effort gate gain (0: off)", Float(),
                                             0.0)
    fall_h: Optional[float] = S("TASKWALK_FALL_H", "a fall: the COM below this height (m)", Float(), 0.50)
    fall_nonfoot: Optional[bool] = S("TASKWALK_FALL_NONFOOT", "a fall: any non-foot body touching the ground", Flag01(), False)
    fall_root_h: Optional[float] = S("TASKWALK_FALL_ROOT_H", "a fall: the root below this height (m; 0: off)", Float(), 0.0)
    head_accel_band_x: Optional[float] = S("TASKWALK_HEAD_ACCEL_BAND_X", "the head acceleration penalty's free band, forward (in g: the band is subtracted after dividing by 9.80665 m/s^2)",
                                           Float(), 0.0)
    head_accel_band_z: Optional[float] = S("TASKWALK_HEAD_ACCEL_BAND_Z", "the head acceleration penalty's free band, vertical (in g: the band is subtracted after dividing by 9.80665 m/s^2)",
                                           Float(), 0.0)
    head_accel_cap: Optional[float] = S("TASKWALK_HEAD_ACCEL_CAP", "the head acceleration penalty's cap", Float(), 1e9)
    head_angvel_var_pitch: Optional[float] = S("TASKWALK_HEAD_ANGVEL_VAR_PITCH", "the head angular velocity scale, pitch (rad/s)",
                                               Float(), 1.40)
    head_angvel_var_roll: Optional[float] = S("TASKWALK_HEAD_ANGVEL_VAR_ROLL", "the head angular velocity scale, roll (rad/s)",
                                              Float(), 0.60)
    head_angvel_var_yaw: Optional[float] = S("TASKWALK_HEAD_ANGVEL_VAR_YAW", "the head angular velocity scale, yaw (rad/s)", Float(),
                                             0.65)
    hip_rotation_band: Optional[float] = S("TASKWALK_HIP_ROTATION_BAND", "the hip rotation penalty's free band (rad)", Float(), 0.0)
    joint_limit_beta: Optional[float] = S("TASKWALK_JOINT_LIMIT_BETA", "the joint-limit penalty's softness (0: hard)", Float(), 0.0)
    knee_min_deg: Optional[float] = S("TASKWALK_KNEE_MIN_DEG", "the knee bound the joint-limit term uses (deg; unset: the model's)",
                                      Float())
    limit_torque_floor: Optional[float] = S("TASKWALK_LIMIT_TORQUE_FLOOR", "the stop torque penalty's free floor (N.m)", Float(), 0.0)
    limit_torque_joints: Optional[list] = S("TASKWALK_LIMIT_TORQUE_JOINTS", "the joints the stop torque penalty charges ([]: all)",
                                            ListC(Str(), conv=_lt_joints), [])
    limit_torque_pow: Optional[float] = S("TASKWALK_LIMIT_TORQUE_POW", "the stop torque penalty's exponent", Float(), 1.0)
    limit_torque_ref: Optional[float] = S("TASKWALK_LIMIT_TORQUE_REF", "the stop torque penalty's reference torque (N.m)", Float(),
                                          10.0)
    limit_torque_springs: Optional[bool] = S("TASKWALK_LIMIT_TORQUE_SPRINGS", "add each joint's coordinate spring to its stop torque",
                                             Flag01(), False)
    limit_torque_stop: Optional[bool] = S("TASKWALK_LIMIT_TORQUE_STOP", "the stop torque from the law's limit rows", Flag01(), False)
    limit_torque_stop_joints: Optional[list] = S("TASKWALK_LIMIT_TORQUE_STOP_JOINTS", "the joint-name prefixes the law stop applies to",
                                                 ListC(Str(), conv=_stop_joints), [])
    metabolic_force_floor: Optional[bool] = S("TASKWALK_METABOLIC_FORCE_FLOOR", "the metabolic model's force floor", Flag01(), False)
    metabolic_rate_terms: Optional[str] = S("TASKWALK_METABOLIC_RATE_TERMS", "the metabolic rate's terms", Str(), "all")
    metabolic_short_k: Optional[float] = S("TASKWALK_METABOLIC_SHORT_K", "the short-fibre metabolic term's gain (0: off)", Float(), 0.0)
    metabolic_short_lref: Optional[float] = S("TASKWALK_METABOLIC_SHORT_LREF", "the short-fibre term's reference length (normalised "
                                              "fibre length)", Float())
    metabolic_short_muscles: Optional[str] = S("TASKWALK_METABOLIC_SHORT_MUSCLES", "the short-fibre term's muscles (a regular "
                                               "expression)", Str(), r"^(soleus|gasmed|gaslat)_[lr]$")
    mid_lane_form: Optional[str] = S("TASKWALK_MID_LANE_FORM", "the lane term's form", Str(("offset", "heading", "root")), "offset")
    mid_lane_heading_k: Optional[float] = S("TASKWALK_MID_LANE_HEADING_K", "the heading lane term's gain (with form heading)", Float())
    mid_lane_heading_tau: Optional[float] = S("TASKWALK_MID_LANE_HEADING_TAU", "the heading lane term's time constant (s)", Float())
    mid_lane_heading_vmin: Optional[float] = S("TASKWALK_MID_LANE_HEADING_VMIN", "the heading lane term's minimum speed (m/s)", Float())
    mid_lane_k: Optional[float] = S("TASKWALK_MID_LANE_K", "the lane term's gain (1/m^2)", Float(), 2.5)
    millard_mass_dnmodel: Optional[str] = S("TASKWALK_MILLARD_MASS_DNMODEL", "the body file whose muscle masses the metabolic model "
                                            "uses (under models/)", Str(), "")
    speed_lat_tol: Optional[float] = S("TASKWALK_SPEED_LAT_TOL", "the lateral speed tolerance (m/s)", Float(), 0.0)
    speed_max_cap: Optional[bool] = S("TASKWALK_SPEED_MAX_CAP", "cap the sprint term at the commanded speed", Flag01(), False)
    speed_max_signal: Optional[str] = S("TASKWALK_SPEED_MAX_SIGNAL", "the sprint term's speed signal (com or root)", Str(), "com")
    speed_p_gain: Optional[float] = S("TASKWALK_SPEED_P_GAIN", "the speed term's proportional multiplier gain (0: off)", Float(), 0.0)
    speed_tol: Optional[float] = S("TASKWALK_SPEED_TOL", "the speed tracking's flat band half-width (m/s)", Float(), 0.05)
    trunk_upright_use_head: Optional[bool] = S("TASKWALK_TRUNK_UPRIGHT_USE_HEAD", "the upright term on the head's orientation",
                                               Flag01(), False)
    up_body: Optional[str] = S("TASKWALK_UP_BODY", "the body the upright reward reads", Str(), "root")
    wang_mass_file: Optional[str] = S("TASKWALK_WANG_MASS_FILE", "the Wang muscle mass and volume file (under the package)", Str(), "")
    weights: "RewardWeights" = T(RewardWeights, "the walking reward's weights; each a number or a schedule table")


# --------------------------------------------------------------------------------------------------------------------- [trainer]

@dataclasses.dataclass
class TrainerSapo:
    actor_freeze_epochs: Optional[int] = S("SAPO_ACTOR_FREEZE_EPOCHS", "epochs of critic-only training first (frozen actor)", Int(), 0)
    actor_opt: Optional[str] = S("SAPO_ACTOR_OPT", "the actor's optimizer", Str(), "adamw")
    actor_sgd_lr_scale: Optional[float] = S("SAPO_ACTOR_SGD_LR_SCALE", "the actor's learning-rate scale under sgd", Float(), 1.0)
    freeze_critic_bptt: Optional[bool] = S("SAPO_FREEZE_CRITIC_BPTT", "the critic's parameters frozen in the actor's backward", Flag01(),
                                           False)
    init_alpha: Optional[float] = S("SAPO_INIT_ALPHA", "the entropy temperature's start", Float(), 1.0)
    one_bootstrap: Optional[str] = S("SAPO_ONE_BOOTSTRAP", "the critic bootstrap mode", Str(("0", "1", "planted")), "0")
    target_entropy_scalar: Optional[float] = S("SAPO_TARGET_ENTROPY_SCALAR", "the target entropy's scalar", Float(), 0.5)


def _g1(t):
    return lambda flag: {t: flag}


_S3, _PA = _g1("g1_sapo"), _g1("g1_ppo")


@dataclasses.dataclass
class TrainerG1Sapo:
    npz: Optional[str] = A(_S3("--npz"), "the side-kick motion (.npz; {refs})", Str())
    out: Optional[str] = A(_S3("--out"), "the run directory ({out})", Str(), None, required=G1S)
    n_env: Optional[int] = A(_S3("--n"), "parallel worlds", Int(), 1024)
    horizon: Optional[int] = A(_S3("--H"), "the window length (control steps)", Int(), 64)
    iters: Optional[int] = A(_S3("--iters"), "updates", Int(), 3000)
    decay_iters: Optional[int] = A(_S3("--decay-iters"), "the linear learning-rate decay's length (updates; unset: the trainer's)",
                                   Int())
    actor_lr: Optional[float] = A(_S3("--actor-lr"), "the actor's initial learning rate (unset: the trainer's 2e-3)", Float())
    kappa: Optional[float] = A(_S3("--kappa"), "the per-env action-gradient clip factor (unset: the trainer's)", Float())
    ckpt_every: Optional[int] = A(_S3("--ckpt-every"), "checkpoint every N updates", Int(), 100)
    nodr: Optional[bool] = A(_S3("--nodr"), "the no-domain-randomisation variant", Bool(), False)
    com_dr: Optional[bool] = A(_S3("--com-dr"), "the torso CoM draw in the domain randomisation", Bool(), False)
    residual: Optional[bool] = A(_S3("--residual"), "residual actions on the reference", Bool(), False)
    com_scale: Optional[float] = A(_S3("--com-scale"), "scale of the CoM draw", Float(), 1.0)
    cpu: Optional[bool] = A(_S3("--cpu"), "the float64 CPU law (a smoke; no timing meaning)", Bool(), False)
    dry: Optional[bool] = A(_S3("--dry"), "check imports, the law map, the motion and the config only", Bool(), False)
    no_eval: Optional[bool] = A(_S3("--no-eval"), "skip the checkpoint evaluation", Bool(), False)
    eval_n: Optional[int] = A(_S3("--eval-n"), "evaluation worlds", Int(), 1024)
    eval_seed: Optional[int] = A(_S3("--eval-seed"), "the evaluation seed (unset: the training seed)", Int())
    score: Optional[str] = A(_S3("--score"), "the actors each checkpoint is scored with, comma-separated, in order", Str(), "ema,raw")
    reward_scale: Optional[float] = A(_S3("--reward-scale"), "the return and the critic's targets see this x reward", Float())
    alpha_fixed: Optional[float] = A(_S3("--alpha-fixed"), "a fixed entropy temperature (no temperature step)", Float())
    action_box: Optional[float] = A(_S3("--action-box"), "the action box half-width for every joint (unset: the model rule)", Float())
    target_entropy: Optional[str] = A(_S3("--target-entropy"), "the target entropy rule", Str(("per_dim", "noise")))
    action_noise: Optional[float] = A(_S3("--action-noise"), "the action noise for target_entropy noise (action units)", Float())
    init_alpha: Optional[float] = A(_S3("--init-alpha"), "the entropy temperature's start (unset: the trainer's 0.1)", Float())
    segments: Optional[int] = A(_S3("--segments"), "the window's autograd / CUDA-graph segments (unset: 1)", Int())
    overflow_done: Optional[bool] = A(_S3("--overflow-done"), "treat an overflowed world as done", Bool(), False)
    aflag_max_frac: Optional[float] = A(_S3("--aflag-max-frac"), "fail when the adjoint's bad-record world-steps exceed this fraction",
                                        Float(), 0.01)
    critic_iters: Optional[int] = A(_S3("--critic-iters"), "the critic's regression iterations per update (unset: the trainer's 4)",
                                    Int())
    capture: Optional[bool] = A(_S3("--capture"), "capture the window as a CUDA graph after update 1", Bool(), False)
    capture_warmup: Optional[int] = A(_S3("--capture-warmup"), "updates before the capture", Int(), 2)
    fused: Optional[bool] = A(_S3("--fused"), "the old name of the compiled default", Bool(), False)
    eager: Optional[bool] = A(_S3("--eager"), "the eager training env instead of the compiled one", Bool(), False)
    resume: Optional[bool] = A(_S3("--resume"), "continue the run in `out` from its resume.pt", Bool(), False)
    score_only: Optional[bool] = A(_S3("--score-only"), "score the saved checkpoints of the run in `out` only", Bool(), False)
    eval_file: Optional[str] = A(_S3("--eval-file"), "the eval rows' file name in `out` (score-only)", Str(), "eval.jsonl")
    easy_every: Optional[int] = A(_S3("--easy-every"), "run the easy benchmark every N updates (0: never)", Int(), 0)
    easy_dense_until: Optional[int] = A(_S3("--easy-dense-until"), "after this update the easy benchmark runs every easy_sparse_every",
                                        Int(), 1000)
    easy_sparse_every: Optional[int] = A(_S3("--easy-sparse-every"), "the easy benchmark's sparse period (updates)", Int(), 100)
    easy_score: Optional[str] = A(_S3("--easy-score"), "the actors the easy benchmark scores, comma-separated", Str(), "ema,raw")
    easy_mpkpe_bar: Optional[float] = A(_S3("--easy-mpkpe-bar"), "the easy pass also needs MPKPE at or below this (m)", Float())


@dataclasses.dataclass
class TrainerG1Ppo:
    npz: Optional[str] = A(_PA("--npz"), "the side-kick motion (.npz; {refs})", Str(), None, required=G1P)
    out: Optional[str] = A(_PA("--out"), "the run directory ({out})", Str(), None, required=G1P)
    n_env: Optional[int] = A(_PA("--n"), "parallel worlds", Int(), 2048)
    rollouts: Optional[int] = A(_PA("--rollouts"), "steps per world per iteration", Int(), 6)
    max_active: Optional[float] = A(_PA("--max-active"), "stop after this many active seconds (s)", Float(), 120.0)
    max_iters: Optional[int] = A(_PA("--max-iters"), "stop after this many iterations", Int(), 3000)
    bench_every: Optional[int] = A(_PA("--bench-every"), "benchmark every N iterations", Int(), 5)
    pf_every: Optional[int] = A(_PA("--pf-every"), "first-pass check every N iterations", Int(), 5)
    cpu: Optional[bool] = A(_PA("--cpu"), "the float64 CPU law (a smoke; no timing meaning)", Bool(), False)
    eval_n: Optional[int] = A(_PA("--eval-n"), "evaluation worlds", Int(), 32)
    success_threshold: Optional[float] = A(_PA("--success-threshold"), "the criterion's success rate", Float(), 0.9)
    capture: Optional[bool] = A(_PA("--capture"), "capture the rollout and the update after iteration 1", Bool(), False)
    all: Optional[bool] = A(_PA("--all"), "PPOAll: fused env regions, compiled loss and Newton-Schulz, TF32 (needs capture)", Bool(),
                            False)
    dry: Optional[bool] = A(_PA("--dry"), "check imports, the law map and the motion on the CPU only", Bool(), False)


@dataclasses.dataclass
class Trainer:
    horizon: Optional[int] = S("DN_STEPS_NUM", "the SAPO window (control steps; unset: the env config's)", Int())
    actor_units: Optional[list] = S("DN_ACTOR_UNITS", "the actor's hidden layer widths", ListC(Int(), conv=_units), [128, 64, 32])
    critic_units: Optional[list] = S("DN_CRITIC_UNITS", "the critic's hidden layer widths", ListC(Int(), conv=_units), [64, 64])
    out_bias: Optional[Union[float, str]] = S("DN_OUT_BIAS", "the actor's output bias ('none': no bias; unset: the env config's)",
                                              FloatOr("none"))
    action_grad_clip: Optional[Union[float, str]] = S("DN_ACTION_GRAD_CLIP", "the per-env action-gradient clip ('none': no clip; "
                                                      "unset: the env config's)", FloatOr("none", lower=True))
    gamma: Optional[float] = S("DN_GAMMA", "the discount (unset: 0.99)", Float())
    actor_lr: Optional[float] = S("DN_ACTOR_LR", "the actor's learning rate (unset: the algorithm's)", Float())
    critic_lr: Optional[float] = S("DN_CRITIC_LR", "the critic's learning rate (unset: the algorithm's)", Float())
    ema: Optional[bool] = S("LEARN_EMA", "keep an EMA shadow of the actor beside the raw weights", Flag01(), False)
    arm: Optional[str] = S("LEARN_ARM", "imitation: the critic arm", Str(("a0", "a1", "a2", "tf32", "nc", "a1tf32")), None,
                           required=IMIT)
    init_ckpt: Optional[str] = S("SUITE_INIT_CKPT", "warm start from this checkpoint ({init})", Str())
    init_resume_env_steps: Optional[bool] = S("SUITE_INIT_RESUME_ENV_STEPS", "a warm start resumes the env step counter", Flag01(),
                                              False)
    ema_restart: Optional[bool] = S("TW14_EMA_RESTART", "walking: a warm start restarts the EMA count", Flag01(), False)
    lr_sched: Optional[str] = S("TW14_LR_SCHED", "walking: the learning-rate schedule: const | floor:FRAC:EPOCH (unset: linear)", Str())
    chain: Optional[str] = S("D16_TW_CHAIN", "walking: the warm-chain kind (S290 | GCOT)", Str())
    chain_src: Optional[str] = S("D16_TW_CHAIN_SRC", "walking: the S290 chain's source run", Str())
    apex_rms_hold: Optional[bool] = S("APEX_RMS_HOLD", "imitation apex: hold the observation normaliser", Truthy(), False)
    sapo: "TrainerSapo" = T(TrainerSapo, "SAPO (walking, imitation)")
    g1_sapo: "TrainerG1Sapo" = T(TrainerG1Sapo, "the G1 SAPO runner's arguments")
    g1_ppo: "TrainerG1Ppo" = T(TrainerG1Ppo, "the G1 PPO runner's arguments")


# ------------------------------------------------------------------------------------------------------------------------ [impl]

@dataclasses.dataclass
class Impl:
    fk_compile: Optional[bool] = S("DN_FK_COMPILE", "kinematics compiled", Flag01(), False)
    fk_pointwise: Optional[bool] = S("DN_FK_POINTWISE", "kinematics in the pointwise form", Flag01(), False)
    twist_compile: Optional[bool] = S("DN_TWIST_COMPILE", "the twist recursion compiled", Flag01(), False)
    mimic_compile: Optional[bool] = S("DN_MIMIC_COMPILE", "MuscleMimic's reward compiled", Flag01(), False)
    glue: Optional[bool] = S("E0_ENV14_GLUE", "the env bridge's glue (charts, transposes) compiled", Flag01(), False)
    rew14: Optional[bool] = S("E0_ENV14_REW14", "the fused reward node (unset: on where supported, with the glue)", Flag01())
    rew14_skip_env_act: Optional[bool] = S("E0_REW14_SKIP_ENV_ACT", "the reward node owns the activation (the env skips its own)",
                                           Flag01(), False)
    p3: Optional[bool] = S("E0_P3", "the actor window captured as CUDA graphs (imitation)", Flag01(), False)
    p4: Optional[bool] = S("E0_P4", "the masked reset", Flag01(), False)
    p4b: Optional[bool] = S("E0_P4B", "the masked reset graphed inside the actor window", Flag01(), False)
    p4_p3mode: Optional[str] = S("E0_P4_P3MODE", "the masked reset's mode", Str(), "graph")
    p4_out: Optional[str] = S("P4_OUT", "the masked reset's output directory (required with p4b)", Str())
    levers: Optional[list] = S("E0SPEED_LEVERS", "imitation speed levers (m1c: the critic compiled in place; sapo_vec.py compares the "
                               "whole string)", ListC(Str()), [], required=IMIT)
    inductor_deterministic: Optional[bool] = S("TORCHINDUCTOR_DETERMINISTIC", "G1 compiled step: deterministic Inductor", Flag01(), False)
    engine14: Optional[bool] = S("E0_ENGINE14", "the D16 engine (the only engine; walking asserts 1)", Flag01(), False, required=WALK)
    equil14: Optional[bool] = S("E0_ENV14_EQUIL14", "the engine's fibre equilibrium at reset (unset: with the glue)", Flag01())
    ground14: Optional[bool] = S("E0_ENV14_GROUND14", "the reset's grounding on the engine's contact (walking asserts 1)", Flag01(),
                                 False, required=WALK)
    kinlatch: Optional[bool] = S("E0_ENV14_KINLATCH", "the mirror latch on the engine's contact (walking asserts 1)", Flag01(), False,
                                 required=WALK)
    no_old: Optional[bool] = S("E0_ENV14_NO_OLD", "no old-engine stand-ins (walking asserts 1)", Flag01(), False, required=WALK)
    tree14: Optional[str] = S("E0_TREE14", "the engine source tree ({root}; asserted to be the package)", Str(), None, required=WI)
    engine_src_root: Optional[str] = S("D16_ENGINE_SRC_ROOT", "the G1 engine's source root (unset: the package)", Str())
    backend: Optional[str] = S("E0_ENV14_BACKEND", "the engine device: cuda or cpu", Str(), "cuda")
    cpu_lib: Optional[str] = S("E0_ENV14_CPU_LIB", "the CPU engine library (with backend cpu)", Str())
    engine_extra: Optional[list] = S("D16_ENGINE_EXTRA", "extra compiler flags for the G1 engine build", ListC(Str(), sep=" "), [])
    soft14_extra: Optional[list] = S("SOFT14_EXTRA", "extra compiler flags for the soft14 CPU build", ListC(Str(), sep=" "), [])
    soft_capi_extra: Optional[list] = S("SOFT_CAPI_EXTRA", "extra compiler flags for the G1 CPU build", ListC(Str(), sep=" "), [])
    critic_overlap: Optional[bool] = A({"walking": "--tw1-e5", "imitation": "--e5"}, "the critic on a side stream during the actor's "
                                       "backward", Bool(), False)
    capture: Optional[bool] = A({"walking": "--tw1-capture"}, "walking: the captured window (the default on CUDA)", Bool(), False)
    eager: Optional[bool] = A({"walking": "--tw1-eager"}, "walking: the eager loop on CUDA (debugging)", Bool(), False)
    reset_pool: Optional[bool] = A({"walking": "--tw1-pool"}, "walking: the reset pool (the default on CUDA)", Bool(), False)
    no_pool: Optional[bool] = A({"walking": "--tw1-no-pool"}, "walking: the captured window without the reset pool", Bool(), False)
    window_eager: Optional[bool] = A({"walking": "--tw1-window-eager"}, "walking: the window in eager mode with its pool", Bool(), False)
    k2: Optional[bool] = A({"walking": "--tw1-k2"}, "walking: the mirror latch read from the reward's kinematics", Bool(), False)
    tf32: Optional[bool] = A({"walking": "--tw1-tf32"}, "walking: TF32 matmuls", Bool(), False)
    m1c: Optional[bool] = A({"walking": "--tw1-m1c"}, "walking: the critic compiled in place", Bool(), False)
    critic_iters: Optional[int] = A({"walking": "--tw1-critic-iters"}, "walking: the critic's iterations per epoch (unset: the "
                                    "algorithm's)", Int())


# ---------------------------------------------------------------------------------------------------------------------- [config]

@dataclasses.dataclass
class Config:
    schema: str = SCHEMA
    name: Optional[str] = None
    run: Run = T(Run, "the run: trainer, path, seed, checkpoints")
    model: Model = T(Model, "the body, its case and the engine options")
    task: Task = T(Task, "the task: control rate, episode, reset, command, terrain, termination, reference")
    reward: Reward = T(Reward, "the reward's parameters and weights")
    trainer: Trainer = T(Trainer, "the learning algorithm")
    impl: Impl = T(Impl, "implementation choices: compiled paths, capture, engine switches, build")


SECTIONS = ("run", "model", "task", "reward", "trainer", "impl")


# ------------------------------------------------------------------------------------------------------------------- the index

def is_section(f):
    return f.metadata.get("section", False)


def leaves(cls=Config, prefix=()):
    """every leaf field as (path, dataclasses.Field), in declaration order"""
    out = []
    for f in dataclasses.fields(cls):
        if cls is Config and f.name in ("schema", "name"):
            continue
        if is_section(f):
            out += leaves(f.default_factory, prefix + (f.name,))
        else:
            out.append((prefix + (f.name,), f))
    return out


def _build_index():
    legacy, argv = {}, {}
    for path, f in leaves():
        m = f.metadata
        if m["argv"] is not None:
            for t, flag in m["argv"].items():
                assert flag not in argv.setdefault(t, {}), (t, flag)
                argv[t][flag] = (path, f)
            continue
        if isinstance(m["codec"], Weight):
            for key, suf, codec in SCHEDULE_KEYS:
                name = m["legacy"] + suf
                assert name not in legacy, name
                legacy[name] = (path, key, codec)
        elif m["legacy"] != "trainer (task file key)":
            assert m["legacy"] not in legacy, m["legacy"]
            legacy[m["legacy"]] = (path, None, m["codec"])
    return legacy, argv


LEGACY, ARGV = _build_index()        # LEGACY: env name -> (path, schedule key or None, codec); ARGV: trainer -> flag -> (path, field)

# The trainer argument order to_legacy writes (the paper's launch lines' own order); "train" is the suite's subcommand.
ARGV_ORDER = {
    "walking": ["--tw1-e5", "--tw1-capture", "--tw1-pool", "--tw1-k2", "--tw1-tf32", "--tw1-critic-iters", "--tw1-no-final-eval",
                "--tw1-m1c", "--tw1-eager", "--tw1-no-pool", "--tw1-window-eager", "--tw1-log-cmd", "--tw1-log-weights",
                "--tw1-stamps", "train", "--envs", "--algos", "--n-env", "--seed", "--epochs", "--out-dir", "--profile", "--steps-num",
                "--substeps"],
    "imitation": ["--e5", "train", "--out-dir", "--envs", "--algos", "--n-env", "--steps-num", "--seed", "--epochs", "--profile",
                  "--substeps"],
    "g1_sapo": ["--npz", "--out", "--seed", "--n", "--H", "--iters", "--ckpt-every", "--nodr", "--residual", "--capture", "--actor-lr",
                "--critic-iters", "--reward-scale", "--action-box", "--easy-every", "--easy-dense-until", "--easy-sparse-every",
                "--easy-mpkpe-bar", "--decay-iters", "--kappa", "--com-dr", "--com-scale", "--cpu", "--dry", "--no-eval", "--eval-n",
                "--eval-seed", "--score", "--alpha-fixed", "--target-entropy", "--action-noise", "--init-alpha", "--segments",
                "--overflow-done", "--aflag-max-frac", "--capture-warmup", "--fused", "--eager", "--resume", "--score-only",
                "--eval-file", "--easy-score"],
    "g1_ppo": ["--npz", "--out", "--seed", "--max-active", "--capture", "--all", "--n", "--rollouts", "--max-iters", "--bench-every",
               "--pf-every", "--cpu", "--eval-n", "--success-threshold", "--dry"],
}
for _t in TRAINERS:
    assert sorted(x for x in ARGV_ORDER[_t] if x != "train") == sorted(ARGV[_t]), _t
    assert ("train" in ARGV_ORDER[_t]) == (_t in WI), _t


def get(cfg, path):
    o = cfg
    for p in path:
        o = getattr(o, p)
    return o


def put(cfg, path, value):
    o = cfg
    for p in path[:-1]:
        o = getattr(o, p)
    setattr(o, path[-1], value)


def validate(cfg):
    """types, choices, the required fields for the config's trainer, and trainer arguments only for their trainer"""
    assert isinstance(cfg, Config), type(cfg)
    assert cfg.schema == SCHEMA, f"schema {cfg.schema!r}: this reader is {SCHEMA!r}"
    assert isinstance(cfg.name, str) and cfg.name, f"name: a non-empty string, not {cfg.name!r}"
    t = cfg.run.trainer
    assert t in TRAINERS, f"run.trainer {t!r}: one of {TRAINERS}"
    for path, f in leaves():
        v, m = get(cfg, path), f.metadata
        key = ".".join(path)
        if v is None:
            assert t not in m["required"], f"{key} ({m['legacy']}) is required for trainer {t}"
            continue
        m["codec"].check(v, key)
        if m["argv"] is not None:
            assert t in m["argv"], f"{key} ({m['legacy']}) is an argument of {sorted(m['argv'])}, not of trainer {t}"
    return cfg


def codec_of(name):
    """the codec of a legacy environment name (a schedule key included)"""
    assert name in LEGACY, f"{name}: not a setting this schema maps"
    return LEGACY[name][2]


__all__ = ["SCHEMA", "TRAINERS", "Config", "Schedule", "SCHEDULE_KEYS", "LEGACY", "ARGV", "ARGV_ORDER", "leaves", "validate", "get",
           "put", "codec_of", "toml_lit", "toml_str", "fmt_num", "parse_num"]
