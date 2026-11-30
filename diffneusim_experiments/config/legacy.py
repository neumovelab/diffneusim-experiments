"""The legacy task file (name, trainer, args = the trainer's argv, [settings] = environment names to strings) to the typed config
and back.

    cfg = from_legacy(tomllib.loads(text))          # prints a deprecation line
    name, trainer, settings, args = to_legacy(cfg)

The round trip keeps the trainer, the argument list string for string, and the settings' key set; each setting's value converts,
through the reference code's own conversion at its read sites, to the same value (same_value). A float's text may change form
("0.10" comes back as "0.1": float() gives the same double); a field a read site compares as a string comes back string-identical.
Placeholders ({root} {out} {case} {refs} {init}) pass through as strings.
"""
import pathlib
import sys

from diffneusim_experiments.config.schema import (ARGV, ARGV_ORDER, LEGACY, SCHEDULE_KEYS, TRAINERS, WI, Bool, Config, Schedule, Weight,
                                            codec_of, get, leaves, put, validate)

if sys.version_info >= (3, 11):
    import tomllib
else:                                   # Python 3.10 (the GPU hosts' venvs): the same parser, as a package
    import tomli as tomllib

LEGACY_KEYS = {"name", "trainer", "args", "settings", "run_env"}   # run_env: a run's record, not part of the task (as Task.load)


def same_value(name, a, b):
    """True when the reference code reads the two strings of setting `name` as the same value: floats bit for bit through float(),
    lists through the read site's own parse, and every name a read site compares as a string (str fields, 0/1 flags, ...) string
    for string. The comparison a record check (e.g. a warm chain's parent check) uses."""
    assert isinstance(a, str) and isinstance(b, str), (name, a, b)
    c = codec_of(name)
    return c.conv(a) == c.conv(b)


def _parse_args(cfg, trainer, args):
    table = ARGV[trainer]
    seen, i, train = set(), 0, 0
    while i < len(args):
        x = args[i]
        if x == "train" and trainer in WI:
            train += 1
            i += 1
            continue
        assert x in table, f"{cfg.name}: argument {x!r} is not one the {trainer} trainer takes"
        assert x not in seen, f"{cfg.name}: argument {x} given twice"
        seen.add(x)
        path, f = table[x]
        c = f.metadata["codec"]
        if isinstance(c, Bool):
            put(cfg, path, not f.metadata["invert"])
            i += 1
        else:
            assert i + 1 < len(args), f"{cfg.name}: {x} needs a value"
            s = args[i + 1]
            v = c.parse(s, f"{cfg.name}: {x}")
            assert c.text(v) == s, f"{cfg.name}: {x} {s!r} does not round-trip (as {c.text(v)!r}); arguments are kept string for string"
            put(cfg, path, v)
            i += 2
    if trainer in WI:
        assert train == 1, f"{cfg.name}: the {trainer} trainer's argv carries the suite's subcommand 'train' once"


def from_legacy(d, quiet=False):
    """a legacy task file's dict (as tomllib reads it) to a validated Config"""
    extra = sorted(set(d) - LEGACY_KEYS)
    assert not extra, f"unknown task fields {extra}"
    name, trainer = d["name"], d["trainer"]
    assert trainer in TRAINERS, f"{name}: trainer {trainer!r} is not one of {TRAINERS}"
    if not quiet:
        print(f"[config] {name}: a legacy task file ([settings] + args) translated to the typed config ({len(d.get('settings', {}))} "
              f"settings); the legacy format is deprecated, write the config with diffneusim_experiments.config.dump", file=sys.stderr,
              flush=True)
    cfg = Config(name=name)
    cfg.run.trainer = trainer
    scheds = {}
    for k, s in d.get("settings", {}).items():
        assert isinstance(s, str), f"{name}: setting {k} is not a string: {s!r}"
        assert k in LEGACY, f"{name}: setting {k} is not one this schema maps (a typo, or a name the release removed)"
        path, key, c = LEGACY[k]
        v = c.parse(s, f"{name}: {k}")
        assert c.conv(c.text(v)) == c.conv(s), f"{name}: {k}={s!r} does not convert back to the same value (as {c.text(v)!r})"
        if key is None:
            put(cfg, path, v)
        else:
            scheds.setdefault(path, {})[key] = v
    for path, keys in scheds.items():
        if set(keys) == {"start"}:
            put(cfg, path, keys["start"])
        else:
            put(cfg, path, Schedule(**keys))
    _parse_args(cfg, trainer, list(d.get("args", ())))
    return validate(cfg)


def load_legacy(path, quiet=False):
    return from_legacy(tomllib.loads(pathlib.Path(path).read_text(encoding="utf-8")), quiet=quiet)


def to_legacy(cfg):
    """(name, trainer, settings: {env name: string}, args: [string]) for a Config"""
    validate(cfg)
    trainer = cfg.run.trainer
    settings, byflag = {}, {}
    for path, f in leaves():
        v, m = get(cfg, path), f.metadata
        if v is None or path == ("run", "trainer"):
            continue
        if m["argv"] is not None:
            byflag[m["argv"][trainer]] = (v, f)
            continue
        if isinstance(m["codec"], Weight):
            if isinstance(v, Schedule):
                for key, suf, c in SCHEDULE_KEYS:
                    if getattr(v, key) is not None:
                        settings[m["legacy"] + suf] = c.text(getattr(v, key))
            else:
                settings[m["legacy"]] = _num_text(v)
            continue
        settings[m["legacy"]] = m["codec"].text(v)
    args = []
    for flag in ARGV_ORDER[trainer]:
        if flag == "train":
            args.append("train")
            continue
        if flag not in byflag:
            continue
        v, f = byflag[flag]
        if isinstance(f.metadata["codec"], Bool):
            if v != f.metadata["invert"]:
                args.append(flag)
        else:
            args += [flag, f.metadata["codec"].text(v)]
    return cfg.name, trainer, dict(sorted(settings.items())), args


def _num_text(v):
    return SCHEDULE_KEYS[0][2].text(v)
