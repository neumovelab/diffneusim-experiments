"""The new config format: load(path) / loads(text) -> Config, dump(Config) -> TOML text, with load(dump(c)) == c.

Unknown keys are refused, every value is type-checked against the schema, and nothing here reads the environment.
"""
import dataclasses
import pathlib
import sys

from diffneusim_experiments.config.schema import SCHEDULE_KEYS, SECTIONS, Config, Schedule, Weight, is_section, toml_lit, toml_str, validate

if sys.version_info >= (3, 11):
    import tomllib
else:                                   # Python 3.10 (the GPU hosts' venvs): the same parser, as a package
    import tomli as tomllib


def _fill(obj, table, where):
    fields = {f.name: f for f in dataclasses.fields(obj)}
    for k, v in table.items():
        key = f"{where}.{k}"
        assert k in fields, f"{key}: unknown key (the schema has {sorted(fields)})"
        f = fields[k]
        if is_section(f):
            assert isinstance(v, dict), f"{key}: a table, not {v!r}"
            _fill(getattr(obj, k), v, key)
            continue
        c = f.metadata["codec"]
        if isinstance(c, Weight) and isinstance(v, dict):
            names = [n for n, _, _ in SCHEDULE_KEYS]
            bad = sorted(set(v) - set(names))
            assert not bad, f"{key}: unknown schedule keys {bad} (the keys are {names})"
            v = Schedule(**v)
        else:
            assert not isinstance(v, dict), f"{key}: a value, not a table"
        c.check(v, key)
        setattr(obj, k, v)


def loads(text):
    d = tomllib.loads(text)
    allowed = {"schema", "name", *SECTIONS}
    bad = sorted(set(d) - allowed)
    assert not bad, f"unknown top-level keys {bad} (allowed: {sorted(allowed)})"
    assert "schema" in d, "the config names its schema (schema = \"diffneusim-experiments/1\")"
    cfg = Config(schema=d["schema"], name=d.get("name"))
    for s in SECTIONS:
        if s in d:
            assert isinstance(d[s], dict), f"[{s}]: a table"
            _fill(getattr(cfg, s), d[s], s)
    return validate(cfg)


def load(path):
    return loads(pathlib.Path(path).read_text(encoding="utf-8"))


def _section_lines(obj, prefix, comments):
    direct, subs = [], []
    for f in dataclasses.fields(obj):
        v = getattr(obj, f.name)
        if is_section(f):
            subs += _section_lines(v, prefix + (f.name,), comments)
            continue
        if v is None:
            continue
        line = f"{f.name} = {toml_lit(v)}"
        if comments:
            line += f"  # {f.metadata['legacy']}"
        direct.append(line)
    out = []
    if direct:
        out += ["", "[" + ".".join(prefix) + "]"] + direct
    return out + subs


def dump(cfg, comments=True):
    """the config as TOML (every set field; unset fields are left out); comments name each field's legacy setting or flag"""
    validate(cfg)
    lines = [f"schema = {toml_str(cfg.schema)}", f"name = {toml_str(cfg.name)}"]
    for s in SECTIONS:
        lines += _section_lines(getattr(cfg, s), (s,), comments)
    return "\n".join(lines) + "\n"
