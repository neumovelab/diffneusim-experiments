"""The inputs of eval/ (records, scores, checkpoints), as INPUTS.toml names them: every file by role, sha256 and a path under the inputs root.

The root is $DIFFNEUSIM_EVAL_INPUTS, else eval/inputs/. A file is hashed the first time a script asks for it, and a
mismatch stops the script.

  python inputs.py check            verify that every input is present and has its sha256
  python inputs.py link DIR [DIR]   fill the root with symlinks to the files found (by sha256) under the given folders
"""
import hashlib
import os
import pathlib
import sys
if sys.version_info >= (3, 11):
    import tomllib
else:                                   # Python 3.10: the same parser, as a package (a dependency there)
    import tomli as tomllib

HERE = pathlib.Path(__file__).resolve().parent
TOML = tomllib.loads((HERE / "INPUTS.toml").read_text())
ROOT = pathlib.Path(os.environ.get("DIFFNEUSIM_EVAL_INPUTS", HERE / "inputs")).resolve()
_verified = set()


def entry(*keys):
    """the INPUTS.toml entry at keys, e.g. entry("tracking", "oneclip", "01_KIT_8")"""
    e = TOML
    for k in keys:
        e = e[k]
    assert "sha256" in e, keys
    return e


def path(*keys_or_entry):
    """the verified path of an input, given its keys or its entry"""
    e = keys_or_entry[0] if isinstance(keys_or_entry[0], dict) else entry(*keys_or_entry)
    p = ROOT / e["path"]
    if p not in _verified:
        assert p.exists(), f"missing input {p} (sha256 {e['sha256']}); see INPUTS.toml"
        h = sha256(p)
        assert h == e["sha256"], f"{p}: sha256 {h}, INPUTS.toml has {e['sha256']}"
        _verified.add(p)
    return p


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def entries(t=TOML, keys=()):
    """every (keys, entry) in INPUTS.toml"""
    for k, v in t.items():
        if isinstance(v, dict):
            if "sha256" in v:
                yield keys + (k,), v
            else:
                yield from entries(v, keys + (k,))


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "check":
        es = {e["path"]: e for _, e in entries()}
        for e in es.values():
            path(e)
        print(f"{len(es)} inputs present and verified under {ROOT}")
    elif cmd == "link":
        want = {}                                  # sha256 -> every entry with that content (some inputs share it)
        for _, e in entries():
            want.setdefault(e["sha256"], []).append(e)
        sizes = {e["bytes"] for es in want.values() for e in es}
        found = {}
        for d in sys.argv[2:]:
            for p in pathlib.Path(d).rglob("*"):
                if p.is_file() and p.stat().st_size in sizes:
                    h = sha256(p)
                    if h in want and h not in found:
                        found[h] = p.resolve()
        n = 0
        for h, p in found.items():
            for e in want[h]:
                dst = ROOT / e["path"]
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.is_symlink() or dst.exists():
                    dst.unlink()
                dst.symlink_to(p)
                n += 1
        missing = [e["path"] for h, es in want.items() if h not in found for e in es]
        print(f"linked {n} of {sum(len(es) for es in want.values())} inputs into {ROOT}")
        assert not missing, f"not found: {missing}"
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
