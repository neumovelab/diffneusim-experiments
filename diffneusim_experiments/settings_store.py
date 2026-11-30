"""The run's settings: the one place the paper package reads them from. A run (diffneusim_experiments.run / Task.run) fills it from its task;
the process environment is never read for a setting (the shell cannot change a run behind its task file).

Keys are the setting names (diffneusim_experiments.tasks.settings), values strings, read with the interface the code used on its environment
before the split (get, [], in, items, and the writes a few tools make). The engine's options are set through diffneusim.options.
"""


class _Store:
    def __init__(self):
        self._d = {}

    def get(self, k, default=None):
        return self._d.get(k, default)

    def __getitem__(self, k):
        return self._d[k]

    def __setitem__(self, k, v):
        assert isinstance(v, str), f"setting {k}: values are strings, got {v!r}"
        self._d[k] = v

    def __contains__(self, k):
        return k in self._d

    def __iter__(self):
        return iter(list(self._d))

    def items(self):
        return list(self._d.items())

    def update(self, d=(), **kw):
        for k, v in dict(d, **kw).items():
            self[k] = v


SETTINGS = _Store()
