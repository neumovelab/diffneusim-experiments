"""The typed training config: schema (dataclasses), loader and dumper for the new TOML format, the translator from and to the
legacy task files ([settings] environment names + trainer argv), and the CONFIG_REFERENCE.md generator."""
from diffneusim_experiments.config.schema import SCHEMA, TRAINERS, Config, Schedule
from diffneusim_experiments.config.load import dump, load, loads
from diffneusim_experiments.config.legacy import from_legacy, load_legacy, same_value, to_legacy

__all__ = ["SCHEMA", "TRAINERS", "Config", "Schedule", "dump", "load", "loads", "from_legacy", "load_legacy", "same_value", "to_legacy"]
