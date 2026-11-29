"""Shared helper: turn a config dict into CLI args using the flag catalog."""
from __future__ import annotations

import shlex
from typing import Any, Dict, List, Tuple

from .. import catalog


def build_args_and_env(engine: str, config: Dict[str, Any]) -> Tuple[List[str], Dict[str, str], List[str]]:
    """Returns (argv_flags, env, extra_args) for the given engine config.

    Only flags explicitly present in `config` are emitted — catalog defaults are
    for display and advice, not for the command line. Sending every default makes
    commands brittle across engine versions (e.g. vLLM removed --swap-space).

    Flags with `"flag": null` in the catalog are routed to environment variables
    (when `env_var` is set) or returned as parsed extra args (`extra_args`).
    """
    spec_by_key = {f["key"]: f for f in catalog.load_catalog(engine)["flags"]}

    argv: List[str] = []
    env: Dict[str, str] = {}
    extra: List[str] = []

    for key, value in config.items():
        spec = spec_by_key.get(key)
        if spec is None or value is None:
            continue
        cli_flag = spec.get("flag")
        if cli_flag is None:
            if key == "extra_args":
                try:
                    extra = shlex.split(str(value))
                except ValueError as exc:
                    raise ValueError(f"Invalid quoting in extra CLI flags: {exc}") from exc
            elif spec.get("env_var"):
                env[spec["env_var"]] = str(value)
            continue
        if spec["type"] == "bool":
            if value:
                argv.append(cli_flag)
            elif spec.get("negative_flag"):
                argv.append(spec["negative_flag"])
        else:
            argv.extend([cli_flag, str(value)])

    return argv, env, extra
