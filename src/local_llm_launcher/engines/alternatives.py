"""Foreground servers for installed Strata, NInfer and TensorFold builds."""
import json
import os
from pathlib import Path
import shutil

from .. import catalog
from ._args import build_args_and_env


ENGINES = {
    "strata": ("strata",),
    "ninfer": ("ninfer-serve",),
    "tensorfold": ("tensorfold", "tensorfold-native"),
}


def find(engine: str, hint: str | None = None) -> str | None:
    """Honor an explicit path even if a different build is on PATH."""
    if hint:
        return shutil.which(os.path.expanduser(hint))
    return next((path for name in ENGINES[engine] if (path := shutil.which(name))), None)


def _strata_args(path: Path, config: dict) -> list[str]:
    # Strata's run config names an executable. Only pass configs the user has
    # explicitly selected as trusted, never files found in a model download.
    try:
        run = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        raise ValueError("Choose a readable JSON run config made by Strata.") from None
    if (not isinstance(run, dict) or not isinstance(run.get("args"), list)
            or not all(isinstance(arg, str) for arg in run["args"])
            or not all(isinstance(run.get(k), str) and run[k] for k in ("exe", "tokenizer"))):
        raise ValueError("Choose a Strata run config with exe, tokenizer and args.")
    if run.get("before_load") or run.get("mcp_servers"):
        raise ValueError("Choose a Strata config without startup scripts or tool servers for offline use.")
    if (config.get("parallel") is not None and not run.get("split_engine_note")
            and any(arg in ("--batch", "--slots") for arg in run["args"])):
        raise ValueError("This Strata config sets its own chat count. Leave Simultaneous chats blank.")
    return ["serve", "--config", str(path), "--offline"]


def _model_args(engine: str, model: dict, config: dict) -> list[str]:
    if not model.get("path"):
        raise ValueError("Select a locally installed model.")
    path = Path(model["path"]).expanduser().absolute()
    if engine == "strata":
        if (model.get("format") != "strata" or model.get("source") == "hf-cache"
                or path.suffix.lower() != ".json" or not path.is_file()):
            raise ValueError("Choose a trusted local Strata run config (.json).")
        return _strata_args(path, config)
    if engine == "ninfer":
        if model.get("format") != "ninfer" or path.suffix.lower() != ".ninfer" or not path.is_file():
            raise ValueError("Choose a local .ninfer model. For a split model, choose the main file.")
        return [str(path)]
    if (model.get("format") != "safetensors" or not (path / "config.json").is_file()
            or not any(f.is_file() for f in path.glob("*.safetensors"))):
        raise ValueError("TensorFold needs a supported local folder with config.json and safetensors weights.")
    return ["serve", str(path), "--no-pull"]


def build(engine: str, model: dict, config: dict, binary: str | None) -> dict:
    if engine not in ENGINES:
        raise ValueError("Unknown local server.")
    if not binary:
        raise ValueError(f"Install {ENGINES[engine][0]} or select its executable in Settings.")
    if config.get("host") not in (None, "", "127.0.0.1"):
        raise ValueError("This server runs on this computer only (127.0.0.1).")
    if config.get("extra_args") or config.get("api_key") or config.get("hf_token"):
        raise ValueError("Use the listed launch settings. Extra arguments and credentials are unsupported.")

    args = _model_args(engine, model, config)
    port = config.get("port", catalog.defaults(engine)["port"])
    values = {**config, "port": port}
    for spec in catalog.load_catalog(engine)["flags"]:
        value = values.get(spec["key"])
        if value is None and spec["key"] != "port":
            continue
        if spec["type"] == "int" and (type(value) is not int or not spec["min"] <= value <= spec["max"]):
            raise ValueError(f"{spec['label']} must be a whole number from {spec['min']} to {spec['max']}.")
        if spec["type"] == "bool" and type(value) is not bool:
            raise ValueError(f"Turn {spec['label']} on or off.")
    flags, env, _ = build_args_and_env(engine, values)
    return {"argv": [binary, *args, "--host", "127.0.0.1", *flags], "env": env, "port": port,
            "health_url": f"http://127.0.0.1:{port}/health"}
