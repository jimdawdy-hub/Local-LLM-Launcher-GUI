"""Option names advertised by a server's own CLI, with offline references."""
from functools import lru_cache
from importlib import resources
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess


_OPTION = re.compile(r"--?[A-Za-z0-9][A-Za-z0-9_.-]*")
_DECLARATION = re.compile(r"^ {0,12}(?=--?[A-Za-z0-9])")
_ALIAS_SEPARATOR = re.compile(r"^(?: [^,\s]+)?(?:,\s*| \| )(?=--?[A-Za-z0-9])")
_MANAGED = {"-h", "--help", "--usage", "--version", "-m", "--model", "--host",
            "--port", "--config", "--uds", "--api-key", "--api-key-file",
            "--hf-token", "--hf-token-file", "--list-devices", "--completion-bash"}
_EXPLICIT = {"--agent", "--ui-agent", "--ui-mcp-proxy", "--cors-proxy", "--connect",
             "--connect-code", "--rpc", "--enable-unsafe-tools", "--allow-unauthenticated-tools",
             "--media-allow-private-urls", "--ui-mcp-proxy-allow-private-urls", "--ssl-key-file"}

_FLAG_CHOICES = re.compile(
    r"(?m)^ {0,12}(--[A-Za-z0-9][A-Za-z0-9_.-]*)"
    r"(?:[ \t]+[^\n]*?)?\s*"
    r"(?:\{([^{}]+)\}|\[([^\[\]]+)\])"
)
_CHOICE_VALUE = re.compile(r"[A-Za-z0-9_.-]+")


def flag_choices(output: str) -> dict[str, list[str]]:
    """Parse choice lists printed in a CLI help screen.

    Handles argparse ``{a,b}`` braces (including lists wrapped across lines)
    and bracket lists such as vLLM's ``['auto', 'bfloat16', ...]``.
    """
    choices: dict[str, list[str]] = {}
    for match in _FLAG_CHOICES.finditer(output):
        body = match.group(2) if match.group(2) is not None else match.group(3)
        values = []
        for raw in body.replace("\n", " ").split(","):
            value = raw.strip().strip("'\"")
            if not _CHOICE_VALUE.fullmatch(value):
                values = []
                break
            values.append(value)
        if values:
            choices[match.group(1)] = values
    return choices


_VLLM_PARSER_SCRIPT = r"""
import importlib.util, json, os, re

choices = {}
spec = importlib.util.find_spec("vllm")
for root in (spec.submodule_search_locations or []) if spec else []:
    for relative, flag in (
        ("reasoning/__init__.py", "--reasoning-parser"),
        ("tool_parsers/__init__.py", "--tool-call-parser"),
    ):
        try:
            with open(os.path.join(root, relative), encoding="utf-8") as stream:
                text = stream.read()
        except OSError:
            continue
        block = re.search(
            r"(?:_REASONING_PARSERS_TO_REGISTER|_TOOL_PARSERS_TO_REGISTER)\s*=\s*\{(.*?)\n\}",
            text, re.S,
        )
        names = set()
        if block:
            names.update(re.findall(r'^\s*["\']([^"\']+)["\']\s*:', block.group(1), re.M))
        names.update(re.findall(
            r'register_lazy_module\(\s*(?:name\s*=\s*)?["\']([^"\']+)["\']', text
        ))
        if names:
            choices[flag] = sorted(names)
print(json.dumps(choices))
"""


def _python_interpreter(binary: str) -> str | None:
    try:
        with open(binary, "rb") as stream:
            line = stream.readline(4096).decode("utf-8").strip()
        if not line.startswith("#!"):
            return None
        parts = shlex.split(line[2:])
        if len(parts) == 2 and parts[0] == "/usr/bin/env":
            candidate = shutil.which(parts[1])
        elif len(parts) == 1 and os.path.isabs(parts[0]):
            candidate = parts[0]
        else:
            return None
        if candidate and re.fullmatch(r"python(?:\d+(?:\.\d+)*)?", Path(candidate).name):
            return candidate
    except (OSError, UnicodeError, ValueError):
        pass
    return None


def _vllm_parser_choices(binary: str) -> dict[str, list[str]]:
    interpreter = _python_interpreter(binary)
    if not interpreter:
        return {}
    try:
        result = subprocess.run([interpreter, "-c", _VLLM_PARSER_SCRIPT],
                                capture_output=True, text=True, timeout=10)
        data = json.loads(result.stdout) if result.returncode == 0 else {}
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {flag: [str(name) for name in values]
            for flag, values in data.items()
            if isinstance(values, list) and all(isinstance(name, str) for name in values)}


def parse_help(output: str) -> list[dict]:
    options = {}
    for line in output.splitlines():
        if not _DECLARATION.match(line):
            continue
        remaining = line.lstrip()
        names = []
        while match := _OPTION.match(remaining):
            names.append(match[0])
            remaining = remaining[match.end():]
            separator = _ALIAS_SEPARATOR.match(remaining)
            if not separator:
                break
            remaining = remaining[separator.end():]
        argument = re.split(r"\s{2,}", remaining, maxsplit=1)[0].strip()
        if argument.startswith("="):
            argument = argument[1:]
        for name in names:
            options.setdefault(name, {"flag": name, "aliases": names, "argument": argument})
    return list(options.values())


def library_env(binary: str) -> dict:
    env = dict(os.environ)
    directory = str(Path(binary).resolve().parent)
    existing = env.get("LD_LIBRARY_PATH")
    env["LD_LIBRARY_PATH"] = directory + (os.pathsep + existing if existing else "")
    return env


@lru_cache(maxsize=16)
def _probe(engine: str, binary: str, stamp: int) -> list[dict]:
    argv = [binary, "serve", "--help=all"] if engine == "vllm" else [binary, "--help"]
    try:
        result = subprocess.run(argv, env=library_env(binary), capture_output=True, text=True,
                                errors="replace", timeout=15)
    except (OSError, subprocess.SubprocessError):
        return []
    text = result.stdout + "\n" + result.stderr
    options = parse_help(text)
    names = {opt["flag"] for opt in options}
    # ik_llama.cpp prints valid help with exit status 1. Recognize the option
    # registry through required server switches before trusting any output.
    if not ({"--host", "--port"} <= names or {"--model", "--port"} <= names):
        return []
    choices = flag_choices(text)
    if engine == "vllm":
        for flag, values in _vllm_parser_choices(binary).items():
            known = choices.setdefault(flag, [])
            known.extend(value for value in values if value not in known)
    for option in options:
        if option["flag"] in choices:
            option["choices"] = choices[option["flag"]]
    return options


def installed_options(engine: str, binary: str | None) -> list[dict]:
    if not binary or not (path := shutil.which(binary)):
        return []
    try:
        stamp = os.stat(path).st_mtime_ns
    except OSError:
        return []
    return _probe(engine, path, stamp)


@lru_cache(maxsize=3)
def reference(engine: str) -> dict:
    path = resources.files("local_llm_launcher.data") / f"cli_{engine}.json"
    if path.is_file():
        return json.loads(path.read_text())
    return {"options": [], "version": None, "url": None}


def published_options(engine: str, binary: str | None, flags: list[dict]) -> dict:
    live = installed_options(engine, binary)
    upstream = reference(engine)
    curated = {f[k] for f in flags for k in ("flag", "negative_flag") if f.get(k)}
    ignored = curated | _MANAGED
    known = {option["flag"]: option for option in upstream["options"]}
    known.update((option["flag"], option) for option in live)
    active = {option["flag"] for option in live}
    options = []
    for name, option in sorted(known.items()):
        if name.startswith("--") and len(name) > 2 and not ignored.intersection(option["aliases"]):
            entry = {"flag": name, "argument": option["argument"],
                     "available": name in active if live else None}
            if _EXPLICIT.intersection(option["aliases"]):
                entry["manual"] = True
            options.append(entry)
    live_choices = {option["flag"]: option["choices"] for option in live
                    if isinstance(option.get("choices"), list) and option["choices"]}
    return {"upstream_flags": options,
            "upstream_source": {"kind": "installed" if live else "reference",
                                "version": upstream["version"], "url": upstream["url"]},
            "flag_choices": live_choices}
