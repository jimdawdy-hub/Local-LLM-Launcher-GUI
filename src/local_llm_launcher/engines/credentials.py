"""Collect the credentials passed to managed inference servers for log redaction."""
import csv
import os
import re
from pathlib import Path


API_ENV = ("VLLM_API_KEY", "LLAMA_API_KEY", "API_KEY")
SECRET_ENV = (*API_ENV, "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACEHUB_API_TOKEN")
_SECRET_FLAGS = {"--api-key", "--admin-api-key", "--hf-token", "-hft", "--token",
                 "--password", "--secret", "--authorization", "--credentials"}


def read_key_file(path):
    if not path:
        return []
    try:
        return [line for line in Path(path).read_text().splitlines()
                if line and not line.startswith("#")]
    except (OSError, UnicodeError, ValueError):
        return []


def read_env_file(path):
    pairs = (line.partition("=") for line in read_key_file(path))
    return {key: value for key, separator, value in pairs if separator}


def _argv_values(argv, flags, *, multiple=False):
    for index, arg in enumerate(argv):
        name, separator, value = arg.partition("=")
        if name.replace("_", "-") not in flags:
            continue
        if separator:
            yield value
            continue
        for next_arg in argv[index + 1:]:
            if next_arg.startswith("-"):
                break
            yield next_arg
            if not multiple:
                break


def argument_keys(argv, engine):
    keys = list(_argv_values(argv, {"--api-key"}, multiple=engine.startswith("vllm")))
    if engine == "llamacpp":
        keys = [key for value in keys for key in next(csv.reader([value]))]
    for path in _argv_values(argv, {"--api-key-file"}):
        keys.extend(read_key_file(path))
    return [key for key in keys if key]


def secret_values(argv, env, env_file, engine):
    effective_env = {**env, **read_env_file(env_file)}
    values = {effective_env.get(name) for name in SECRET_ENV}
    values.update(argument_keys(argv, engine))
    values.update(_argv_values(argv, _SECRET_FLAGS))
    return sorted((value for value in values if value), key=len, reverse=True)


def redact(data, secrets, *, keep_length=False):
    for secret in secrets:
        value = secret.encode()
        data = data.replace(value, b"*" * len(value) if keep_length else b"[redacted]")
    return data


_OLD_STARTUP = re.compile(rb"^\[launcher\] \S+ starting: (.+)")
_KEY_FIELD = re.compile(rb"""(?i)(?:["'](?:api[_-]key|hf[_-]token)["']\s*:|--(?:api[_-]key|hf[_-]token)(?:=|\s))""")


def scrub_legacy_log(path, secrets):
    """Keep file offsets stable for engines that still have a legacy log open."""
    if path.is_symlink():
        return
    with path.open("r+b") as stream:
        if os.name == "posix":
            os.fchmod(stream.fileno(), 0o600)
        first = _OLD_STARTUP.match(stream.readline())
        if not first and not secrets:
            return
        limit = os.fstat(stream.fileno()).st_size
        if first:
            argv = first[1].decode(errors="replace").split()
            secrets = sorted({*secrets, *secret_values(argv, {}, None, path.name.split("_", 1)[0])},
                             key=len, reverse=True)
        stream.seek(0)
        while stream.tell() < limit:
            offset = stream.tell()
            line = stream.readline()
            if not line:
                break
            if _OLD_STARTUP.match(line) or _KEY_FIELD.search(line):
                text = line.rstrip(b"\r\n")
                scrubbed = b"*" * len(text) + line[len(text):]
            else:
                scrubbed = redact(line, secrets, keep_length=True)
            if scrubbed != line:
                stream.seek(offset)
                stream.write(scrubbed)
