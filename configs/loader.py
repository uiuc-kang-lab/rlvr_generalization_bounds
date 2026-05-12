"""
configs/loader.py
=================
Tiny helper that reads a per-domain config JSON, layered on top of base.json,
and exports the resolved settings as either:
  (a) a Python dict (for Python wrappers), or
  (b) ``KEY=VALUE`` shell lines (for bash wrappers via ``eval $(... --shell)``).

The loader exists so that every artifact pipeline wrapper sources hyper-
parameters from one place (the per-domain JSON) instead of hard-coding them
in launcher scripts. This guards against drift between the paper and the
artifact.

Usage (Python)::

    from configs.loader import load_config
    cfg = load_config("math")
    lr = cfg["student"]["lr_final"]   # 1e-4

Usage (bash)::

    eval "$(python -m configs.loader math --shell student.lr_final teacher.lr_final)"
    # exports STUDENT_LR_FINAL=1e-4 TEACHER_LR_FINAL=1e-5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict


HERE = Path(__file__).resolve().parent


def _deep_merge(dst: Dict[str, Any], src: Dict[str, Any]) -> Dict[str, Any]:
    """Recursive dict merge: ``src`` overrides ``dst`` at every leaf."""
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_merge(dst[k], v)
        else:
            dst[k] = v
    return dst


def load_config(domain: str) -> Dict[str, Any]:
    """Load a per-domain config, applying base.json defaults underneath."""
    domain_path = HERE / f"{domain}.json"
    if not domain_path.exists():
        raise FileNotFoundError(
            f"Unknown domain {domain!r}; expected one of "
            f"{[p.stem for p in HERE.glob('*.json') if p.stem not in ('base',)]}."
        )
    with open(domain_path, "r") as f:
        domain_cfg = json.load(f)

    base_name = domain_cfg.pop("extends", None)
    cfg: Dict[str, Any] = {}
    if base_name is not None:
        with open(HERE / base_name, "r") as f:
            cfg = json.load(f)
    _deep_merge(cfg, domain_cfg)
    cfg.pop("_comment", None)
    return cfg


def _flatten(d: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    """Flatten a nested dict to dotted keys, e.g. ``{'student': {'lr_final': 1e-4}}``
    becomes ``{'student.lr_final': 1e-4}``."""
    out: Dict[str, Any] = {}
    for k, v in d.items():
        if k.startswith("_"):
            continue
        path = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten(v, prefix=path))
        else:
            out[path] = v
    return out


def _shell_quote(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, list):
        return "(" + " ".join(_shell_quote(x) for x in value) + ")"
    s = str(value)
    if any(c.isspace() or c in "\"'$`\\" for c in s):
        return "'" + s.replace("'", "'\"'\"'") + "'"
    return s


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=["math", "code", "general", "sql"])
    parser.add_argument("--shell", nargs="*",
                        help="Emit shell-friendly KEY=VALUE assignments for "
                             "the named dotted-paths. Pass nothing to dump all.")
    parser.add_argument("--json", action="store_true",
                        help="Dump full resolved config as JSON to stdout.")
    args = parser.parse_args()

    cfg = load_config(args.domain)

    if args.json:
        json.dump(cfg, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return

    flat = _flatten(cfg)
    selected = list(flat.keys()) if not args.shell else args.shell
    for key in selected:
        if key not in flat:
            print(f"# (missing) {key}", file=sys.stderr)
            continue
        env_name = key.upper().replace(".", "_").replace("-", "_")
        print(f"{env_name}={_shell_quote(flat[key])}")


if __name__ == "__main__":
    main()
