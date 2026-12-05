"""End-to-end local Docker evaluator comparing Olympus declarative workflows.

Drives Harbor-format benchmark tasks (``task.toml`` / ``environment/Dockerfile``,
``instruction.md``, deterministic ``tests/test.sh -> /logs/verifier/reward.txt``)
against one or more Olympus workflow arms (e.g. ``pstack_bugfix`` vs.
``repo_fast_patch``, with extension hooks for ``pstack_arena``,
``pstack_hillclimb``, and ``pstack_craft``).

Strict Evaluation Independence: this module lives exclusively under
``tests/evals/benchmarks/`` and reuses existing eval primitives from
``local_docker_judge.py``, ``harbor_together.py``, and ``token_usage.py``.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
import posixpath
import re
import shlex
import shutil
import stat
import statistics
import subprocess
import tempfile
import threading
import time
import tomllib
import uuid
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from olympus.providers.auth import ExternalGatewayBinding
from olympus.providers.factory import build_provider, resolve_external_gateway_from_env
from olympus.providers.types import ProviderError
from tests.evals.benchmarks.harbor_together import (
    SessionEnvelopeView,
    build_install_script,
    build_repo_discovery_command,
    default_project_root,
    parse_session_envelope,
    stage_source_archive,
)
from tests.evals.benchmarks.local_docker_judge import (
    CmdResult,
    DockerCli,
    _write_env_file,
    task_docker_image,
)
from tests.evals.benchmarks.local_docker_judge import (
    _slug as _judge_slug,
)
from tests.evals.benchmarks.token_usage import (
    build_budget_settled_command,
    merge_token_usage,
    normalize_token_usage,
    parse_budget_settled_stdout,
    zero_token_usage,
)

log = logging.getLogger(__name__)

DEFAULT_STATE_DIR = "/tmp/olympus-eval-state"
DEFAULT_PROVIDERS_CONTAINER_PATH = "/tmp/olympus-providers.json"
DEFAULT_INSTRUCTION_CONTAINER_PATH = "/tmp/olympus-instruction.txt"
DEFAULT_HILLCLIMB_CONTAINER_PATH = "/tmp/olympus-hillclimb-config.json"
DEFAULT_ARCHIVE_CONTAINER_PATH = "/tmp/olympus-src.tar.gz"
DEFAULT_HOST_UV_CONTAINER_PATH = "/opt/olympus-host-bin/uv"
DEFAULT_HOST_PI_BIN_DIR_CONTAINER_PATH = "/opt/olympus-host-pi/bin"
DEFAULT_HOST_PI_INSTALL_DIR_CONTAINER_PATH = "/opt/olympus-host-pi/install"
DEFAULT_HOST_NODE_BIN_DIR_CONTAINER_PATH = "/opt/olympus-host-node/bin"
DEFAULT_PI_BUNDLE_CONTAINER_PATH = "/tmp/olympus-pi-bundle.tar.gz"
DEFAULT_PI_WRAPPER_CONTAINER_PATH = "/tmp/olympus-pi/bin/pi"
DEFAULT_PI_PACKAGE = "@mariozechner/pi-coding-agent"
DEFAULT_AGENT_PGID_FILE = "/tmp/olympus-agent.pgid"
DEFAULT_REWARD_PATH = "/logs/verifier/reward.txt"
DEFAULT_NETWORK_MODE = "isolated"
DEFAULT_GATEWAY_RELAY_CONTAINER_DIR = "/run/olympus-gateway"
DEFAULT_GATEWAY_RELAY_PID_FILE = "/tmp/olympus-gateway-relay.pid"
DEFAULT_STALL_CHECK_INTERVAL_SEC = 600.0
DEFAULT_STALL_IDLE_THRESHOLD_SEC = 600.0
DEFAULT_STALL_REPEAT_ERROR_THRESHOLD = 3
PURE_PI_WORKFLOW = "pure_pi"
PI_PSTACK_SKILL_WORKFLOW = "pi_pstack_skill"
BARE_PI_WORKFLOWS = frozenset({PURE_PI_WORKFLOW, PI_PSTACK_SKILL_WORKFLOW})
DEFAULT_PURE_PI_CFG_DIR = "/tmp/olympus-pure-pi-cfg"
DEFAULT_PURE_PI_EVENTS_PATH = "/tmp/olympus-pure-pi-events.jsonl"
DEFAULT_PURE_PI_SKILLS_PROMPT_PATH = "/tmp/olympus-pstack-skills.md"
PURE_PI_DEFAULT_TOOLS = "read,bash,edit,write,grep,find,ls"
PURE_PI_PSTACK_SKILL_FILES: tuple[str, ...] = (
    "explore.md",
    "bugfix.md",
    "architect.md",
    "build.md",
    "verify.md",
    "hygiene.md",
    "thermo-review.md",
)

_NODE_TRACE_MARKER = "# OLYMPUS_NODE_TRACE"
_DRIVERS_USED_MARKER = "# OLYMPUS_DRIVERS_USED"
_PI_PROVISION_MARKER = "# OLYMPUS_PI_PROVISION"
_PATCH_CAPTURE_MARKER = "# OLYMPUS_PATCH_CAPTURE"
_PURE_PI_RUN_MARKER = "# OLYMPUS_PURE_PI_RUN"
_PURE_PI_EVENTS_MARKER = "# OLYMPUS_PURE_PI_EVENTS"
_GIT_SANITIZE_MARKER = "# OLYMPUS_GIT_SANITIZE"
_GATEWAY_RELAY_MARKER = "# OLYMPUS_GATEWAY_RELAY"
_STALL_PROBE_MARKER = "# OLYMPUS_STALL_PROBE"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_GATEWAY_ENV_URL_KEYS: tuple[str, ...] = (
    "OPENAI_BASE_URL",
    "ANTHROPIC_BASE_URL",
    "OLYMPUS_BASE_URL",
    "OLYMPUS_OPENAI_BASE_URL",
    "OLYMPUS_ANTHROPIC_BASE_URL",
    "GEMINI_BASE_URL",
    "GOOGLE_GEMINI_BASE_URL",
    "OPENROUTER_BASE_URL",
    "DEEPSEEK_BASE_URL",
)
_PROXY_ENV_KEYS: tuple[str, ...] = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)
_PURE_PI_RUNNER_VERSION = "1"
_NONEXISTENT_PROJECT_PROVIDERS_PATH = Path("/nonexistent-olympus-project-providers.json")
_BARE_PI_ALLOWED_VALUE_FLAGS = frozenset(
    {"--thinking", "--tools", "-t", "--exclude-tools", "-xt"}
)
_BARE_PI_ALLOWED_BOOL_FLAGS = frozenset(
    {"--no-tools", "-nt", "--no-builtin-tools", "-nbt", "--verbose"}
)
_UNTRACKED_DIFF_MAX_FILES = 64
_TRACE_MAX_EVENTS = 80
_SLUG_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_STRICT_FLOAT_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_JSON_SECRET_RE = re.compile(
    r'(?i)("[^"\r\n]*(?:api[_-]?key|token|secret|password|authorization)[^"\r\n]*"'
    r'\s*:\s*")([^"\r\n]+)(")'
)
_BEARER_SECRET_RE = re.compile(
    r"(?i)(authorization[ \t]*[:=][ \t]*['\"]?bearer[ \t]+)([^\s'\",}]+)"
)
_KV_SECRET_RE = re.compile(
    r"(?i)(\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|secret|password)\b"
    r"[ \t]*[:=][ \t]*)(?:\"([^\"\r\n]+)\"|'([^'\r\n]+)'|([^\s'\",}]+))"
)
_PROVIDER_TOKEN_RE = re.compile(r"\b(?:sk-[a-zA-Z0-9_-]{12,}|ghp_[a-zA-Z0-9]{20,})\b")
_URL_USERINFO_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/\s:@\"']+:[^/\s@\"']+@)")
_RETRYABLE_CATEGORIES = frozenset({"infra_error", "verifier_error", "verifier_timeout"})


def _slug(value: str) -> str:
    cleaned = _SLUG_RE.sub("-", value.strip()).strip("-")
    return cleaned or "item"


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        with suppress(OSError):
            os.unlink(tmp_name)
        raise


def _collect_secrets_from_value(value: Any, *, key_hint: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(value, Mapping):
        for k, v in value.items():
            found.extend(_collect_secrets_from_value(v, key_hint=str(k)))
    elif isinstance(value, list):
        for item in value:
            found.extend(_collect_secrets_from_value(item, key_hint=key_hint))
    elif isinstance(value, str):
        text = value.strip()
        lowered = key_hint.lower()
        if text and len(text) >= 6 and any(
            marker in lowered for marker in ("key", "token", "secret", "password", "authorization")
        ):
            found.append(text)
    return found


def extract_known_secrets(
    *,
    providers_file: Path | None = None,
    extra_envs: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    secrets: list[str] = []
    if providers_file and providers_file.is_file():
        with suppress(OSError, json.JSONDecodeError):
            parsed = json.loads(providers_file.read_text(encoding="utf-8"))
            secrets.extend(_collect_secrets_from_value(parsed))
    if extra_envs:
        secrets.extend(_collect_secrets_from_value(extra_envs))
    deduped = sorted(set(secrets), key=len, reverse=True)
    return tuple(deduped)


def _replace_kv_secret(match: re.Match[str]) -> str:
    prefix = match.group(1)
    if match.group(2) is not None:
        return f'{prefix}"<REDACTED>"'
    if match.group(3) is not None:
        return f"{prefix}'<REDACTED>'"
    return f"{prefix}<REDACTED>"


def _secret_search_variants(secrets: Sequence[str]) -> list[str]:
    """Expand registered secrets into raw + JSON-escaped forms, longest-first."""
    variants: set[str] = set()
    for secret in secrets:
        if not secret:
            continue
        variants.add(secret)
        escaped_utf8 = json.dumps(secret, ensure_ascii=False)[1:-1]
        escaped_ascii = json.dumps(secret, ensure_ascii=True)[1:-1]
        if escaped_utf8:
            variants.add(escaped_utf8)
        if escaped_ascii:
            variants.add(escaped_ascii)
    return sorted(variants, key=len, reverse=True)


def _redact_text(text: str, secrets: Sequence[str] = ()) -> str:
    redacted = text
    variants = _secret_search_variants(secrets)
    if variants:
        pattern = re.compile(
            "<REDACTED>|" + "|".join(re.escape(v) for v in variants)
        )
        redacted = pattern.sub("<REDACTED>", redacted)
    redacted = _URL_USERINFO_RE.sub(r"\1<REDACTED>@", redacted)
    redacted = _JSON_SECRET_RE.sub(r"\1<REDACTED>\3", redacted)
    redacted = _BEARER_SECRET_RE.sub(r"\1<REDACTED>", redacted)
    redacted = _KV_SECRET_RE.sub(_replace_kv_secret, redacted)
    redacted = _PROVIDER_TOKEN_RE.sub("<REDACTED>", redacted)
    return redacted


_SENSITIVE_KEY_RE = re.compile(
    r"(?i)(?:api[_-]?key|secret|password|authorization|"
    r"(?:access|auth|refresh|api|bearer|id)[_-]?token|^token$)"
)


def _redact_structure(value: Any, secrets: Sequence[str] = ()) -> Any:
    if isinstance(value, str):
        return _redact_text(value, secrets)
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if isinstance(v, str) and _SENSITIVE_KEY_RE.search(key_str):
                out[key_str] = "<REDACTED>"
            else:
                out[key_str] = _redact_structure(v, secrets)
        return out
    if isinstance(value, list):
        return [_redact_structure(item, secrets) for item in value]
    if isinstance(value, tuple):
        return [_redact_structure(item, secrets) for item in value]
    return value


def _contains_credentials(text: str, secrets: Sequence[str] = ()) -> bool:
    for variant in _secret_search_variants(secrets):
        if variant in text:
            return True
    return bool(
        _JSON_SECRET_RE.search(text)
        or _BEARER_SECRET_RE.search(text)
        or _KV_SECRET_RE.search(text)
        or _PROVIDER_TOKEN_RE.search(text)
        or _URL_USERINFO_RE.search(text)
    )


def _tail(text: str, *, max_lines: int = 25, max_chars: int = 1600) -> str:
    lines = [line for line in text.splitlines() if line.strip()]
    snippet = "\n".join(lines[-max_lines:])
    if len(snippet) > max_chars:
        start = len(snippet) - max_chars
        sentinel = "<REDACTED>"
        overlap = snippet.rfind(sentinel, 0, start + len(sentinel) - 1)
        if overlap != -1 and overlap < start < overlap + len(sentinel):
            start = overlap + len(sentinel)
        snippet = snippet[start:]
    return snippet


def _patch_stats(patch_text: str) -> tuple[int, list[str]]:
    files: list[str] = []
    changed_lines = 0
    for line in patch_text.splitlines():
        if line.startswith("diff --git "):
            parts = line.split()
            if len(parts) >= 4:
                path = parts[3]
                if path.startswith("b/"):
                    path = path[2:]
                if path not in files:
                    files.append(path)
        elif (line.startswith("+") and not line.startswith("+++")) or (
            line.startswith("-") and not line.startswith("---")
        ):
            changed_lines += 1
    return changed_lines, files


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _environment_context_digest(env_dir: Path) -> str:
    """Hash a task's Docker build context (Dockerfile + sibling context files)."""
    if not env_dir.is_dir():
        return ""
    digest = hashlib.sha256()
    entries = sorted(env_dir.rglob("*"), key=lambda p: p.relative_to(env_dir).as_posix())
    for entry in entries:
        rel = entry.relative_to(env_dir).as_posix()
        if entry.is_symlink():
            target = os.readlink(entry)
            digest.update(f"L\0{rel}\0{target}\0".encode())
        elif entry.is_file():
            mode_octal = f"{stat.S_IMODE(entry.stat().st_mode):04o}"
            digest.update(f"F\0{rel}\0{mode_octal}\0{_file_sha256(entry)}\0".encode())
        elif entry.is_dir():
            mode_octal = f"{stat.S_IMODE(entry.stat().st_mode):04o}"
            digest.update(f"D\0{rel}\0{mode_octal}\0".encode())
    return digest.hexdigest()


def _source_tree_digest(source_root: Path) -> str:
    root = source_root.resolve()
    digest = hashlib.sha256()
    for rel in ("pyproject.toml", "README.md"):
        candidate = root / rel
        if candidate.is_file():
            digest.update(rel.encode("utf-8"))
            digest.update(_file_sha256(candidate).encode("utf-8"))
    pkg_dir = root / "src" / "olympus"
    if pkg_dir.is_dir():
        for file_path in sorted(p for p in pkg_dir.rglob("*") if p.is_file()):
            parts = file_path.relative_to(root).parts
            if any(part in {"__pycache__", ".git"} for part in parts):
                continue
            if file_path.suffix in {".pyc", ".pyo"}:
                continue
            digest.update("/".join(parts).encode("utf-8"))
            digest.update(_file_sha256(file_path).encode("utf-8"))
    return digest.hexdigest()


def _providers_config_digest(providers_file: Path | None) -> str:
    if not providers_file or not providers_file.is_file():
        return ""
    try:
        parsed = json.loads(providers_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return _file_sha256(providers_file)
    sanitized = _redact_structure(parsed)
    encoded = json.dumps(sanitized, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _hillclimb_content_digest(task: DockerBenchmarkTask, arm: WorkflowArmSpec) -> str:
    raw = arm.hillclimb_config
    if raw:
        if _is_inline_json_object(raw):
            canonical = json.dumps(json.loads(raw), sort_keys=True, ensure_ascii=True)
            return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        candidate = Path(raw).expanduser()
        with suppress(OSError):
            if candidate.is_file():
                return _file_sha256(candidate)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()
    if "hillclimb" in arm.workflow and task.hillclimb_config_path is not None:
        return _file_sha256(task.hillclimb_config_path)
    return ""


def _uv_python_dir_has_313(py_dir: Path) -> bool:
    if not py_dir.is_dir():
        return False
    for child in py_dir.iterdir():
        if child.name.startswith("cpython-3.13"):
            with suppress(OSError):
                if (child / "bin" / "python3").exists() or (child / "bin" / "python3.13").exists():
                    return True
    return False


def _parse_role_drivers_env(extra_envs: Mapping[str, str] | None) -> dict[str, str]:
    if not extra_envs:
        return {}
    raw = str(extra_envs.get("OLYMPUS_ROLE_DRIVERS") or "").strip()
    if not raw:
        return {}
    with suppress(json.JSONDecodeError, TypeError, ValueError):
        parsed = json.loads(raw)
        if isinstance(parsed, Mapping):
            normalized: dict[str, str] = {}
            for k, v in parsed.items():
                if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                    normalized[k.strip().lower()] = v.strip()
            return normalized
    return {}


def _arm_driver_specs(
    arm: WorkflowArmSpec,
    extra_envs: Mapping[str, str] | None = None,
) -> tuple[str, str, str, list[str]]:
    """Return effective (stage, worker, reviewer, role_driver_specs) matching runtime precedence."""
    env_map = extra_envs or {}
    stage = (arm.stage_driver or env_map.get("OLYMPUS_STAGE_DRIVER") or "auto").strip()
    worker = (arm.worker_driver or env_map.get("OLYMPUS_WORKER_DRIVER") or "auto").strip()
    reviewer = (arm.reviewer_driver or env_map.get("OLYMPUS_REVIEWER_DRIVER") or "auto").strip()
    extras = arm.extra_cli_args
    for idx, token in enumerate(extras):
        flag, eq, val = token.partition("=")
        if not eq and idx + 1 < len(extras):
            val = extras[idx + 1]
        if flag == "--stage-driver" and (eq or idx + 1 < len(extras)):
            stage = val.strip()
        elif flag == "--worker-driver" and (eq or idx + 1 < len(extras)):
            worker = val.strip()
        elif flag == "--reviewer-driver" and (eq or idx + 1 < len(extras)):
            reviewer = val.strip()
    role_specs = list(_parse_role_drivers_env(extra_envs).values())
    return stage, worker, reviewer, role_specs


def _arm_uses_opencode(
    arm: WorkflowArmSpec,
    extra_envs: Mapping[str, str] | None = None,
) -> bool:
    if arm.is_bare_pi:
        return False
    stage, worker, reviewer, role_specs = _arm_driver_specs(arm, extra_envs)
    for spec in (stage, worker, reviewer, *role_specs):
        name = spec.lower().partition("@")[0].strip()
        if name in ("", "auto", "opencode"):
            return True
    return False


def _arm_requires_pi(
    arm: WorkflowArmSpec,
    extra_envs: Mapping[str, str] | None = None,
) -> bool:
    """Return True when any role explicitly requests the ``pi`` driver."""
    if arm.is_bare_pi:
        return True
    stage, worker, reviewer, role_specs = _arm_driver_specs(arm, extra_envs)
    for spec in (stage, worker, reviewer, *role_specs):
        if spec.lower().partition("@")[0].strip() == "pi":
            return True
    return False


def _arm_needs_pi(
    arm: WorkflowArmSpec,
    extra_envs: Mapping[str, str] | None = None,
) -> bool:
    """Return True whenever any arm role resolves to ``pi`` or ``auto``."""
    if arm.is_bare_pi:
        return True
    stage, worker, reviewer, role_specs = _arm_driver_specs(arm, extra_envs)
    for spec in (stage, worker, reviewer, *role_specs):
        name = spec.lower().partition("@")[0].strip()
        if name in ("", "auto", "pi"):
            return True
    return False


def _dir_exposes_pi_secrets(directory: Path) -> bool:
    """Reject mounting directories that contain or enclose Pi credentials/sessions."""
    resolved = directory.expanduser().resolve()
    home = Path.home().resolve()
    if resolved == home or resolved == Path("/"):
        return True
    pi_agent_root = (home / ".pi" / "agent").resolve()
    with suppress(ValueError):
        pi_agent_root.relative_to(resolved)
        return True
    # Bounded depth walk (skipping node_modules/.git) catches nested agent/auth.json & sessions/.
    queue: list[tuple[Path, int]] = [(resolved, 0)]
    while queue:
        cur, depth = queue.pop(0)
        with suppress(OSError):
            for entry in cur.iterdir():
                name = entry.name
                if name in ("auth.json", "sessions"):
                    return True
                if (
                    depth < 3
                    and entry.is_dir()
                    and not entry.is_symlink()
                    and name not in ("node_modules", ".git")
                ):
                    queue.append((entry, depth + 1))
    return False


@dataclass(frozen=True)
class HostPiLayout:
    """Validated read-only host Pi + Node layout safe to bind-mount into Docker."""

    pi_bin_dir: Path
    pi_exec_name: str
    node_bin_dir: Path
    pi_install_dir: Path | None = None


def discover_host_pi_layout(
    *,
    pi_bin: Path | None = None,
    node_bin: Path | None = None,
) -> HostPiLayout | None:
    """Discover a host Pi launcher and Node bin dir without exposing ``~/.pi/agent`` secrets."""
    candidate_pi: Path | None = None
    if pi_bin is not None:
        expanded = pi_bin.expanduser()
        if expanded.is_file():
            candidate_pi = expanded.resolve()
    else:
        found = shutil.which("pi")
        if found:
            resolved = Path(found).expanduser().resolve()
            if resolved.is_file():
                candidate_pi = resolved
        if candidate_pi is None:
            managed = Path.home() / ".pi" / "agent" / "bin" / "pi"
            if managed.is_file():
                candidate_pi = managed.resolve()
    if candidate_pi is None:
        return None

    pi_bin_dir = candidate_pi.parent.resolve()
    if _dir_exposes_pi_secrets(pi_bin_dir):
        return None
    pi_agent_dir = pi_bin_dir.parent
    install_dir: Path | None = None
    if (pi_agent_dir / "install" / "current-version").is_file():
        candidate_install = (pi_agent_dir / "install").resolve()
        if not _dir_exposes_pi_secrets(candidate_install):
            install_dir = candidate_install

    candidate_node: Path | None = None
    if node_bin is not None:
        expanded_node = node_bin.expanduser()
        if expanded_node.is_file():
            candidate_node = expanded_node.resolve()
    else:
        pi_node = Path.home() / ".local" / "share" / "pi-node" / "current" / "bin" / "node"
        if pi_node.is_file():
            candidate_node = pi_node.resolve()
        else:
            found_node = shutil.which("node")
            if found_node:
                resolved_node = Path(found_node).expanduser().resolve()
                if resolved_node.is_file():
                    candidate_node = resolved_node
    if candidate_node is None:
        return None
    node_bin_dir = candidate_node.parent.resolve()
    if _dir_exposes_pi_secrets(node_bin_dir):
        return None

    return HostPiLayout(
        pi_bin_dir=pi_bin_dir,
        pi_exec_name=candidate_pi.name,
        node_bin_dir=node_bin_dir,
        pi_install_dir=install_dir,
    )


def _task_content_digest(task: DockerBenchmarkTask) -> str:
    digest = hashlib.sha256()
    for rel in ("task.toml", "instruction.md", "hillclimb_config.json"):
        candidate = task.task_dir / rel
        if candidate.is_file():
            digest.update(rel.encode("utf-8"))
            digest.update(_file_sha256(candidate).encode("utf-8"))
    tests_dir = task.task_dir / "tests"
    if tests_dir.is_dir():
        for file_path in sorted(p for p in tests_dir.rglob("*") if p.is_file()):
            rel_name = file_path.relative_to(task.task_dir).as_posix()
            digest.update(rel_name.encode("utf-8"))
            digest.update(_file_sha256(file_path).encode("utf-8"))
    return digest.hexdigest()


def _resolve_default_model_from_providers(
    providers_file: Path | None,
    provider_id: str | None,
) -> str | None:
    if not providers_file or not providers_file.is_file():
        return None
    with suppress(OSError, json.JSONDecodeError):
        payload = json.loads(providers_file.read_text(encoding="utf-8"))
        entries = payload.get("providers") if isinstance(payload, Mapping) else None
        if not isinstance(entries, list):
            return None
        fallback: str | None = None
        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            model = entry.get("default_model")
            if not isinstance(model, str) or not model.strip():
                continue
            eid = str(entry.get("id") or "")
            aliases = [str(a) for a in entry.get("aliases") or []]
            if provider_id and (provider_id == eid or provider_id in aliases):
                return model.strip()
            if entry.get("default") or fallback is None:
                fallback = model.strip()
        return fallback
    return None


@dataclass(frozen=True)
class ModelPricing:
    """Per-million-token pricing table for cost estimation."""

    input_per_1m: float = 0.0
    output_per_1m: float = 0.0
    cached_input_per_1m: float = 0.0
    cache_write_per_1m: float = 0.0
    currency: str = "CNY"

    def estimate(self, usage: Mapping[str, Any] | None) -> float | None:
        if not usage:
            return None
        if (
            self.input_per_1m == 0.0
            and self.output_per_1m == 0.0
            and self.cached_input_per_1m == 0.0
            and self.cache_write_per_1m == 0.0
        ):
            return None
        cost = (
            (int(usage.get("input_tokens") or 0) / 1_000_000.0) * self.input_per_1m
            + (int(usage.get("output_tokens") or 0) / 1_000_000.0) * self.output_per_1m
            + (int(usage.get("cache_read_tokens") or 0) / 1_000_000.0) * self.cached_input_per_1m
            + (int(usage.get("cache_write_tokens") or 0) / 1_000_000.0) * self.cache_write_per_1m
        )
        return round(cost, 6)


def validate_agent_timeout(value: Any, *, name: str = "agent_timeout") -> float:
    """Validate an agent timeout in seconds (``0`` means unlimited wall-clock time)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number >= 0 (0 means unlimited), got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0:
        raise ValueError(f"{name} must be a finite number >= 0 (0 means unlimited), got {value!r}")
    return 0.0 if numeric == 0 else numeric


def effective_subprocess_timeout(agent_timeout: float | None) -> float | None:
    """Convert an agent timeout (``0`` or ``None`` = unlimited) for ``subprocess.run``."""
    if agent_timeout is None:
        return None
    normalized = validate_agent_timeout(agent_timeout)
    return None if normalized == 0.0 else normalized


def format_agent_timeout(agent_timeout: float | None) -> str:
    """Human-readable representation for scorecards and summaries."""
    if agent_timeout is None:
        return "per-task"
    normalized = validate_agent_timeout(agent_timeout)
    if normalized == 0.0:
        return "unlimited (0)"
    return f"{normalized:g}s"


def _parse_agent_timeout_arg(raw: str) -> float:
    try:
        parsed = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid agent timeout {raw!r}: expected float >= 0"
        ) from exc
    try:
        return validate_agent_timeout(parsed, name="--agent-timeout")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def validate_stall_check_interval(
    value: Any, *, name: str = "stall_check_interval_sec"
) -> float:
    """Validate stall check interval in seconds (``0`` disables stall detection)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number >= 0 (0 disables), got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0:
        raise ValueError(f"{name} must be a finite number >= 0 (0 disables), got {value!r}")
    return 0.0 if numeric == 0 else numeric


def validate_stall_idle_threshold(
    value: Any, *, name: str = "stall_idle_threshold_sec"
) -> float:
    """Validate the silent/idle threshold in seconds (must be > 0)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0:
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}")
    return numeric


def validate_stall_repeat_error_threshold(
    value: Any, *, name: str = "stall_repeat_error_threshold"
) -> int:
    """Validate repeated-error check threshold (``0`` disables repeated-error check)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be an integer >= 0 (0 disables), got {value!r}")
    return value


def validate_gateway_port(value: Any, *, name: str = "gateway_port") -> int:
    """Validate a local TCP gateway port number (1..65535)."""
    if isinstance(value, bool) or not isinstance(value, int) or not (1 <= value <= 65535):
        raise ValueError(f"{name} must be an integer in 1..65535, got {value!r}")
    return value


def _parse_stall_check_interval_arg(raw: str) -> float:
    try:
        parsed = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid stall check interval {raw!r}: expected float >= 0"
        ) from exc
    try:
        return validate_stall_check_interval(parsed, name="--stall-check-interval")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _parse_stall_idle_threshold_arg(raw: str) -> float:
    try:
        parsed = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid stall idle threshold {raw!r}: expected float > 0"
        ) from exc
    try:
        return validate_stall_idle_threshold(parsed, name="--stall-idle-threshold")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _parse_stall_repeat_error_threshold_arg(raw: str) -> int:
    try:
        parsed = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid stall repeat error threshold {raw!r}: expected int >= 0"
        ) from exc
    try:
        return validate_stall_repeat_error_threshold(
            parsed, name="--stall-repeat-error-threshold"
        )
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _parse_gateway_port_arg(raw: str) -> int:
    try:
        parsed = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid gateway port {raw!r}: expected int in 1..65535"
        ) from exc
    try:
        return validate_gateway_port(parsed, name="--gateway-port")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def is_isolated_network(network: str | None) -> bool:
    """Return True when the trial uses air-gapped ``--network none`` + local gateway relay."""
    return (network or "").strip().lower() == "isolated"


def resolve_docker_network_arg(network: str | None) -> str | None:
    """Map eval network mode onto the concrete ``docker run --network`` value."""
    normalized = (network or "").strip()
    if not normalized:
        return None
    if normalized.lower() == "isolated":
        return "none"
    return normalized


@dataclass(frozen=True, order=True)
class LocalGatewayTarget:
    """Allowlisted host loopback TCP endpoint exposed to an isolated container via UDS."""

    host: str
    port: int

    def __post_init__(self) -> None:
        normalized_host = self.host.strip().lower()
        if normalized_host not in _LOOPBACK_HOSTS:
            raise ValueError(
                f"LocalGatewayTarget host must be loopback, got {self.host!r}"
            )
        object.__setattr__(self, "host", normalized_host)
        object.__setattr__(self, "port", validate_gateway_port(self.port, name="port"))


def _collect_url_strings(value: Any, out: list[str]) -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if isinstance(item, str) and str(key) in ("base_url", "baseUrl", "url"):
                cleaned = item.strip()
                if cleaned:
                    out.append(cleaned)
            elif isinstance(item, (Mapping, list, tuple)):
                _collect_url_strings(item, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_url_strings(item, out)


def discover_local_gateway_targets(
    *,
    providers_file: Path | None = None,
    arm_base_url: str | None = None,
    pure_pi_models_json: str | None = None,
    container_envs: Mapping[str, str] | None = None,
    explicit_ports: Sequence[int] = (),
) -> tuple[tuple[LocalGatewayTarget, ...], tuple[str, ...]]:
    """Discover allowlisted host loopback LLM gateway ports and any remote LLM endpoints."""
    raw_urls: list[str] = []
    if providers_file is not None and providers_file.is_file():
        with suppress(OSError, json.JSONDecodeError):
            _collect_url_strings(
                json.loads(providers_file.read_text(encoding="utf-8")), raw_urls
            )
    if arm_base_url and arm_base_url.strip():
        raw_urls.append(arm_base_url.strip())
    if pure_pi_models_json and pure_pi_models_json.strip():
        with suppress(json.JSONDecodeError):
            _collect_url_strings(json.loads(pure_pi_models_json), raw_urls)
    if container_envs:
        for key in _GATEWAY_ENV_URL_KEYS:
            raw_val = (container_envs.get(key) or "").strip()
            if raw_val:
                raw_urls.append(raw_val)

    targets: set[LocalGatewayTarget] = set()
    remote_endpoints: set[str] = set()
    for port in explicit_ports:
        targets.add(LocalGatewayTarget("localhost", validate_gateway_port(port)))

    for raw_url in raw_urls:
        try:
            parsed = urlsplit(raw_url)
        except ValueError:
            continue
        scheme = parsed.scheme.lower()
        if scheme not in ("http", "https"):
            continue
        hostname = (parsed.hostname or "").strip().lower()
        if not hostname:
            continue
        try:
            parsed_port: int | None = parsed.port
        except ValueError:
            continue
        resolved_port = (
            parsed_port if parsed_port is not None else (443 if scheme == "https" else 80)
        )
        if hostname in _LOOPBACK_HOSTS:
            targets.add(LocalGatewayTarget(hostname, resolved_port))
        else:
            remote_endpoints.add(f"{scheme}://{hostname}:{resolved_port}")

    return tuple(sorted(targets)), tuple(sorted(remote_endpoints))


def _resolve_loopback_candidates(hosts: Sequence[str]) -> tuple[str, ...]:
    ordered: list[str] = []
    for host in hosts:
        norm = host.strip().lower()
        expanded = ("127.0.0.1", "::1") if norm == "localhost" else (norm,)
        for cand in expanded:
            if cand not in ordered:
                ordered.append(cand)
    return tuple(ordered)


class LocalGatewayRelay:
    """Host-side Unix domain socket relay forwarding strictly to allowlisted loopback ports."""

    def __init__(self, targets: Sequence[LocalGatewayTarget]) -> None:
        self.targets: tuple[LocalGatewayTarget, ...] = tuple(sorted(set(targets)))
        by_port: dict[int, list[str]] = {}
        for target in self.targets:
            by_port.setdefault(target.port, []).append(target.host)
        self._port_hosts: dict[int, tuple[str, ...]] = {
            port: _resolve_loopback_candidates(hosts) for port, hosts in sorted(by_port.items())
        }
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._servers: list[asyncio.AbstractServer] = []
        self._client_tasks: set[asyncio.Task[Any]] = set()

    @property
    def socket_dir(self) -> Path:
        if self._temp_dir is None:
            raise RuntimeError("LocalGatewayRelay has not been started")
        return Path(self._temp_dir.name)

    def socket_path_for(self, port: int) -> Path:
        return self.socket_dir / f"gw-{port}.sock"

    @staticmethod
    async def _pump(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while True:
                chunk = await reader.read(65536)
                if not chunk:
                    break
                writer.write(chunk)
                await writer.drain()
        except (OSError, asyncio.CancelledError):
            pass
        finally:
            if writer.can_write_eof():
                with suppress(OSError):
                    writer.write_eof()

    async def _open_upstream(
        self, hosts: Sequence[str], port: int
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        last_exc: OSError | None = None
        for host in hosts:
            try:
                return await asyncio.open_connection(host, port)
            except OSError as exc:
                last_exc = exc
        raise last_exc or OSError(f"failed to connect to loopback gateway port {port}")

    async def _handle_client(
        self,
        hosts: tuple[str, ...],
        port: int,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        upstream_writer: asyncio.StreamWriter | None = None
        try:
            upstream_reader, upstream_writer = await self._open_upstream(hosts, port)
            await asyncio.gather(
                self._pump(reader, upstream_writer),
                self._pump(upstream_reader, writer),
                return_exceptions=True,
            )
        except (OSError, asyncio.CancelledError):
            pass
        finally:
            if upstream_writer is not None:
                upstream_writer.close()
                with suppress(OSError, asyncio.CancelledError):
                    await upstream_writer.wait_closed()
            writer.close()
            with suppress(OSError, asyncio.CancelledError):
                await writer.wait_closed()

    async def start(self) -> Path:
        if self._temp_dir is not None:
            return self.socket_dir
        temp_dir = tempfile.TemporaryDirectory(prefix="olympus-gw-")
        os.chmod(temp_dir.name, 0o755)
        self._temp_dir = temp_dir
        try:
            for port, hosts in self._port_hosts.items():
                sock_path = self.socket_path_for(port)

                def _make_handler(
                    h: tuple[str, ...],
                    p: int,
                ) -> Callable[[asyncio.StreamReader, asyncio.StreamWriter], None]:
                    def _on_connect(
                        r: asyncio.StreamReader, w: asyncio.StreamWriter
                    ) -> None:
                        task = asyncio.create_task(self._handle_client(h, p, r, w))
                        self._client_tasks.add(task)
                        task.add_done_callback(self._client_tasks.discard)

                    return _on_connect

                server = await asyncio.start_unix_server(
                    _make_handler(hosts, port), path=str(sock_path)
                )
                os.chmod(sock_path, 0o666)
                self._servers.append(server)
        except BaseException:
            await self.stop()
            raise
        return self.socket_dir

    async def stop(self) -> None:
        servers = list(self._servers)
        self._servers.clear()
        for server in servers:
            server.close()
        for server in servers:
            with suppress(OSError, asyncio.CancelledError):
                await server.wait_closed()
        tasks = list(self._client_tasks)
        self._client_tasks.clear()
        for task in tasks:
            task.cancel()
        if tasks:
            with suppress(BaseException):
                await asyncio.gather(*tasks, return_exceptions=True)
        temp_dir = self._temp_dir
        self._temp_dir = None
        if temp_dir is not None:
            with suppress(OSError):
                temp_dir.cleanup()

    async def __aenter__(self) -> LocalGatewayRelay:
        await self.start()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.stop()


def build_gateway_relay_command(
    targets: Sequence[LocalGatewayTarget],
    *,
    socket_dir: str = DEFAULT_GATEWAY_RELAY_CONTAINER_DIR,
    node_bin_dir: str = DEFAULT_HOST_NODE_BIN_DIR_CONTAINER_PATH,
    ready_file: str = "/tmp/olympus-gateway-relay.ready",
    log_file: str = "/tmp/olympus-gateway-relay.log",
    pid_file: str = DEFAULT_GATEWAY_RELAY_PID_FILE,
) -> str:
    """Build an in-container detached loopback TCP->UDS bridge for allowlisted gateway ports."""
    ports = sorted({target.port for target in targets})
    ports_csv = ",".join(str(port) for port in ports)
    q_sock_dir = shlex.quote(socket_dir)
    q_node_dir = shlex.quote(node_bin_dir)
    q_ready = shlex.quote(ready_file)
    q_log = shlex.quote(log_file)
    q_pid = shlex.quote(pid_file)
    py_relay = "\n".join(
        [
            "import os, socket, sys, threading",
            "sock_dir, ready_file, ports_csv = sys.argv[1], sys.argv[2], sys.argv[3]",
            "ports = [int(p) for p in ports_csv.split(',') if p]",
            "def _pipe(src, dst):",
            "    try:",
            "        while True:",
            "            data = src.recv(65536)",
            "            if not data:",
            "                break",
            "            dst.sendall(data)",
            "    except OSError:",
            "        pass",
            "    finally:",
            "        try:",
            "            dst.shutdown(socket.SHUT_WR)",
            "        except OSError:",
            "            pass",
            "        try:",
            "            src.close()",
            "        except OSError:",
            "            pass",
            "def _accept_loop(srv, uds_path):",
            "    while True:",
            "        try:",
            "            client, _ = srv.accept()",
            "        except OSError:",
            "            break",
            "        try:",
            "            uds = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)",
            "            uds.connect(uds_path)",
            "        except OSError:",
            "            client.close()",
            "            continue",
            "        threading.Thread(target=_pipe, args=(client, uds), daemon=True).start()",
            "        threading.Thread(target=_pipe, args=(uds, client), daemon=True).start()",
            "listeners = []",
            "for port in ports:",
            "    uds_path = os.path.join(sock_dir, f'gw-{port}.sock')",
            "    srv4 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)",
            "    srv4.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)",
            "    srv4.bind(('127.0.0.1', port))",
            "    srv4.listen(128)",
            "    listeners.append((srv4, uds_path))",
            "    try:",
            "        srv6 = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)",
            "        srv6.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)",
            "        if hasattr(socket, 'IPV6_V6ONLY'):",
            "            srv6.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)",
            "        srv6.bind(('::1', port))",
            "        srv6.listen(128)",
            "        listeners.append((srv6, uds_path))",
            "    except OSError:",
            "        pass",
            "for srv, uds_path in listeners:",
            "    threading.Thread(target=_accept_loop, args=(srv, uds_path), daemon=True).start()",
            "with open(ready_file, 'w', encoding='utf-8') as fh:",
            "    fh.write('READY\\n')",
            "threading.Event().wait()",
        ]
    )
    js_relay = "\n".join(
        [
            "const fs = require('fs');",
            "const net = require('net');",
            "const path = require('path');",
            "const [sockDir, readyFile, portsCsv] = process.argv.slice(2);",
            "const ports = portsCsv.split(',').filter(Boolean).map(Number);",
            "let pending = ports.length;",
            "for (const port of ports) {",
            "  const udsPath = path.join(sockDir, `gw-${port}.sock`);",
            "  const makeSrv = () => net.createServer((client) => {",
            "    const uds = net.createConnection(udsPath);",
            "    client.pipe(uds);",
            "    uds.pipe(client);",
            "    client.on('error', () => uds.destroy());",
            "    uds.on('error', () => client.destroy());",
            "  });",
            "  const s4 = makeSrv();",
            "  s4.listen(port, '127.0.0.1', () => {",
            "    pending -= 1;",
            "    if (pending === 0) fs.writeFileSync(readyFile, 'READY\\n');",
            "  });",
            "  try {",
            "    const s6 = makeSrv();",
            "    s6.on('error', () => {});",
            "    s6.listen(port, '::1');",
            "  } catch (_) {}",
            "}",
        ]
    )
    return "\n".join(
        [
            _GATEWAY_RELAY_MARKER,
            "set -eu",
            f"rm -f {q_ready} {q_log}",
            "RELAY_PY=''",
            "for _cand in python3 python /opt/olympus/venv/bin/python "
            "/tmp/olympus-venv/bin/python; do",
            '  if command -v "$_cand" >/dev/null 2>&1 || [ -x "$_cand" ]; then',
            '    RELAY_PY="$_cand"; break',
            "  fi",
            "done",
            "RELAY_NODE=''",
            'if [ -z "$RELAY_PY" ]; then',
            f'  for _cand in node {q_node_dir}/node; do',
            '    if command -v "$_cand" >/dev/null 2>&1 || [ -x "$_cand" ]; then',
            '      RELAY_NODE="$_cand"; break',
            "    fi",
            "  done",
            "fi",
            'if [ -n "$RELAY_PY" ]; then',
            "  cat <<'OLYMPUS_GW_PY_EOF' > /tmp/olympus-gateway-relay.py",
            py_relay,
            "OLYMPUS_GW_PY_EOF",
            '  if command -v setsid >/dev/null 2>&1; then',
            f'    setsid "$RELAY_PY" /tmp/olympus-gateway-relay.py '
            f"{q_sock_dir} {q_ready} {shlex.quote(ports_csv)} "
            f"</dev/null >/dev/null 2>{q_log} &",
            "  else",
            f'    nohup "$RELAY_PY" /tmp/olympus-gateway-relay.py '
            f"{q_sock_dir} {q_ready} {shlex.quote(ports_csv)} "
            f"</dev/null >/dev/null 2>{q_log} &",
            "  fi",
            'elif [ -n "$RELAY_NODE" ]; then',
            "  cat <<'OLYMPUS_GW_JS_EOF' > /tmp/olympus-gateway-relay.js",
            js_relay,
            "OLYMPUS_GW_JS_EOF",
            '  if command -v setsid >/dev/null 2>&1; then',
            f'    setsid "$RELAY_NODE" /tmp/olympus-gateway-relay.js '
            f"{q_sock_dir} {q_ready} {shlex.quote(ports_csv)} "
            f"</dev/null >/dev/null 2>{q_log} &",
            "  else",
            f'    nohup "$RELAY_NODE" /tmp/olympus-gateway-relay.js '
            f"{q_sock_dir} {q_ready} {shlex.quote(ports_csv)} "
            f"</dev/null >/dev/null 2>{q_log} &",
            "  fi",
            "else",
            '  echo "no python or node runtime found for local gateway relay" >&2',
            "  exit 1",
            "fi",
            "RELAY_PID=$!",
            f'printf "%s\\n" "$RELAY_PID" > {q_pid}',
            "i=0",
            'while [ "$i" -lt 100 ]; do',
            f'  if [ -f {q_ready} ]; then',
            "    echo OLYMPUS_GATEWAY_RELAY_READY",
            "    exit 0",
            "  fi",
            '  if ! kill -0 "$RELAY_PID" 2>/dev/null; then',
            f'    cat {q_log} >&2 || true',
            "    exit 1",
            "  fi",
            "  sleep 0.1",
            "  i=$((i + 1))",
            "done",
            f'cat {q_log} >&2 || true',
            'echo "local gateway relay timed out waiting for readiness" >&2',
            "exit 1",
        ]
    )


def build_git_sanitize_command(expected_base_sha: str) -> str:
    """Strip future git history, refs, tags, remotes, reflogs, and unreachable objects.

    Replaces ``.git`` via a local ``--depth=1 --no-tags`` fetch of ``HEAD`` so the exact
    ``base_commit`` SHA and working tree remain intact while making any future commit
    object unreachable and physically absent from ``.git``.
    """
    q_expected = shlex.quote(expected_base_sha.strip())
    return "\n".join(
        [
            _GIT_SANITIZE_MARKER,
            "set -eu",
            f"EXPECTED={q_expected}",
            'BASE=$(git -c safe.directory="$PWD" rev-parse --verify HEAD^{commit})',
            'if [ "$BASE" != "$EXPECTED" ]; then',
            '  echo "base HEAD mismatch: expected $EXPECTED got $BASE" >&2',
            "  exit 1",
            "fi",
            'GIT_DIR=$(git -c safe.directory="$PWD" rev-parse --git-dir)',
            'if [ ! -d "$GIT_DIR" ]; then',
            '  echo "unsupported non-directory git dir: $GIT_DIR" >&2',
            "  exit 1",
            "fi",
            'TMPGIT=$(mktemp -d "${GIT_DIR}.olympus-clean.XXXXXX")',
            'trap \'rm -rf "$TMPGIT"\' EXIT',
            'git -C "$TMPGIT" init -q --bare',
            'git -c safe.directory="$PWD" update-ref refs/heads/__olympus_base_export "$BASE"',
            "PY=$(command -v python3 || command -v python || true)",
            'if [ -n "$PY" ]; then',
            '  FILE_URL=$("$PY" -c \'import os, urllib.parse; '
            'print("file://" + urllib.parse.quote(os.getcwd(), safe="/"))\')',
            "else",
            '  FILE_URL="file://$PWD"',
            "fi",
            'if ! git -C "$TMPGIT" -c safe.directory=\'*\''
            ' fetch -q --depth=1 --no-tags "$FILE_URL"'
            ' refs/heads/__olympus_base_export:refs/heads/__olympus_tmp 2>/dev/null; then',
            '  SRC_COUNT=$(git -c safe.directory="$PWD" rev-list --all --count)',
            '  if [ "$SRC_COUNT" = "1" ]; then',
            '    git -C "$TMPGIT" -c safe.directory=\'*\''
            ' fetch -q --no-tags "$FILE_URL"'
            ' refs/heads/__olympus_base_export:refs/heads/__olympus_tmp',
            "  else",
            '    echo "shallow fetch failed during git anti-leakage sanitization" >&2',
            "    exit 1",
            "  fi",
            "fi",
            'rm -rf "$GIT_DIR"',
            'mv "$TMPGIT" "$GIT_DIR"',
            "trap - EXIT",
            'git -c safe.directory="$PWD" config --bool core.bare false',
            'git -c safe.directory="$PWD" update-ref --no-deref HEAD "$BASE"',
            'git -c safe.directory="$PWD" update-ref -d '
            "refs/heads/__olympus_tmp 2>/dev/null || true",
            'rm -rf "$GIT_DIR/logs" "$GIT_DIR/FETCH_HEAD" "$GIT_DIR/ORIG_HEAD"'
            ' "$GIT_DIR/MERGE_HEAD" "$GIT_DIR/CHERRY_PICK_HEAD" "$GIT_DIR/REVERT_HEAD"'
            ' "$GIT_DIR"/BISECT_*',
            'git -c safe.directory="$PWD" reset --mixed -q "$BASE"',
            'NEW_HEAD=$(git -c safe.directory="$PWD" rev-parse --verify HEAD^{commit})',
            'REMOTE_COUNT=$(git -c safe.directory="$PWD" remote | wc -l | tr -d " ")',
            'REF_COUNT=$(git -c safe.directory="$PWD" for-each-ref | wc -l | tr -d " ")',
            'COMMIT_COUNT=$(git -c safe.directory="$PWD" rev-list --all --count | tr -d " ")',
            'if [ "$NEW_HEAD" != "$EXPECTED" ] || [ "$REMOTE_COUNT" != "0" ]'
            ' || [ "$REF_COUNT" != "0" ] || [ "$COMMIT_COUNT" != "1" ]'
            ' || [ -e "$GIT_DIR/logs" ]; then',
            '  echo "anti-leakage verification failed: head=$NEW_HEAD commits=$COMMIT_COUNT'
            ' refs=$REF_COUNT remotes=$REMOTE_COUNT" >&2',
            "  exit 1",
            "fi",
            'printf \'OLYMPUS_GIT_SANITIZED={"head":"%s","commit_count":%s,'
            '"ref_count":%s,"remote_count":%s}\\n\''
            ' "$NEW_HEAD" "$COMMIT_COUNT" "$REF_COUNT" "$REMOTE_COUNT"',
        ]
    )


def parse_git_sanitize_stdout(stdout: str, *, expected_base_sha: str) -> dict[str, Any]:
    """Parse and fail-closed validate ``build_git_sanitize_command`` output."""
    prefix = "OLYMPUS_GIT_SANITIZED="
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if not stripped.startswith(prefix):
            continue
        raw_json = stripped[len(prefix) :]
        try:
            payload = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"invalid git sanitize payload: {raw_json!r}") from exc
        if not isinstance(payload, dict):
            raise RuntimeError("git sanitize payload is not a JSON object")
        head = str(payload.get("head") or "")
        commit_count = int(payload.get("commit_count") or 0)
        ref_count = int(payload.get("ref_count") or 0)
        remote_count = int(payload.get("remote_count") or 0)
        if (
            head != expected_base_sha
            or commit_count != 1
            or ref_count != 0
            or remote_count != 0
        ):
            raise RuntimeError(
                f"git anti-leakage gate rejected state: head={head!r} "
                f"(expected {expected_base_sha!r}), commits={commit_count}, "
                f"refs={ref_count}, remotes={remote_count}"
            )
        return payload
    raise RuntimeError("git anti-leakage gate produced no verification marker")


_ERROR_LINE_RE = re.compile(
    r"(?i)(?:\b(?:traceback|assertionerror|runtimeerror|valueerror|typeerror|syntaxerror|"
    r"importerror|modulenotfounderror|keyerror|attributeerror|oserror|ioerror|filenotfounderror|"
    r"timeouterror|connectionerror|ratelimiterror|apierror|error|exception|fatal|failed)\b|"
    r"\b(?:429|500|502|503|504)\b|too many requests|rate limit|connection refused|timed out|"
    r"econnrefused|etimedout)"
)
_ISO_TIMESTAMP_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[tT ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[zZ]|[+-]\d{2}:?\d{2})?\b"
)
_CLOCK_TIMESTAMP_RE = re.compile(r"\b\d{2}:\d{2}:\d{2}(?:\.\d+)?\b")
_HEX_TOKEN_RE = re.compile(r"\b0x[0-9a-fA-F]+\b|\b[0-9a-fA-F]{12,}\b")
_NUMERIC_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?(?:ms|s|m|h)?\b")


def normalize_error_text(text: str) -> str:
    """Normalize transient timestamps, addresses, and numbers from an error line."""
    cleaned = _ISO_TIMESTAMP_RE.sub("<ts>", text.strip().lower())
    cleaned = _CLOCK_TIMESTAMP_RE.sub("<ts>", cleaned)
    cleaned = _HEX_TOKEN_RE.sub("<hex>", cleaned)
    cleaned = _NUMERIC_TOKEN_RE.sub("<n>", cleaned)
    return " ".join(cleaned.split())


def _extract_jsonl_error_line(line: str) -> str | None:
    stripped = line.strip()
    if not stripped.startswith("{"):
        return None
    try:
        obj = json.loads(stripped)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    if obj.get("type") == "error":
        detail = obj.get("error") or obj.get("message") or stripped
        return str(detail)
    if obj.get("isError") is True:
        tool = str(obj.get("toolName") or obj.get("tool") or "tool")
        result = obj.get("result")
        detail = ""
        if isinstance(result, str):
            detail = result
        elif isinstance(result, Mapping):
            detail = str(
                result.get("error") or result.get("message") or result.get("content") or ""
            )
        return f"tool_error:{tool}:{detail[:240]}"
    msg = obj.get("message")
    if isinstance(msg, Mapping) and str(msg.get("stopReason") or "").lower() == "error":
        err = str(msg.get("errorMessage") or msg.get("error") or "stopReason=error")
        return f"assistant_error:{err[:240]}"
    if obj.get("error") and isinstance(obj.get("error"), str):
        return str(obj["error"])[:240]
    return None


def extract_error_signature(text: str, *, max_lines: int = 30) -> tuple[str, str]:
    """Extract a normalized ``(signature, sample)`` from the newest error in ``text``."""
    non_empty = [line.strip() for line in text.splitlines() if line.strip()]
    if not non_empty:
        return "", ""
    window = non_empty[-max_lines:]
    for line in reversed(window):
        jsonl_err = _extract_jsonl_error_line(line)
        if jsonl_err:
            norm = normalize_error_text(jsonl_err)
            if norm:
                sig = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
                return sig, jsonl_err[:200]
        if _ERROR_LINE_RE.search(line):
            norm = normalize_error_text(line)
            if norm:
                sig = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
                return sig, line[:200]
    return "", ""


@dataclass(frozen=True)
class StallDetectionConfig:
    """Configuration for progress-based agent stall detection."""

    check_interval_sec: float = DEFAULT_STALL_CHECK_INTERVAL_SEC
    idle_threshold_sec: float = DEFAULT_STALL_IDLE_THRESHOLD_SEC
    repeat_error_threshold: int = DEFAULT_STALL_REPEAT_ERROR_THRESHOLD

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "check_interval_sec",
            validate_stall_check_interval(
                self.check_interval_sec, name="check_interval_sec"
            ),
        )
        object.__setattr__(
            self,
            "idle_threshold_sec",
            validate_stall_idle_threshold(
                self.idle_threshold_sec, name="idle_threshold_sec"
            ),
        )
        object.__setattr__(
            self,
            "repeat_error_threshold",
            validate_stall_repeat_error_threshold(
                self.repeat_error_threshold, name="repeat_error_threshold"
            ),
        )

    @property
    def enabled(self) -> bool:
        return self.check_interval_sec > 0.0


@dataclass(frozen=True)
class StallProbeSnapshot:
    """Point-in-time progress observation of a running container agent."""

    workspace_digest: str
    workspace_dirty: bool
    output_bytes: int
    db_event_count: int = 0
    error_signature: str = ""
    error_sample: str = ""
    head_sha: str = ""


@dataclass(frozen=True)
class StallDecision:
    """Deterministic verdict returned by ``StallMonitor.observe``."""

    stalled: bool
    reason: str = ""
    idle_sec: float = 0.0
    repeated_error_count: int = 0
    checks_performed: int = 0


class StallMonitor:
    """Pure state machine deciding whether an agent is progressing or stalled."""

    def __init__(
        self,
        config: StallDetectionConfig,
        *,
        start_time: float,
        baseline: StallProbeSnapshot | None = None,
    ) -> None:
        self.config = config
        self._last_snapshot: StallProbeSnapshot | None = baseline
        self._last_progress_time: float = start_time
        self._last_error_signature: str = baseline.error_signature if baseline else ""
        self._repeated_error_count: int = 1 if (baseline and baseline.error_signature) else 0
        self._checks_performed: int = 0

    def observe(self, snapshot: StallProbeSnapshot, *, now: float) -> StallDecision:
        self._checks_performed += 1
        prev = self._last_snapshot
        if prev is None:
            self._last_snapshot = snapshot
            self._last_progress_time = now
            self._last_error_signature = snapshot.error_signature
            self._repeated_error_count = 1 if snapshot.error_signature else 0
            return StallDecision(
                stalled=False,
                idle_sec=0.0,
                repeated_error_count=self._repeated_error_count,
                checks_performed=self._checks_performed,
            )

        head_changed = bool(
            prev.head_sha and snapshot.head_sha and snapshot.head_sha != prev.head_sha
        )
        if prev.workspace_digest == "":
            workspace_changed = snapshot.workspace_dirty or head_changed
        else:
            workspace_changed = (snapshot.workspace_digest != prev.workspace_digest) or head_changed
        output_grew = snapshot.output_bytes > prev.output_bytes
        db_progressed = snapshot.db_event_count > prev.db_event_count
        self._last_snapshot = snapshot

        if workspace_changed:
            self._last_progress_time = now
            self._last_error_signature = snapshot.error_signature
            self._repeated_error_count = 1 if snapshot.error_signature else 0
            return StallDecision(
                stalled=False,
                idle_sec=0.0,
                repeated_error_count=self._repeated_error_count,
                checks_performed=self._checks_performed,
            )

        if output_grew or db_progressed:
            if snapshot.error_signature:
                if snapshot.error_signature == self._last_error_signature:
                    self._repeated_error_count += 1
                    if (
                        self.config.repeat_error_threshold > 0
                        and self._repeated_error_count >= self.config.repeat_error_threshold
                    ):
                        idle_sec = max(0.0, now - self._last_progress_time)
                        sample = snapshot.error_sample or snapshot.error_signature
                        return StallDecision(
                            stalled=True,
                            reason=(
                                f"repeated_error_loop: identical error repeated "
                                f"{self._repeated_error_count} checks without workspace "
                                f"progress ({sample[:160]})"
                            ),
                            idle_sec=idle_sec,
                            repeated_error_count=self._repeated_error_count,
                            checks_performed=self._checks_performed,
                        )
                else:
                    self._last_error_signature = snapshot.error_signature
                    self._repeated_error_count = 1
                    self._last_progress_time = now
            else:
                self._last_error_signature = ""
                self._repeated_error_count = 0
                self._last_progress_time = now

        idle_sec = max(0.0, now - self._last_progress_time)
        if idle_sec >= self.config.idle_threshold_sec:
            return StallDecision(
                stalled=True,
                reason=(
                    f"no_progress_idle: no workspace or meaningful output progress for "
                    f"{idle_sec:.1f}s (threshold={self.config.idle_threshold_sec:g}s)"
                ),
                idle_sec=idle_sec,
                repeated_error_count=self._repeated_error_count,
                checks_performed=self._checks_performed,
            )
        return StallDecision(
            stalled=False,
            idle_sec=idle_sec,
            repeated_error_count=self._repeated_error_count,
            checks_performed=self._checks_performed,
        )


def build_stall_probe_command(
    workspace: str,
    *,
    events_path: str | None = None,
    db_path: str | None = None,
    events_offset: int = 0,
    db_offset: int = 0,
) -> str:
    """Build a lightweight in-container progress probe (workspace + delta events + db)."""
    q_ws = shlex.quote(workspace)
    q_events = shlex.quote(events_path or "")
    q_db = shlex.quote(db_path or "")
    q_ev_off = shlex.quote(str(max(0, int(events_offset))))
    q_db_off = shlex.quote(str(max(0, int(db_offset))))
    py_script = "\n".join(
        [
            "import hashlib, json, os, sqlite3, subprocess, sys",
            "ws, events_path, db_path = sys.argv[1], sys.argv[2], sys.argv[3]",
            "events_offset, db_offset = int(sys.argv[4]), int(sys.argv[5])",
            "h = hashlib.sha256()",
            "dirty = False",
            "head_sha = ''",
            "try:",
            "    hd = subprocess.run("
            "['git', '-c', f'safe.directory={ws}', 'rev-parse', '--verify', 'HEAD^{commit}'], "
            "cwd=ws, capture_output=True, text=True, timeout=10)",
            "    head_sha = (hd.stdout or '').strip()",
            "    h.update(head_sha.encode('utf-8', 'replace'))",
            "    h.update(b'\\0')",
            "    st = subprocess.run("
            "['git', '-c', f'safe.directory={ws}', '-c', 'core.quotepath=false', "
            "'status', '--porcelain', '--ignore-submodules=all', '-uall', '-z'], "
            "cwd=ws, capture_output=True, timeout=10)",
            "    raw_status = st.stdout or b''",
            "    dirty = bool(raw_status)",
            "    h.update(raw_status)",
            "    h.update(b'\\0')",
            "    df = subprocess.run("
            "['git', '-c', f'safe.directory={ws}', 'diff', '--ignore-submodules=all', 'HEAD'], "
            "cwd=ws, capture_output=True, timeout=10)",
            "    h.update(df.stdout or b'')",
            "    h.update(b'\\0')",
            "    entries = raw_status.split(b'\\0')",
            "    untracked = []",
            "    idx = 0",
            "    while idx < len(entries):",
            "        rec = entries[idx]",
            "        idx += 1",
            "        if not rec:",
            "            continue",
            "        if rec.startswith(b'?? '):",
            "            untracked.append(rec[3:])",
            "        elif len(rec) >= 2 and "
            "(rec[0:1] in (b'R', b'C') or rec[1:2] in (b'R', b'C')):",
            "            idx += 1",
            "    ws_b = os.fsencode(ws)",
            "    for rel_b in sorted(untracked)[:400]:",
            "        full_b = os.path.join(ws_b, rel_b)",
            "        h.update(rel_b)",
            "        try:",
            "            info = os.stat(full_b)",
            "            h.update(f':{info.st_size}:{info.st_mtime_ns}:'.encode())",
            "            if os.path.isfile(full_b) and info.st_size <= 1048576:",
            "                with open(full_b, 'rb') as fh:",
            "                    h.update(hashlib.sha256(fh.read()).digest())",
            "        except OSError:",
            "            pass",
            "except Exception:",
            "    pass",
            "events_bytes = 0",
            "events_tail = ''",
            "if events_path and os.path.isfile(events_path):",
            "    try:",
            "        events_bytes = os.path.getsize(events_path)",
            "        if events_bytes > events_offset:",
            "            start_pos = max(events_offset, events_bytes - 4096)",
            "            with open(events_path, 'rb') as fh:",
            "                fh.seek(start_pos)",
            "                events_tail = fh.read(events_bytes - start_pos)"
            ".decode('utf-8', 'replace')",
            "    except OSError:",
            "        pass",
            "db_events = 0",
            "db_cursor = 0",
            "db_error_tail = ''",
            "if db_path and os.path.isfile(db_path):",
            "    try:",
            "        conn = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True, timeout=2.0)",
            "        cur = conn.cursor()",
            "        row = cur.execute("
            "'SELECT COUNT(*), COALESCE(MAX(rowid), 0) FROM events'"
            ").fetchone()",
            "        db_events = int(row[0] or 0) if row else 0",
            "        db_cursor = int(row[1] or 0) if row else 0",
            "        if db_cursor > db_offset:",
            "            rows = cur.execute("
            "'SELECT event_type, payload_json FROM events "
            "WHERE rowid > ? ORDER BY rowid DESC LIMIT 10', (db_offset,)"
            ").fetchall()",
            "            parts = [f'{et} {pl or \"\"}' for et, pl in reversed(rows)]",
            "            db_error_tail = '\\n'.join(parts)[-2048:]",
            "        conn.close()",
            "    except Exception:",
            "        pass",
            "out = {",
            "    'workspace_digest': h.hexdigest(),",
            "    'workspace_dirty': dirty,",
            "    'head_sha': head_sha,",
            "    'events_bytes': events_bytes,",
            "    'events_tail': events_tail,",
            "    'db_event_count': db_events,",
            "    'db_cursor': db_cursor,",
            "    'db_error_tail': db_error_tail,",
            "}",
            "print('OLYMPUS_STALL_PROBE=' + json.dumps(out, ensure_ascii=True))",
        ]
    )
    return "\n".join(
        [
            _STALL_PROBE_MARKER,
            "set +e",
            "PY=''",
            "for _cand in python3 python /opt/olympus/venv/bin/python "
            "/tmp/olympus-venv/bin/python; do",
            '  if command -v "$_cand" >/dev/null 2>&1 || [ -x "$_cand" ]; then',
            '    PY="$_cand"; break',
            "  fi",
            "done",
            'if [ -n "$PY" ]; then',
            f'  "$PY" - {q_ws} {q_events} {q_db} {q_ev_off} {q_db_off} '
            "<<'OLYMPUS_STALL_PROBE_EOF'",
            py_script,
            "OLYMPUS_STALL_PROBE_EOF",
            "  exit $?",
            "fi",
            f"cd {q_ws} 2>/dev/null || exit 1",
            'HD=$(git -c safe.directory="$PWD" rev-parse --verify HEAD^{commit} '
            "2>/dev/null || true)",
            'ST=$(git -c safe.directory="$PWD" status --porcelain -uall 2>/dev/null || true)',
            'DIRTY=false; [ -n "$ST" ] && DIRTY=true',
            'DIGEST=$(printf "%s\\n%s" "$HD" "$ST" '
            "| (sha256sum 2>/dev/null || cksum) | awk '{print $1}')",
            "EV_BYTES=0",
            f"if [ -n {q_events} ] && [ -f {q_events} ]; then "
            f'EV_BYTES=$(wc -c < {q_events} | tr -d " "); fi',
            'printf \'OLYMPUS_STALL_PROBE={"workspace_digest":"%s","workspace_dirty":%s,'
            '"head_sha":"%s","events_bytes":%s,"events_tail":"",'
            '"db_event_count":0,"db_cursor":0,"db_error_tail":""}\\n\' '
            '"$DIGEST" "$DIRTY" "$HD" "$EV_BYTES"',
        ]
    )


def parse_stall_probe_stdout(stdout: str) -> dict[str, Any] | None:
    """Parse ``OLYMPUS_STALL_PROBE={...}`` from container probe stdout."""
    prefix = "OLYMPUS_STALL_PROBE="
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if not stripped.startswith(prefix):
            continue
        with suppress(json.JSONDecodeError):
            parsed = json.loads(stripped[len(prefix) :])
            if isinstance(parsed, dict):
                return parsed
    return None


class _LiveStreamState:
    """Thread/task-safe tracker of incremental stdout/stderr bytes and recent tails."""

    def __init__(self, *, max_delta_chars: int = 16384) -> None:
        self._max_delta_chars = max_delta_chars
        self.stdout_bytes: int = 0
        self.stderr_bytes: int = 0
        self._delta_chunks: list[str] = []
        self._delta_len: int = 0
        self._proc: asyncio.subprocess.Process | None = None

    def bind_process(self, proc: asyncio.subprocess.Process) -> None:
        self._proc = proc

    def record_chunk(self, *, stream: Literal["stdout", "stderr"], data: bytes) -> None:
        if not data:
            return
        if stream == "stdout":
            self.stdout_bytes += len(data)
        else:
            self.stderr_bytes += len(data)
        text = data.decode("utf-8", errors="replace")
        self._delta_chunks.append(text)
        self._delta_len += len(text)
        if self._delta_len > self._max_delta_chars * 2:
            joined = "".join(self._delta_chunks)[-self._max_delta_chars :]
            self._delta_chunks = [joined]
            self._delta_len = len(joined)

    def consume_delta(self) -> tuple[int, str]:
        total = self.stdout_bytes + self.stderr_bytes
        if not self._delta_chunks:
            return total, ""
        text = "".join(self._delta_chunks)[-self._max_delta_chars :]
        self._delta_chunks.clear()
        self._delta_len = 0
        return total, text

    async def terminate_host_process(self) -> None:
        proc = self._proc
        if proc is None or proc.returncode is not None:
            return
        with suppress(ProcessLookupError, OSError):
            proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=5.0)
        except TimeoutError:
            with suppress(ProcessLookupError, OSError):
                proc.kill()
            with suppress(OSError, TimeoutError):
                await asyncio.wait_for(proc.wait(), timeout=3.0)


@dataclass(frozen=True)
class DockerBenchmarkTask:
    """One Harbor-format Docker benchmark task with a deterministic test script."""

    task_id: str
    task_dir: Path
    instruction: str
    category: str = "unknown"
    difficulty: str = "unknown"
    language: str = "unknown"
    docker_image: str | None = None
    agent_timeout_sec: float = 900.0
    verifier_timeout_sec: float = 600.0
    hillclimb_config_path: Path | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "agent_timeout_sec",
            validate_agent_timeout(self.agent_timeout_sec, name="agent_timeout_sec"),
        )

    @classmethod
    def from_dir(cls, task_dir: Path | str) -> DockerBenchmarkTask:
        root = Path(task_dir).expanduser().resolve()
        instruction_path = root / "instruction.md"
        if not instruction_path.is_file():
            raise FileNotFoundError(f"missing instruction.md under {root}")
        test_script = root / "tests" / "test.sh"
        if not test_script.is_file():
            raise FileNotFoundError(f"missing tests/test.sh under {root}")

        config: dict[str, Any] = {}
        task_toml = root / "task.toml"
        if task_toml.is_file():
            config = tomllib.loads(task_toml.read_text(encoding="utf-8"))

        meta = config.get("metadata") or {}
        env_cfg = config.get("environment") or {}
        agent_cfg = config.get("agent") or {}
        verifier_cfg = config.get("verifier") or {}

        raw_image = env_cfg.get("docker_image")
        docker_image = raw_image.strip() or None if isinstance(raw_image, str) else None

        raw_agent_timeout = agent_cfg.get("timeout_sec")
        agent_timeout_sec = (
            validate_agent_timeout(raw_agent_timeout, name="agent.timeout_sec")
            if raw_agent_timeout is not None
            else 900.0
        )

        hillclimb_candidate = root / "hillclimb_config.json"
        return cls(
            task_id=root.name,
            task_dir=root,
            instruction=instruction_path.read_text(encoding="utf-8").strip(),
            category=str(meta.get("category") or "unknown"),
            difficulty=str(meta.get("difficulty") or "unknown"),
            language=str(meta.get("language") or "unknown"),
            docker_image=docker_image,
            agent_timeout_sec=agent_timeout_sec,
            verifier_timeout_sec=float(verifier_cfg.get("timeout_sec") or 600.0),
            hillclimb_config_path=hillclimb_candidate if hillclimb_candidate.is_file() else None,
        )


@dataclass(frozen=True)
class WorkflowArmSpec:
    """Configuration for one Olympus workflow arm under comparison."""

    label: str
    workflow: str
    provider: str | None = None
    model: str | None = None
    base_url: str | None = None
    gate_policy: str | None = None
    stage_driver: str | None = None
    worker_driver: str | None = None
    reviewer_driver: str | None = None
    hillclimb_config: str | None = None
    extra_cli_args: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        normalized_wf = self.workflow.strip().lower()
        if normalized_wf in BARE_PI_WORKFLOWS:
            object.__setattr__(self, "workflow", normalized_wf)
            _validate_pure_pi_extra_cli_args(self.extra_cli_args)
            return
        stage, worker, reviewer, extra_specs = _arm_driver_specs(self)
        for spec in (stage, worker, reviewer, *extra_specs):
            if spec.lower().partition("@")[0].strip() == "native":
                raise ValueError(
                    "Custom native coding agent has been removed; configure an external driver "
                    "('auto', 'pi', or 'opencode')."
                )

    @property
    def runner(self) -> Literal["olympus", "pure_pi", "pi_pstack_skill"]:
        """Return the execution backend for this arm."""
        if self.workflow == PURE_PI_WORKFLOW:
            return "pure_pi"
        if self.workflow == PI_PSTACK_SKILL_WORKFLOW:
            return "pi_pstack_skill"
        return "olympus"

    @property
    def is_pure_pi(self) -> bool:
        return self.workflow == PURE_PI_WORKFLOW

    @property
    def is_bare_pi(self) -> bool:
        return self.workflow in BARE_PI_WORKFLOWS

    @property
    def uses_pstack_skills(self) -> bool:
        return self.workflow == PI_PSTACK_SKILL_WORKFLOW

    @classmethod
    def parse(
        cls,
        raw: str,
        *,
        default_provider: str | None = None,
        default_model: str | None = None,
        default_base_url: str | None = None,
        default_stage_driver: str | None = None,
        default_worker_driver: str | None = None,
        default_reviewer_driver: str | None = None,
        default_hillclimb_config: str | None = None,
        extra_cli_args: Sequence[str] = (),
    ) -> WorkflowArmSpec:
        """Parse ``workflow`` or ``label=workflow`` or ``label=workflow@model``."""
        text = raw.strip()
        if not text:
            raise ValueError("workflow arm specification cannot be empty")
        if "=" in text:
            label, rhs = text.split("=", 1)
            label = label.strip()
            rhs = rhs.strip()
        else:
            label, rhs = "", text
        model = default_model
        if "@" in rhs:
            workflow, model_part = rhs.split("@", 1)
            workflow = workflow.strip()
            model = model_part.strip() or default_model
        else:
            workflow = rhs.strip()
        if not workflow:
            raise ValueError(f"missing workflow name in arm spec {raw!r}")
        if workflow.lower() in BARE_PI_WORKFLOWS:
            workflow = workflow.lower()
        final_label = label or workflow
        is_bare = workflow in BARE_PI_WORKFLOWS
        return cls(
            label=final_label,
            workflow=workflow,
            provider=default_provider,
            model=model,
            base_url=default_base_url,
            stage_driver=None if is_bare else default_stage_driver,
            worker_driver=None if is_bare else default_worker_driver,
            reviewer_driver=None if is_bare else default_reviewer_driver,
            hillclimb_config=(
                None if is_bare else (default_hillclimb_config if "hillclimb" in workflow else None)
            ),
            extra_cli_args=tuple(extra_cli_args),
        )


@dataclass(frozen=True)
class EvalRunOptions:
    """Execution controls for a local Docker workflow evaluation run."""

    output_dir: Path
    source_root: Path = field(default_factory=default_project_root)
    providers_file: Path | None = None
    network: str = DEFAULT_NETWORK_MODE
    strip_git_history: bool = True
    gateway_ports: tuple[int, ...] = ()
    stall_check_interval_sec: float = DEFAULT_STALL_CHECK_INTERVAL_SEC
    stall_idle_threshold_sec: float = DEFAULT_STALL_IDLE_THRESHOLD_SEC
    stall_repeat_error_threshold: int = DEFAULT_STALL_REPEAT_ERROR_THRESHOLD
    uv_cache_dir: Path | None = None
    uv_python_dir: Path | None = None
    uv_bin: Path | None = None
    host_pi_layout: HostPiLayout | None = None
    pi_bundle: Path | None = None
    pi_package: str = DEFAULT_PI_PACKAGE
    install_pi_fallback: bool = True
    forward_host_proxy: bool = True
    allow_unsandboxed_repro: bool = True
    opencode_bin: Path | None = None
    agent_timeout_override_sec: float | None = None
    verifier_timeout_override_sec: float | None = None
    setup_timeout_sec: float = 300.0
    build_missing_images: bool = True
    rebuild_images: bool = False
    resume: bool = True
    retry_infra_errors: bool = True
    keep_containers: bool = False
    pricing_by_model: Mapping[str, ModelPricing] = field(default_factory=dict)
    extra_envs: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.agent_timeout_override_sec is not None:
            object.__setattr__(
                self,
                "agent_timeout_override_sec",
                validate_agent_timeout(
                    self.agent_timeout_override_sec,
                    name="agent_timeout_override_sec",
                ),
            )
        normalized_ports = tuple(
            sorted({validate_gateway_port(p, name="gateway_ports") for p in self.gateway_ports})
        )
        object.__setattr__(self, "gateway_ports", normalized_ports)
        object.__setattr__(
            self,
            "stall_check_interval_sec",
            validate_stall_check_interval(
                self.stall_check_interval_sec,
                name="stall_check_interval_sec",
            ),
        )
        object.__setattr__(
            self,
            "stall_idle_threshold_sec",
            validate_stall_idle_threshold(
                self.stall_idle_threshold_sec,
                name="stall_idle_threshold_sec",
            ),
        )
        object.__setattr__(
            self,
            "stall_repeat_error_threshold",
            validate_stall_repeat_error_threshold(
                self.stall_repeat_error_threshold,
                name="stall_repeat_error_threshold",
            ),
        )


@dataclass(frozen=True)
class TrialResult:
    """Recorded outcome of running one workflow arm on one Docker task."""

    task_id: str
    category: str
    arm: str
    workflow: str
    model: str
    image: str
    resolved: bool
    reward: float | None
    status: str
    failure_category: str
    run_id: str
    setup_duration_sec: float
    agent_duration_sec: float
    verifier_duration_sec: float
    total_duration_sec: float
    token_usage: dict[str, Any]
    estimated_cost: float | None
    cost_currency: str | None
    patch_lines: int
    patch_files: list[str]
    node_trace: list[dict[str, Any]]
    last_node: str
    failure_excerpt: str
    verifier_tail: str
    artifact_dir: str
    trial_fingerprint: str = ""
    patch_status: str = "ok"
    drivers_used: list[str] = field(default_factory=list)
    agent_timeout_sec: float | None = None
    stall_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["agent_timeout"] = format_agent_timeout(self.agent_timeout_sec)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> TrialResult:
        raw_reward = payload.get("reward")
        raw_agent_timeout = payload.get("agent_timeout_sec")
        return cls(
            task_id=str(payload["task_id"]),
            category=str(payload.get("category") or "unknown"),
            arm=str(payload["arm"]),
            workflow=str(payload["workflow"]),
            model=str(payload.get("model") or ""),
            image=str(payload.get("image") or ""),
            resolved=bool(payload.get("resolved")),
            reward=None if raw_reward is None else float(raw_reward),
            status=str(payload.get("status") or "unknown"),
            failure_category=str(payload.get("failure_category") or "unknown"),
            run_id=str(payload.get("run_id") or ""),
            setup_duration_sec=float(payload.get("setup_duration_sec") or 0.0),
            agent_duration_sec=float(payload.get("agent_duration_sec") or 0.0),
            verifier_duration_sec=float(payload.get("verifier_duration_sec") or 0.0),
            total_duration_sec=float(payload.get("total_duration_sec") or 0.0),
            token_usage=dict(payload.get("token_usage") or zero_token_usage()),
            estimated_cost=(
                None
                if payload.get("estimated_cost") is None
                else float(payload["estimated_cost"])
            ),
            cost_currency=(
                None if payload.get("cost_currency") is None else str(payload["cost_currency"])
            ),
            patch_lines=int(payload.get("patch_lines") or 0),
            patch_files=[str(item) for item in payload.get("patch_files") or []],
            node_trace=[dict(item) for item in payload.get("node_trace") or []],
            last_node=str(payload.get("last_node") or ""),
            failure_excerpt=str(payload.get("failure_excerpt") or ""),
            verifier_tail=str(payload.get("verifier_tail") or ""),
            artifact_dir=str(payload.get("artifact_dir") or ""),
            trial_fingerprint=str(payload.get("trial_fingerprint") or ""),
            patch_status=str(payload.get("patch_status") or "ok"),
            drivers_used=[str(item) for item in payload.get("drivers_used") or []],
            agent_timeout_sec=(
                None
                if raw_agent_timeout is None
                else validate_agent_timeout(raw_agent_timeout, name="agent_timeout_sec")
            ),
            stall_reason=str(payload.get("stall_reason") or ""),
        )


def discover_tasks(
    tasks_root: Path | str,
    *,
    task_ids: Sequence[str] = (),
    categories: Sequence[str] = (),
    prefix: str | None = None,
    limit: int | None = None,
) -> list[DockerBenchmarkTask]:
    """Discover Harbor-format tasks sorted deterministically by ``task_id``."""
    root = Path(tasks_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"tasks root does not exist: {root}")

    if task_ids:
        selected: list[DockerBenchmarkTask] = []
        for task_id in task_ids:
            candidate = root / task_id
            if not candidate.is_dir():
                raise FileNotFoundError(f"requested task directory not found: {candidate}")
            selected.append(DockerBenchmarkTask.from_dir(candidate))
        return selected[:limit] if limit is not None else selected

    wanted_categories = {item.strip().lower() for item in categories if item.strip()}
    tasks: list[DockerBenchmarkTask] = []
    for child in sorted(root.iterdir(), key=lambda item: item.name):
        if not child.is_dir():
            continue
        if prefix and not child.name.startswith(prefix):
            continue
        if not (child / "instruction.md").is_file() or not (child / "tests" / "test.sh").is_file():
            continue
        task = DockerBenchmarkTask.from_dir(child)
        if wanted_categories and task.category.lower() not in wanted_categories:
            continue
        tasks.append(task)
        if limit is not None and len(tasks) >= limit:
            break
    return tasks


def load_key_ledger_pricing(config_path: Path | str | None = None) -> dict[str, ModelPricing]:
    """Read optional per-model pricing from ``~/.config/olympus-key-ledger/config.yaml``."""
    path = (
        Path(config_path).expanduser()
        if config_path
        else Path.home() / ".config" / "olympus-key-ledger" / "config.yaml"
    )
    if not path.is_file():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()
    pricing: dict[str, ModelPricing] = {}
    in_pricing = False
    pricing_indent = -1
    current_model: str | None = None
    model_indent = -1
    bucket: dict[str, Any] = {}

    def _flush() -> None:
        nonlocal current_model, bucket
        if current_model and bucket:
            pricing[current_model] = ModelPricing(
                input_per_1m=float(bucket.get("input_per_1m") or 0.0),
                output_per_1m=float(bucket.get("output_per_1m") or 0.0),
                cached_input_per_1m=float(bucket.get("cached_input_per_1m") or 0.0),
                cache_write_per_1m=float(bucket.get("cache_write_per_1m") or 0.0),
                currency=str(bucket.get("currency") or "CNY"),
            )
        current_model = None
        bucket = {}

    for raw in lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if stripped == "pricing:":
            _flush()
            in_pricing = True
            pricing_indent = indent
            continue
        if not in_pricing:
            continue
        if indent <= pricing_indent:
            _flush()
            in_pricing = False
            continue
        if stripped.endswith(":") and ":" not in stripped[:-1]:
            if current_model is None or indent <= model_indent:
                _flush()
                current_model = stripped[:-1].strip()
                model_indent = indent
            continue
        if current_model and ":" in stripped:
            key, val = stripped.split(":", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key in {
                "currency",
                "input_per_1m",
                "output_per_1m",
                "cached_input_per_1m",
                "cache_write_per_1m",
            }:
                bucket[key] = val
    _flush()
    return pricing


def build_node_trace_command(
    db_path: str,
    run_id: str | None = None,
    *,
    max_events: int = _TRACE_MAX_EVENTS,
) -> str:
    """Build a stdlib-only command that extracts a compact event trace from ``olympus.db``."""
    script = "\n".join(
        [
            "import json, sqlite3, sys",
            "db_path, run_id, limit = sys.argv[1], sys.argv[2], int(sys.argv[3])",
            "conn = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True)",
            "try:",
            "    if run_id:",
            "        rows = conn.execute(",
            "            'SELECT event_seq, stage, event_type, actor, created_at, payload_json '",
            "            'FROM events WHERE run_id = ? ORDER BY event_seq ASC',",
            "            (run_id,),",
            "        ).fetchall()",
            "    else:",
            "        rows = conn.execute(",
            "            'SELECT event_seq, stage, event_type, actor, created_at, payload_json '",
            "            'FROM events ORDER BY event_seq ASC'",
            "        ).fetchall()",
            "finally:",
            "    conn.close()",
            "out = []",
            "for seq, stage, etype, actor, created_at, payload_json in rows:",
            "    if etype == 'budget.settled':",
            "        continue",
            "    summary = {}",
            "    try:",
            "        data = json.loads(payload_json) if payload_json else {}",
            "    except Exception:",
            "        data = {}",
            "    if isinstance(data, dict):",
            "        for k in ('node', 'node_name', 'status', 'route', 'passed', 'summary', "
            "'reason', 'error', 'pause_kind', 'check_count', 'findings_count', 'workflow'):",
            "            if k in data and data[k] is not None:",
            "                val = data[k]",
            "                if isinstance(val, str) and len(val) > 220:",
            "                    val = val[:217] + '...'",
            "                summary[k] = val",
            "    out.append({'seq': seq, 'stage': stage, 'event_type': etype, "
            "'actor': actor, 'created_at': created_at, 'summary': summary})",
            "if len(out) > limit:",
            "    out = out[: limit // 2] + out[-(limit - limit // 2) :]",
            "print(json.dumps(out))",
        ]
    )
    return (
        f"{_NODE_TRACE_MARKER}\n"
        f"if [ -f {shlex.quote(db_path)} ]; then "
        "PY=$(command -v python3 || command -v python || true); "
        'if [ -n "$PY" ]; then '
        f'"$PY" -c {shlex.quote(script)} '
        f"{shlex.quote(db_path)} {shlex.quote(run_id or '')} {int(max_events)}; "
        "fi; fi"
    )


def parse_node_trace_stdout(stdout: str | None) -> list[dict[str, Any]]:
    if not stdout or not stdout.strip():
        return []
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if not stripped.startswith("["):
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]
    return []


def build_drivers_used_command(db_path: str, run_id: str | None = None) -> str:
    """Build a stdlib-only command extracting executed coding agent drivers from ``olympus.db``."""
    script = "\n".join(
        [
            "import json, re, sqlite3, sys",
            "db_path, run_id = sys.argv[1], sys.argv[2]",
            "conn = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True)",
            "try:",
            "    if run_id:",
            "        rows = conn.execute(",
            "            'SELECT event_type, actor, payload_json FROM events WHERE run_id = ?'",
            "            ' ORDER BY event_seq ASC', (run_id,)",
            "        ).fetchall()",
            "    else:",
            "        rows = conn.execute(",
            "            'SELECT event_type, actor, payload_json FROM events'",
            "            ' ORDER BY event_seq ASC'",
            "        ).fetchall()",
            "finally:",
            "    conn.close()",
            "found = set()",
            "reserved_queue = {}",
            "dispatched_by_actor = {}",
            "settled_actors = set()",
            "purpose_re = re.compile(r'^([a-z0-9_-]+)_(?:step|structured)_\\d+$')",
            "for etype, actor, raw in rows:",
            "    try:",
            "        data = json.loads(raw) if raw else {}",
            "    except Exception:",
            "        continue",
            "    if not isinstance(data, dict):",
            "        continue",
            "    actor_key = str(actor or '')",
            "    if etype == 'budget.reserved':",
            "        purpose = data.get('purpose')",
            "        drv = None",
            "        if isinstance(purpose, str):",
            "            m = purpose_re.match(purpose.strip().lower())",
            "            if m:",
            "                drv = m.group(1)",
            "        reserved_queue.setdefault(actor_key, []).append(drv)",
            "        continue",
            "    if etype == 'budget.released':",
            "        q = reserved_queue.get(actor_key)",
            "        if q:",
            "            q.pop(0)",
            "        continue",
            "    if etype.endswith('.role_dispatched'):",
            "        val = data.get('driver_spec')",
            "        if isinstance(val, str) and val.strip():",
            "            name = val.strip().partition('@')[0].strip().lower()",
            "            if name:",
            "                dispatched_by_actor.setdefault(actor_key, set()).add(name)",
            "        continue",
            "    if etype == 'budget.settled':",
            "        q = reserved_queue.get(actor_key)",
            "        popped = q.pop(0) if q else None",
            "        if not data.get('unknown'):",
            "            settled_actors.add(actor_key)",
            "            if popped:",
            "                found.add(popped)",
            "    elif etype.startswith('agent.') "
            "or etype in ('turn.receipt', 'budget.external_usage'):",
            "        settled_actors.add(actor_key)",
            "    for key in ('driver_name', 'driver'):",
            "        val = data.get(key)",
            "        if isinstance(val, str) and val.strip():",
            "            name = val.strip().partition('@')[0].strip().lower()",
            "            if name:",
            "                found.add(name)",
            "    purpose = data.get('purpose')",
            "    if isinstance(purpose, str):",
            "        m = purpose_re.match(purpose.strip().lower())",
            "        if m:",
            "            found.add(m.group(1))",
            "for actor_key in settled_actors:",
            "    found.update(dispatched_by_actor.get(actor_key, ()))",
            "print(json.dumps(sorted(found)))",
        ]
    )
    return (
        f"{_DRIVERS_USED_MARKER}\n"
        f"if [ -f {shlex.quote(db_path)} ]; then "
        "PY=$(command -v python3 || command -v python || true); "
        'if [ -n "$PY" ]; then '
        f'"$PY" -c {shlex.quote(script)} '
        f"{shlex.quote(db_path)} {shlex.quote(run_id or '')}; "
        "fi; fi"
    )


def parse_drivers_used_stdout(stdout: str | None) -> list[str]:
    if not stdout or not stdout.strip():
        return []
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if not stripped.startswith("["):
            continue
        with suppress(json.JSONDecodeError):
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                return sorted({str(item).strip().lower() for item in parsed if str(item).strip()})
    return []


def build_patch_capture_command(
    repo_dir: str,
    base_sha: str,
    *,
    max_untracked_files: int = _UNTRACKED_DIFF_MAX_FILES,
) -> str:
    """Capture tracked and untracked changes vs. ``base_sha`` without mutating git state."""
    py_script = "\n".join(
        [
            "import json, subprocess, sys",
            "repo_dir, base_sha, max_files = sys.argv[1], sys.argv[2], int(sys.argv[3])",
            "git = ['git', '-c', f'safe.directory={repo_dir}', '-C', repo_dir]",
            "verify = subprocess.run(",
            "    git + ['rev-parse', '--verify', f'{base_sha}^{{commit}}'],",
            "    capture_output=True, text=True,",
            ")",
            "if verify.returncode != 0:",
            "    sys.stderr.write(f'invalid base_sha {base_sha!r}: {verify.stderr.strip()}\\n')",
            "    raise SystemExit(2)",
            "tracked = subprocess.run(",
            "    git + ['--no-pager', 'diff', '--ignore-submodules=all', base_sha, '--'],",
            "    capture_output=True, text=True, errors='replace',",
            ")",
            "if tracked.returncode != 0:",
            "    sys.stderr.write(tracked.stderr or 'git diff failed\\n')",
            "    raise SystemExit(3)",
            "chunks = [tracked.stdout]",
            "ls_res = subprocess.run(",
            "    git + ['ls-files', '--others', '--exclude-standard', '-z'],",
            "    capture_output=True,",
            ")",
            "if ls_res.returncode != 0:",
            "    sys.stderr.write(ls_res.stderr.decode('utf-8', 'replace'))",
            "    raise SystemExit(4)",
            "paths = [p.decode('utf-8', 'replace') for p in ls_res.stdout.split(b'\\0') if p]",
            "truncated = len(paths) > max_files",
            "binary_files = []",
            "for rel in paths[:max_files]:",
            "    diff_res = subprocess.run(",
            "        git + ['--no-pager', 'diff', '--no-index', '--', '/dev/null', rel],",
            "        capture_output=True, text=True, errors='replace',",
            "    )",
            "    if diff_res.returncode not in (0, 1):",
            "        sys.stderr.write(diff_res.stderr or f'diff --no-index failed for {rel}\\n')",
            "        raise SystemExit(5)",
            "    if 'Binary files ' in diff_res.stdout:",
            "        binary_files.append(rel)",
            "    if diff_res.stdout:",
            "        chunks.append(diff_res.stdout)",
            "payload = {",
            "    'patch': ''.join(chunks),",
            "    'untracked_total': len(paths),",
            "    'untracked_truncated': truncated,",
            "    'binary_untracked': binary_files,",
            "}",
            "print(json.dumps(payload))",
        ]
    )
    return "\n".join(
        [
            _PATCH_CAPTURE_MARKER,
            "set -eu",
            'PY=$(command -v python3 || command -v python || true)',
            'if [ -z "$PY" ]; then echo "python3 required for patch capture" >&2; exit 127; fi',
            f'"$PY" - {shlex.quote(repo_dir)} {shlex.quote(base_sha)} '
            f"{int(max_untracked_files)} <<'OLYMPUS_PATCH_CAPTURE_EOF'",
            py_script,
            "OLYMPUS_PATCH_CAPTURE_EOF",
        ]
    )


def parse_patch_capture_stdout(stdout: str | None) -> tuple[str, str]:
    """Parse JSON output from :func:`build_patch_capture_command` into ``(patch, status)``."""
    text = stdout or ""
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if not stripped.startswith("{"):
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and isinstance(payload.get("patch"), str):
            flags: list[str] = []
            if payload.get("untracked_truncated"):
                flags.append(f"untracked_truncated(total={payload.get('untracked_total')})")
            binary_files = payload.get("binary_untracked")
            if isinstance(binary_files, list) and binary_files:
                flags.append(f"binary_untracked({len(binary_files)})")
            return payload["patch"], ",".join(flags) if flags else "ok"
    return text, "raw_fallback"


def build_session_start_command(
    *,
    olympus_bin: str,
    workspace: str,
    state_dir: str,
    arm: WorkflowArmSpec,
    instruction_path: str = DEFAULT_INSTRUCTION_CONTAINER_PATH,
    hillclimb_config_container_path: str | None = None,
    pgid_file: str | None = DEFAULT_AGENT_PGID_FILE,
    pi_bin: str | None = None,
) -> str:
    """Build the ``olympus session start`` shell command for one workflow arm."""
    args: list[str] = [
        olympus_bin,
        "session",
        "start",
        "--workspace",
        workspace,
        "--state-dir",
        state_dir,
        "--workflow",
        arm.workflow,
    ]
    for flag, value in (
        ("--gate-policy", arm.gate_policy),
        ("--provider", arm.provider),
        ("--model", arm.model),
        ("--base-url", arm.base_url),
        ("--stage-driver", arm.stage_driver),
        ("--worker-driver", arm.worker_driver),
        ("--reviewer-driver", arm.reviewer_driver),
        ("--hillclimb-config", hillclimb_config_container_path),
    ):
        if value:
            args.extend([flag, value])
    if arm.extra_cli_args:
        args.extend(arm.extra_cli_args)
    joined = shlex.join(args)
    prefix_parts = ["set -o pipefail"]
    if pi_bin:
        prefix_parts.append(f"export OLYMPUS_PI_BIN={shlex.quote(pi_bin)}")
    if pgid_file:
        quoted_pgid = shlex.quote(pgid_file)
        prefix_parts.append(f"rm -f {quoted_pgid}")
        prefix_parts.append(f'printf "%s\\n" "$$" > {quoted_pgid}')
    prefix_parts.append(f'MSG=$(cat {shlex.quote(instruction_path)})')
    prefix_parts.append(f'{joined} --message "$MSG"')
    return "; ".join(prefix_parts)


@dataclass(frozen=True)
class PurePiGatewayConfig:
    """Resolved model/gateway wiring for a bare ``pure_pi`` container trial."""

    pi_provider: str | None = None
    model_id: str | None = None
    models_json: str | None = None
    extra_envs: tuple[tuple[str, str], ...] = ()
    extra_secrets: tuple[str, ...] = ()

    def fingerprint_digest(self) -> str:
        header_envs = {
            k: _redact_text(v, self.extra_secrets)
            for k, v in self.extra_envs
            if k.startswith("OLYMPUS_PI_HEADER_")
        }
        payload = {
            "pi_provider": self.pi_provider or "",
            "model_id": self.model_id or "",
            "models_json": _redact_text(self.models_json or "", self.extra_secrets),
            "headers": header_envs,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
        ).hexdigest()


@dataclass(frozen=True)
class PurePiParsedOutput:
    """Structured metrics and trace extracted from a ``pi --mode json`` stream."""

    status: str
    error: str
    message: str
    model: str
    stop_reason: str
    llm_calls: int
    tool_calls: int
    valid_events: int
    token_usage: dict[str, Any]
    node_trace: list[dict[str, Any]]

    def to_envelope_view(
        self,
        *,
        fallback_model: str | None = None,
        runner: str = PURE_PI_WORKFLOW,
    ) -> SessionEnvelopeView:
        effective_model = self.model or (fallback_model or "")
        raw: dict[str, Any] = {
            "status": self.status,
            "runner": runner,
            "model": effective_model,
            "stop_reason": self.stop_reason,
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
            "valid_events": self.valid_events,
            "message": self.message,
            "error": self.error,
            "token_usage": self.token_usage,
        }
        return SessionEnvelopeView(
            run_id="",
            status=self.status,
            message=self.message,
            error=self.error,
            unresolved_blockers=(),
            raw=raw,
        )


@dataclass(frozen=True)
class _AgentExecutionOutcome:
    """Unified output of the agent phase across Olympus and bare-Pi runners."""

    envelope: SessionEnvelopeView
    usage: dict[str, Any]
    node_trace: list[dict[str, Any]]
    drivers_used: list[str]
    run_id: str
    agent_duration_sec: float
    timed_out: bool
    termination_confirmed: bool
    stalled: bool = False
    stall_reason: str = ""


def _normalize_pure_pi_extra_cli_args(args: Sequence[str]) -> list[str]:
    """Validate and normalize bare-Pi ``extra_cli_args`` into space-separated tokens.

    Pi 1.5.2 rejects ``--flag=value`` syntax with ``Unknown options``, so allowed
    value flags passed in ``=`` form are split into ``[flag, value]``.
    """
    allowed_str = ", ".join(sorted(_BARE_PI_ALLOWED_VALUE_FLAGS | _BARE_PI_ALLOWED_BOOL_FLAGS))
    normalized: list[str] = []
    idx = 0
    while idx < len(args):
        token = args[idx]
        if "=" in token:
            flag, _, value = token.partition("=")
            if flag not in _BARE_PI_ALLOWED_VALUE_FLAGS:
                raise ValueError(
                    f"bare Pi arm forbids unsupported extra_cli_args flag {flag!r}; "
                    f"allowed flags: {allowed_str}"
                )
            if not value.strip():
                raise ValueError(f"bare Pi arm flag {flag!r} requires a non-empty value")
            normalized.extend([flag, value])
            idx += 1
            continue
        if token in _BARE_PI_ALLOWED_BOOL_FLAGS:
            normalized.append(token)
            idx += 1
            continue
        if token in _BARE_PI_ALLOWED_VALUE_FLAGS:
            if idx + 1 >= len(args) or not args[idx + 1].strip() or args[idx + 1].startswith("-"):
                raise ValueError(f"bare Pi arm flag {token!r} requires a value")
            normalized.extend([token, args[idx + 1]])
            idx += 2
            continue
        raise ValueError(
            f"bare Pi arm forbids unsupported extra_cli_args token {token!r}; "
            f"allowed flags: {allowed_str}"
        )
    return normalized


def _validate_pure_pi_extra_cli_args(args: Sequence[str]) -> None:
    """Enforce a strict allowlist of safe tuning flags for bare-Pi arms."""
    _normalize_pure_pi_extra_cli_args(args)


def load_pstack_skill_prompt(
    source_root: Path,
    skill_files: Sequence[str] = PURE_PI_PSTACK_SKILL_FILES,
) -> str:
    """Assemble decoupled ``src/olympus/skills/pstack/*.md`` guidance for ``pi_pstack_skill``.

    Only single-agent coding workflow skills are included (excluding read-only
    forensics/interrogate or multi-worktree arena/hillclimb templates).
    """
    skills_dir = source_root.expanduser().resolve() / "src" / "olympus" / "skills" / "pstack"
    sections: list[str] = [
        "Apply the following pstack engineering workflow discipline while solving this "
        "task end-to-end in the workspace (explore -> reproduce/test -> sketch minimal "
        "fix -> implement -> verify on real tests -> self-review & diff hygiene). "
        "Ignore any Olympus-internal JSON output schema or multi-agent role handoff "
        "terms that do not apply to single-agent execution."
    ]
    for name in skill_files:
        path = skills_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"required pstack skill file missing: {path}")
        content = path.read_text(encoding="utf-8").strip()
        if content:
            sections.append(content)
    return "\n\n---\n\n".join(sections) + "\n"


def _reject_embedded_url_credentials(url: str) -> None:
    parsed = urlsplit(url)
    if parsed.username is not None or parsed.password is not None or _URL_USERINFO_RE.search(url):
        raise ValueError(
            "pure_pi gateway base_url must not contain embedded URL credentials; "
            "pass credentials via api_key/env instead."
        )


def resolve_pure_pi_gateway(
    arm: WorkflowArmSpec,
    *,
    providers_file: Path | None,
    container_envs: Mapping[str, str],
) -> PurePiGatewayConfig:
    """Resolve Pi ``models.json`` + env wiring matching Olympus ``PiDriver``.

    Credentials remain ``$ENV_VAR`` references in ``models.json`` so API keys and
    custom header values are never written in plaintext to disk inside the container.
    """
    if (container_envs.get("PI_CODING_AGENT_DIR") or "").strip():
        return PurePiGatewayConfig(
            pi_provider=(arm.provider or "").strip() or None,
            model_id=(arm.model or "").strip() or None,
        )

    binding: ExternalGatewayBinding | None = None
    endpoint_headers: dict[str, str] = {}
    try:
        provider_obj = build_provider(
            provider=arm.provider or "auto",
            model=arm.model,
            base_url=arm.base_url,
            providers_file=(
                providers_file if (providers_file and providers_file.is_file()) else None
            ),
            user_providers_path=None,
            project_providers_path=_NONEXISTENT_PROJECT_PROVIDERS_PATH,
            environ=container_envs,
        )
        binder = getattr(provider_obj, "external_gateway_binding", None)
        if callable(binder):
            candidate = binder(arm.model)
            if isinstance(candidate, ExternalGatewayBinding):
                binding = candidate
        pool = getattr(provider_obj, "pool", None)
        active_ep = getattr(pool, "active", None)
        raw_headers = getattr(active_ep, "headers", None)
        if isinstance(raw_headers, Mapping):
            for hk, hv in raw_headers.items():
                key_s = str(hk).strip()
                val_s = str(hv)
                if key_s and val_s:
                    endpoint_headers[key_s] = val_s
    except ProviderError:
        binding = None

    if binding is None:
        binding = resolve_external_gateway_from_env(container_envs, arm.model)

    if binding is None:
        fallback_model = (
            (arm.model or "").strip()
            or _resolve_default_model_from_providers(providers_file, arm.provider)
            or None
        )
        return PurePiGatewayConfig(
            pi_provider=(arm.provider or "").strip() or None,
            model_id=fallback_model,
        )

    _reject_embedded_url_credentials(binding.base_url)

    extra_envs: list[tuple[str, str]] = []
    extra_secrets: list[str] = []
    if binding.api_key_env and (container_envs.get(binding.api_key_env) or "").strip():
        api_key_ref = f"${binding.api_key_env}"
        secret_val = (container_envs.get(binding.api_key_env) or "").strip()
        if secret_val:
            extra_secrets.append(secret_val)
    else:
        key_val = binding.api_key or "keyless"
        extra_envs.append(("OLYMPUS_PI_GATEWAY_KEY", key_val))
        api_key_ref = "$OLYMPUS_PI_GATEWAY_KEY"
        if binding.api_key:
            extra_secrets.append(binding.api_key)

    provider_entry: dict[str, Any] = {
        "baseUrl": binding.base_url,
        "api": binding.api,
        "apiKey": api_key_ref,
        "models": [{"id": binding.model_id}],
    }
    if endpoint_headers:
        headers_doc: dict[str, str] = {}
        for idx, (h_name, h_val) in enumerate(sorted(endpoint_headers.items())):
            if "\n" in h_val or "\r" in h_val:
                raise ValueError(f"pure_pi gateway header {h_name!r} contains a newline")
            env_name = f"OLYMPUS_PI_HEADER_{idx}"
            extra_envs.append((env_name, h_val))
            headers_doc[h_name] = f"${env_name}"
            if _SENSITIVE_KEY_RE.search(h_name) or _contains_credentials(h_val):
                extra_secrets.append(h_val)
        provider_entry["headers"] = headers_doc

    models_doc = {"providers": {"olympus-gateway": provider_entry}}
    extra_envs.append(("PI_CODING_AGENT_DIR", DEFAULT_PURE_PI_CFG_DIR))
    if "PI_OFFLINE" not in container_envs:
        extra_envs.append(("PI_OFFLINE", "1"))
    if "PI_SKIP_VERSION_CHECK" not in container_envs:
        extra_envs.append(("PI_SKIP_VERSION_CHECK", "1"))
    return PurePiGatewayConfig(
        pi_provider="olympus-gateway",
        model_id=binding.model_id,
        models_json=json.dumps(models_doc, ensure_ascii=False) + "\n",
        extra_envs=tuple(extra_envs),
        extra_secrets=tuple(extra_secrets),
    )


def _extra_args_has_flag(args: Sequence[str], flags: frozenset[str]) -> bool:
    for token in args:
        head = token.partition("=")[0]
        if head in flags:
            return True
    return False


def build_pure_pi_command(
    *,
    pi_bin: str,
    arm: WorkflowArmSpec,
    gateway_provider: str | None = None,
    gateway_model: str | None = None,
    append_system_prompt_path: str | None = None,
    instruction_path: str = DEFAULT_INSTRUCTION_CONTAINER_PATH,
    events_path: str = DEFAULT_PURE_PI_EVENTS_PATH,
    pgid_file: str | None = DEFAULT_AGENT_PGID_FILE,
) -> str:
    """Build the bare ``pi -p --mode json`` shell command for a bare-Pi arm."""
    normalized_extras = _normalize_pure_pi_extra_cli_args(arm.extra_cli_args)
    args: list[str] = [
        pi_bin,
        "-p",
        "--mode",
        "json",
        "--no-session",
        "--no-mcp",
        "--no-approve",
        "--no-extensions",
        "--no-context-files",
        "--no-skills",
        "--no-prompt-templates",
        "--no-themes",
        "--offline",
    ]
    if append_system_prompt_path:
        args.extend(["--append-system-prompt", append_system_prompt_path])
    if gateway_provider:
        args.extend(["--provider", gateway_provider])
    if gateway_model:
        args.extend(["--model", gateway_model])
    if not _extra_args_has_flag(
        normalized_extras, frozenset({"--tools", "-t", "--no-tools", "-nt"})
    ):
        args.extend(["--tools", PURE_PI_DEFAULT_TOOLS])
    if normalized_extras:
        args.extend(normalized_extras)

    quoted_events = shlex.quote(events_path)
    lines = [
        _PURE_PI_RUN_MARKER,
        "set -o pipefail",
        f"rm -f {quoted_events}",
    ]
    if pgid_file:
        quoted_pgid = shlex.quote(pgid_file)
        lines.append(f"rm -f {quoted_pgid}")
        lines.append(f'printf "%s\\n" "$$" > {quoted_pgid}')
    lines.append(f"MSG=$(cat {shlex.quote(instruction_path)})")
    # Pi parses positional args starting with '@' as file attachments even after '--'.
    lines.append('case "$MSG" in @*) MSG=" $MSG" ;; esac')
    lines.append(f'{shlex.join(args)} -- "$MSG" > {quoted_events}')
    return "\n".join(lines)


def build_pure_pi_events_read_command(
    events_path: str = DEFAULT_PURE_PI_EVENTS_PATH,
) -> str:
    """Build a POSIX shell command to read the recorded ``pure_pi`` JSONL stream."""
    quoted = shlex.quote(events_path)
    return f"{_PURE_PI_EVENTS_MARKER}\nif [ -f {quoted} ]; then cat {quoted}; fi"


def _pi_non_negative_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0


def _pi_assistant_text(message: Mapping[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, Mapping) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
        return "\n".join(parts).strip()
    return ""


def _pi_tool_target(arguments: Any) -> str:
    if not isinstance(arguments, Mapping):
        return ""
    for key in ("path", "file_path", "command", "pattern", "query"):
        val = arguments.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()[:120]
    return ""


def parse_pure_pi_jsonl(
    raw_jsonl: str | None,
    *,
    exit_code: int = 0,
    timed_out: bool = False,
    stderr: str = "",
    actor: str = PURE_PI_WORKFLOW,
) -> PurePiParsedOutput:
    """Parse ``pi -p --mode json`` JSONL events into canonical eval telemetry."""
    input_tokens = 0
    output_tokens = 0
    cache_read_tokens = 0
    cache_write_tokens = 0
    reasoning_tokens = 0
    llm_calls = 0
    tool_calls = 0
    valid_events = 0
    saw_error_message = False
    aborted = False
    last_stop_reason = ""
    last_error_message = ""
    final_text = ""
    detected_model = ""
    pending_streaming_message: Mapping[str, Any] | None = None
    fallback_agent_end_messages: list[Mapping[str, Any]] = []
    trace: list[dict[str, Any]] = []

    def _usage_has_tokens(message: Mapping[str, Any]) -> bool:
        raw_usage = message.get("usage")
        if not isinstance(raw_usage, Mapping):
            return False
        return any(
            _pi_non_negative_int(raw_usage.get(k)) > 0
            for k in ("input", "output", "cacheRead", "cacheWrite", "reasoning")
        )

    def _extract_streaming_assistant_message(record: Mapping[str, Any]) -> Mapping[str, Any] | None:
        msg = record.get("message")
        if isinstance(msg, Mapping) and msg.get("role") == "assistant":
            return msg
        delta = record.get("assistantMessageEvent")
        if isinstance(delta, Mapping):
            for key in ("partial", "message"):
                cand = delta.get(key)
                if isinstance(cand, Mapping) and cand.get("role") == "assistant":
                    return cand
        return None

    def _record_assistant_message(message: Mapping[str, Any]) -> None:
        nonlocal input_tokens, output_tokens, cache_read_tokens, cache_write_tokens
        nonlocal reasoning_tokens, llm_calls, saw_error_message, last_stop_reason
        nonlocal last_error_message, final_text, detected_model

        raw_usage = message.get("usage")
        usage_map = raw_usage if isinstance(raw_usage, Mapping) else {}
        in_tok = _pi_non_negative_int(usage_map.get("input"))
        out_tok = _pi_non_negative_int(usage_map.get("output"))
        cache_r = _pi_non_negative_int(usage_map.get("cacheRead"))
        cache_w = _pi_non_negative_int(usage_map.get("cacheWrite"))
        reason_tok = _pi_non_negative_int(usage_map.get("reasoning"))
        llm_calls += 1
        input_tokens += in_tok
        output_tokens += out_tok
        cache_read_tokens += cache_r
        cache_write_tokens += cache_w
        reasoning_tokens += reason_tok

        model_val = message.get("model")
        if isinstance(model_val, str) and model_val.strip():
            detected_model = model_val.strip()

        stop_reason = str(message.get("stopReason") or "").strip()
        last_stop_reason = stop_reason
        if stop_reason in ("error", "aborted"):
            saw_error_message = True
            last_error_message = str(
                message.get("errorMessage") or message.get("error") or ""
            ).strip()
            if not last_error_message and stop_reason == "aborted":
                last_error_message = "pi assistant message aborted"
        else:
            saw_error_message = False
            last_error_message = ""

        text = _pi_assistant_text(message)
        if text:
            final_text = text

        trace.append(
            {
                "stage": actor,
                "event_type": "llm.completed",
                "actor": actor,
                "created_at": "",
                "summary": {
                    "step": llm_calls,
                    "stop_reason": stop_reason or "ok",
                },
            }
        )

    for raw_line in (raw_jsonl or "").splitlines():
        stripped = raw_line.strip()
        if not stripped.startswith("{"):
            continue
        try:
            record = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, Mapping):
            continue
        record_type = record.get("type")
        if not isinstance(record_type, str) or not record_type:
            continue
        valid_events += 1

        if record_type == "message_update":
            streaming_msg = _extract_streaming_assistant_message(record)
            if streaming_msg is not None and _usage_has_tokens(streaming_msg):
                pending_streaming_message = streaming_msg
        elif record_type == "message_end":
            message = record.get("message")
            if isinstance(message, Mapping) and message.get("role") == "assistant":
                pending_streaming_message = None
                _record_assistant_message(message)
        elif record_type == "tool_execution_start":
            tool_calls += 1
            tool_name = str(record.get("toolName") or "unknown")
            target = _pi_tool_target(record.get("args"))
            summary: dict[str, Any] = {"tool": tool_name}
            if target:
                summary["target"] = target
            trace.append(
                {
                    "stage": actor,
                    "event_type": "agent.tool_started",
                    "actor": actor,
                    "created_at": "",
                    "summary": summary,
                }
            )
        elif record_type == "tool_execution_end":
            tool_name = str(record.get("toolName") or "unknown")
            is_error = bool(record.get("isError"))
            trace.append(
                {
                    "stage": actor,
                    "event_type": "agent.tool_finished",
                    "actor": actor,
                    "created_at": "",
                    "summary": {
                        "tool": tool_name,
                        "status": "error" if is_error else "ok",
                    },
                }
            )
        elif record_type in ("compaction_start", "compaction_end"):
            trace.append(
                {
                    "stage": actor,
                    "event_type": "agent.compaction",
                    "actor": actor,
                    "created_at": "",
                    "summary": {
                        "phase": "start" if record_type == "compaction_start" else "end"
                    },
                }
            )
        elif record_type == "agent_settled":
            aborted = bool(record.get("aborted"))
        elif record_type == "agent_end":
            raw_messages = record.get("messages")
            if isinstance(raw_messages, list):
                fallback_agent_end_messages = [
                    m
                    for m in raw_messages
                    if isinstance(m, Mapping) and m.get("role") == "assistant"
                ]
        elif record_type == "extension_error":
            trace.append(
                {
                    "stage": actor,
                    "event_type": "pi.extension_error",
                    "actor": actor,
                    "created_at": "",
                    "summary": {"error": str(record.get("error") or "")[:300]},
                }
            )

    if pending_streaming_message is not None:
        _record_assistant_message(pending_streaming_message)
        pending_streaming_message = None

    if llm_calls == 0 and fallback_agent_end_messages:
        for message in fallback_agent_end_messages:
            _record_assistant_message(message)

    raw_usage_payload: dict[str, Any] = {
        "llm_calls": llm_calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "cache_read_tokens": cache_read_tokens,
        "cache_write_tokens": cache_write_tokens,
        "by_actor": (
            {
                actor: {
                    "calls": llm_calls,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "reasoning_tokens": reasoning_tokens,
                    "cache_read_tokens": cache_read_tokens,
                    "cache_write_tokens": cache_write_tokens,
                }
            }
            if llm_calls > 0
            or (input_tokens + output_tokens + cache_read_tokens + cache_write_tokens) > 0
            else {}
        ),
    }
    normalized_usage = normalize_token_usage(raw_usage_payload) or zero_token_usage()

    stderr_tail = _tail(stderr, max_lines=10, max_chars=400)
    if timed_out:
        status = "timeout"
        error = last_error_message or f"{actor} timed out"
    elif aborted:
        status = "failed"
        error = last_error_message or f"{actor} aborted"
    elif saw_error_message:
        status = "failed"
        error = last_error_message or "pi assistant message ended with error"
    elif exit_code != 0:
        status = "failed"
        error = last_error_message or stderr_tail or f"pi exited with code {exit_code}"
    elif valid_events == 0:
        status = "failed"
        error = stderr_tail or "pi produced no JSONL events"
    else:
        status = "completed"
        error = ""

    trimmed_trace = trace[-_TRACE_MAX_EVENTS:]
    numbered_trace = [{"seq": idx, **event} for idx, event in enumerate(trimmed_trace, start=1)]

    return PurePiParsedOutput(
        status=status,
        error=error,
        message=final_text,
        model=detected_model,
        stop_reason=last_stop_reason,
        llm_calls=llm_calls,
        tool_calls=tool_calls,
        valid_events=valid_events,
        token_usage=normalized_usage,
        node_trace=numbered_trace,
    )


def build_terminate_pgid_command(
    pgid_file: str = DEFAULT_AGENT_PGID_FILE,
    *,
    run_token: str | None = None,
    exclude_pid_file: str = DEFAULT_GATEWAY_RELAY_PID_FILE,
) -> str:
    """Terminate and wait for an in-container agent process tree (including detached sessions)."""
    quoted = shlex.quote(pgid_file)
    q_token = shlex.quote(run_token or "")
    q_exclude = shlex.quote(exclude_pid_file)
    py_script = "\n".join(
        [
            "import errno, os, signal, sys, time",
            "path, run_token, exclude_path = sys.argv[1], sys.argv[2], sys.argv[3]",
            "pgid = 0",
            "if os.path.exists(path):",
            "    raw = ''.join(ch for ch in open(path, encoding='utf-8').read() if ch.isdigit())",
            "    if raw:",
            "        pgid = int(raw)",
            "if pgid <= 0 and not run_token:",
            "    print('TERMINATED_NO_PGID' if not os.path.exists(path) "
            "else 'TERMINATED_EMPTY_PGID')",
            "    raise SystemExit(0)",
            "exclude_pids = {1}",
            "if exclude_path and os.path.exists(exclude_path):",
            "    try:",
            "        ex_raw = ''.join(ch for ch in open(exclude_path, encoding='utf-8').read() "
            "if ch.isdigit())",
            "        if ex_raw:",
            "            exclude_pids.add(int(ex_raw))",
            "    except OSError:",
            "        pass",
            "def _read_proc_table():",
            "    table = {}",
            "    if not os.path.isdir('/proc'):",
            "        return table",
            "    for name in os.listdir('/proc'):",
            "        if not name.isdigit():",
            "            continue",
            "        pid = int(name)",
            "        try:",
            "            stat_txt = open(f'/proc/{name}/stat', encoding='utf-8').read()",
            "            rparen = stat_txt.rfind(')')",
            "            fields = stat_txt[rparen + 2 :].split()",
            "            state = fields[0]",
            "            ppid = int(fields[1])",
            "            pgrp = int(fields[2])",
            "            sid = int(fields[3])",
            "            table[pid] = (state, ppid, pgrp, sid)",
            "        except (OSError, IndexError, ValueError):",
            "            continue",
            "    return table",
            "def _self_ancestors(table):",
            "    anc = set()",
            "    cur = os.getpid()",
            "    while cur > 1 and cur not in anc:",
            "        anc.add(cur)",
            "        entry = table.get(cur)",
            "        if not entry:",
            "            break",
            "        cur = entry[1]",
            "    return anc",
            "token_bytes = (f'OLYMPUS_AGENT_RUN_TOKEN={run_token}'.encode('utf-8') "
            "if run_token else b'')",
            "def _has_token(pid):",
            "    if not token_bytes:",
            "        return False",
            "    try:",
            "        env_raw = open(f'/proc/{pid}/environ', 'rb').read()",
            "        return token_bytes in env_raw.split(b'\\0')",
            "    except OSError:",
            "        return False",
            "known_pids = set()",
            "known_pgids = set()",
            "if pgid > 1:",
            "    known_pids.add(pgid)",
            "    known_pgids.add(pgid)",
            "def _discover_targets(table):",
            "    protected_pids = exclude_pids | _self_ancestors(table)",
            "    protected_pgids = {1}",
            "    for pp in protected_pids:",
            "        if pp in table:",
            "            protected_pgids.add(table[pp][2])",
            "    seeds = set()",
            "    for pid, (state, ppid, pgrp, sid) in table.items():",
            "        if pid in protected_pids or state in ('Z', 'X', 'x'):",
            "            continue",
            "        if pid in known_pids or pgrp in known_pgids or (pgid > 1 and sid == pgid):",
            "            seeds.add(pid)",
            "        elif _has_token(pid):",
            "            seeds.add(pid)",
            "    changed = True",
            "    while changed:",
            "        changed = False",
            "        for pid, (state, ppid, pgrp, sid) in table.items():",
            "            if pid in seeds or pid in protected_pids or state in ('Z', 'X', 'x'):",
            "                continue",
            "            if ppid in seeds:",
            "                seeds.add(pid)",
            "                changed = True",
            "    known_pids.update(seeds)",
            "    pgids = set()",
            "    for pid in seeds:",
            "        entry = table.get(pid)",
            "        if entry and entry[2] > 1 and entry[2] not in protected_pgids:",
            "            pgids.add(entry[2])",
            "            known_pgids.add(entry[2])",
            "    return seeds, pgids, protected_pids, protected_pgids",
            "def _alive_without_proc(gid):",
            "    if gid <= 1:",
            "        return False",
            "    for fn in (os.killpg, os.kill):",
            "        try:",
            "            fn(gid, 0)",
            "            return True",
            "        except ProcessLookupError:",
            "            continue",
            "        except PermissionError:",
            "            return True",
            "        except OSError as exc:",
            "            if exc.errno == errno.ESRCH:",
            "                continue",
            "            return True",
            "    return False",
            "def _signal_targets(sig):",
            "    if os.path.isdir('/proc'):",
            "        table = _read_proc_table()",
            "        seeds, pgids, protected_pids, protected_pgids = _discover_targets(table)",
            "        for gid in sorted(pgids | (known_pgids - protected_pgids)):",
            "            if gid > 1 and gid not in protected_pgids:",
            "                try:",
            "                    os.killpg(gid, sig)",
            "                except OSError:",
            "                    pass",
            "        for pid in sorted(seeds | (known_pids - protected_pids)):",
            "            if pid > 1 and pid not in protected_pids:",
            "                try:",
            "                    os.kill(pid, sig)",
            "                except OSError:",
            "                    pass",
            "        return",
            "    if pgid > 1:",
            "        for fn in (os.killpg, os.kill):",
            "            try:",
            "                fn(pgid, sig)",
            "            except OSError:",
            "                pass",
            "def _any_alive():",
            "    if os.path.isdir('/proc'):",
            "        table = _read_proc_table()",
            "        seeds, _, _, _ = _discover_targets(table)",
            "        return bool(seeds)",
            "    return _alive_without_proc(pgid)",
            "for sig in (signal.SIGTERM, signal.SIGKILL):",
            "    _signal_targets(sig)",
            "    for _ in range(10):",
            "        if not _any_alive():",
            "            print('TERMINATED')",
            "            raise SystemExit(0)",
            "        time.sleep(0.2)",
            "print('STILL_ALIVE')",
            "raise SystemExit(1)",
        ]
    )
    return "\n".join(
        [
            "set +e",
            "PY=''",
            "for _cand in python3 python /opt/olympus/venv/bin/python "
            "/tmp/olympus-venv/bin/python; do",
            '  if command -v "$_cand" >/dev/null 2>&1 || [ -x "$_cand" ]; then',
            '    PY="$_cand"; break',
            "  fi",
            "done",
            'if [ -n "$PY" ]; then',
            f'  "$PY" - {quoted} {q_token} {q_exclude} <<\'OLYMPUS_TERM_PGID_EOF\'',
            py_script,
            "OLYMPUS_TERM_PGID_EOF",
            "  exit $?",
            "fi",
            f"if [ ! -f {quoted} ]; then echo TERMINATED_NO_PGID; exit 0; fi",
            f"PGID=$(cat {quoted} 2>/dev/null | tr -dc '0-9')",
            'if [ -z "$PGID" ]; then echo TERMINATED_EMPTY_PGID; exit 0; fi',
            'kill -TERM -"$PGID" "$PGID" 2>/dev/null || true',
            "sleep 0.5",
            'kill -KILL -"$PGID" "$PGID" 2>/dev/null || true',
            "sleep 0.5",
            "if [ -d /proc ]; then",
            "  ALIVE=0",
            "  for _st in /proc/[0-9]*/stat; do",
            '    [ -r "$_st" ] || continue',
            '    _pid=${_st#/proc/}; _pid=${_pid%/stat}',
            '    _line=$(cat "$_st" 2>/dev/null) || continue',
            '    _rest=${_line##*) }',
            '    set -- $_rest',
            '    _state=$1; _pgrp=$3',
            '    if [ "$_pid" = "$PGID" ] || [ "$_pgrp" = "$PGID" ]; then',
            '      case "$_state" in Z|X|x) ;; *) ALIVE=1; break ;; esac',
            "    fi",
            "  done",
            '  if [ "$ALIVE" -eq 0 ]; then echo TERMINATED; exit 0; fi',
            "  echo STILL_ALIVE; exit 1",
            "fi",
            'if ! kill -0 -"$PGID" 2>/dev/null && ! kill -0 "$PGID" 2>/dev/null; then',
            "  echo TERMINATED; exit 0",
            "fi",
            "echo STILL_ALIVE; exit 1",
        ]
    )


def parse_reward_text(text: str | None) -> float | None:
    """Strictly parse a single finite numeric reward from ``reward.txt``."""
    if text is None:
        return None
    stripped = text.strip()
    if not stripped or not _STRICT_FLOAT_RE.fullmatch(stripped):
        return None
    try:
        value = float(stripped)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def classify_failure(
    *,
    resolved: bool,
    status: str,
    patch_lines: int,
    timed_out: bool,
    infra_error: bool,
    verifier_status: str = "ok",
    stalled: bool = False,
) -> str:
    if infra_error:
        return "infra_error"
    if stalled or status == "stalled":
        return "stalled"
    if timed_out or status == "timeout":
        return "timeout"
    if verifier_status == "timeout":
        return "verifier_timeout"
    if verifier_status != "ok":
        return "verifier_error"
    if resolved:
        return "passed"
    if status == "needs_input":
        return "needs_input"
    if status == "failed":
        return "agent_failed"
    if patch_lines == 0:
        return "empty_patch"
    return "verifier_failed"


def _last_trace_node(trace: Sequence[Mapping[str, Any]]) -> str:
    for event in reversed(trace):
        summary = event.get("summary")
        if isinstance(summary, Mapping):
            node = summary.get("node") or summary.get("node_name")
            if node:
                return f"{node} ({event.get('event_type', '')})"
    for event in reversed(trace):
        etype = str(event.get("event_type") or "")
        if etype and not etype.startswith("session."):
            stage = str(event.get("stage") or "")
            return f"{stage}:{etype}" if stage else etype
    for event in reversed(trace):
        etype = str(event.get("event_type") or "")
        if etype:
            stage = str(event.get("stage") or "")
            return f"{stage}:{etype}" if stage else etype
    return ""


def _parse_discovered_repo(stdout: str | None) -> str | None:
    if not stdout:
        return None
    matches = re.findall(r"^OLYMPUS_REPO=(.+)$", stdout, flags=re.MULTILINE)
    if matches:
        candidate = matches[-1].strip()
        if candidate.startswith("/"):
            return candidate
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith("/") and stripped != "/":
            return stripped
    return None


def _is_inline_json_object(raw: str) -> bool:
    stripped = raw.strip()
    if not stripped.startswith("{"):
        return False
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return False
    return isinstance(parsed, dict)


class DockerWorkflowContainer:
    """Long-lived local Docker container for running one workflow trial + verifier."""

    def __init__(self, *, name: str, image: str, cli: DockerCli | None = None) -> None:
        self.container_id = name
        self.image = image
        self._cli = cli or DockerCli()

    @classmethod
    async def _await_task_uncancelled(cls, task: asyncio.Task[Any]) -> Any:
        while not task.done():
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                continue
        return task.result()

    @classmethod
    async def _force_remove_by_name(cls, docker: DockerCli, container: str) -> None:
        rm_task = asyncio.create_task(docker.arun(["rm", "-f", container], timeout=60))
        try:
            proc = await cls._await_task_uncancelled(rm_task)
        except Exception as exc:
            log.warning("failed to remove container %s: %s", container, exc)
            return
        if proc.returncode != 0:
            stderr = (proc.stderr or "").lower()
            if "no such container" not in stderr:
                log.warning(
                    "docker rm -f %s returned %s: %s",
                    container,
                    proc.returncode,
                    (proc.stderr or proc.stdout).strip(),
                )

    @classmethod
    async def create(
        cls,
        *,
        image: str,
        name: str | None = None,
        envs: Mapping[str, str] | None = None,
        mounts: Sequence[tuple[Path, str, bool]] = (),
        network: str | None = DEFAULT_NETWORK_MODE,
        cli: DockerCli | None = None,
        ready_timeout_sec: float = 30.0,
    ) -> DockerWorkflowContainer:
        docker = cli or DockerCli()
        container = name or f"olympus-eval-{uuid.uuid4().hex[:12]}"
        args = ["run", "-d", "--name", container]
        docker_network = resolve_docker_network_arg(network)
        if docker_network:
            args.extend(["--network", docker_network])
        for host_path, container_path, read_only in mounts:
            spec = f"{host_path}:{container_path}" + (":ro" if read_only else "")
            args.extend(["-v", spec])
        env_file = _write_env_file(envs or {})
        if env_file is not None:
            args.extend(["--env-file", env_file])
        args.extend(["--entrypoint", "/bin/sh", image, "-c", "sleep infinity"])

        state_lock = threading.Lock()
        state = {"started": False, "cancelled": False}
        run_done = threading.Event()

        def _run_sync() -> subprocess.CompletedProcess[str] | None:
            with state_lock:
                if state["cancelled"]:
                    run_done.set()
                    return None
                state["started"] = True
            try:
                return docker.run(args, timeout=180)
            finally:
                run_done.set()

        run_task = asyncio.create_task(asyncio.to_thread(_run_sync))
        try:
            proc = await run_task
        except BaseException:
            with state_lock:
                state["cancelled"] = True
                should_wait = state["started"]
            if should_wait:
                while not run_done.is_set():
                    try:
                        await asyncio.shield(asyncio.to_thread(run_done.wait, 0.2))
                    except asyncio.CancelledError:
                        continue
                    except BaseException:
                        break
                await cls._force_remove_by_name(docker, container)
            raise
        finally:
            if env_file is not None:
                with suppress(OSError):
                    os.unlink(env_file)

        if proc is None or proc.returncode != 0:
            await cls._force_remove_by_name(docker, container)
            detail = (proc.stderr or proc.stdout or "").strip()[-1200:] if proc else "cancelled"
            raise RuntimeError(f"docker run failed for {image!r}: {detail}")

        instance = cls(name=container, image=image, cli=docker)
        try:
            deadline = time.monotonic() + ready_timeout_sec
            while True:
                probe = await docker.arun(["exec", container, "/bin/sh", "-c", "true"], timeout=15)
                if probe.returncode == 0:
                    return instance
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"container {container!r} did not become ready within "
                        f"{ready_timeout_sec:.0f}s"
                    )
                await asyncio.sleep(0.5)
        except BaseException:
            await cls._force_remove_by_name(docker, container)
            raise

    async def exec(
        self,
        cmd: str,
        *,
        timeout: float | None,
        cwd: str | None = None,
        shell: str = "/bin/bash",
    ) -> CmdResult:
        args = ["exec"]
        if cwd:
            args.extend(["-w", cwd])
        args.extend([self.container_id, shell, "-c", cmd])
        try:
            proc = await self._cli.arun(args, timeout=timeout)
        except subprocess.TimeoutExpired:
            timeout_label = f"{timeout:.0f}s" if timeout is not None else "unknown"
            return CmdResult(
                stdout="",
                stderr=f"docker exec timed out after {timeout_label}",
                exit_code=124,
            )
        return CmdResult(
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
            exit_code=proc.returncode,
        )

    async def exec_monitored(
        self,
        cmd: str,
        *,
        timeout: float | None,
        cwd: str | None = None,
        shell: str = "/bin/bash",
        live_state: _LiveStreamState | None = None,
    ) -> CmdResult:
        """Execute a command while streaming live stdout/stderr bytes when using real docker."""
        if live_state is None or self._cli._runner is not subprocess.run:
            return await self.exec(cmd, timeout=timeout, cwd=cwd, shell=shell)
        args = ["exec"]
        if cwd:
            args.extend(["-w", cwd])
        args.extend([self.container_id, shell, "-c", cmd])
        proc = await asyncio.create_subprocess_exec(
            self._cli.binary,
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        live_state.bind_process(proc)
        stdout_parts: list[bytes] = []
        stderr_parts: list[bytes] = []

        async def _drain(
            stream: asyncio.StreamReader | None,
            sink: list[bytes],
            kind: Literal["stdout", "stderr"],
        ) -> None:
            if stream is None:
                return
            while True:
                chunk = await stream.read(65536)
                if not chunk:
                    break
                sink.append(chunk)
                live_state.record_chunk(stream=kind, data=chunk)

        readers = asyncio.gather(
            _drain(proc.stdout, stdout_parts, "stdout"),
            _drain(proc.stderr, stderr_parts, "stderr"),
        )
        try:
            if timeout is not None:
                await asyncio.wait_for(asyncio.gather(proc.wait(), readers), timeout=timeout)
            else:
                await asyncio.gather(proc.wait(), readers)
        except TimeoutError:
            await live_state.terminate_host_process()
            with suppress(BaseException):
                await asyncio.wait_for(readers, timeout=2.0)
            timeout_label = f"{timeout:.0f}s" if timeout is not None else "unknown"
            stderr_so_far = b"".join(stderr_parts).decode("utf-8", errors="replace")
            timeout_note = f"docker exec timed out after {timeout_label}"
            combined_err = (
                f"{stderr_so_far}\n{timeout_note}" if stderr_so_far.strip() else timeout_note
            )
            return CmdResult(
                stdout=b"".join(stdout_parts).decode("utf-8", errors="replace"),
                stderr=combined_err,
                exit_code=124,
            )
        except asyncio.CancelledError:
            await live_state.terminate_host_process()
            readers.cancel()
            with suppress(BaseException):
                await readers
            raise

        return CmdResult(
            stdout=b"".join(stdout_parts).decode("utf-8", errors="replace"),
            stderr=b"".join(stderr_parts).decode("utf-8", errors="replace"),
            exit_code=proc.returncode if proc.returncode is not None else 1,
        )

    async def copy_bytes(self, container_path: str, payload: bytes | str) -> None:
        target_dir = posixpath.dirname(container_path) or "/"
        mk = await self.exec(
            f"mkdir -p {shlex.quote(target_dir)}", timeout=30, shell="/bin/sh"
        )
        if mk.exit_code != 0:
            raise RuntimeError(f"failed to create {target_dir}: {mk.stderr or mk.stdout}")
        raw = payload.encode("utf-8") if isinstance(payload, str) else payload
        fd, temp_path = tempfile.mkstemp(prefix="olympus-eval-cp-")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(raw)
            proc = await self._cli.arun(
                ["cp", temp_path, f"{self.container_id}:{container_path}"], timeout=120
            )
        finally:
            with suppress(OSError):
                os.unlink(temp_path)
        if proc.returncode != 0:
            raise RuntimeError(
                f"docker cp to {container_path} failed: {(proc.stderr or proc.stdout).strip()}"
            )

    async def copy_host_path(self, host_path: Path, container_path: str) -> None:
        proc = await self._cli.arun(
            ["cp", str(host_path), f"{self.container_id}:{container_path}"], timeout=180
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"docker cp {host_path} -> {container_path} failed: "
                f"{(proc.stderr or proc.stdout).strip()}"
            )

    async def copy_from_container(self, container_path: str, host_path: Path) -> None:
        proc = await self._cli.arun(
            ["cp", f"{self.container_id}:{container_path}", str(host_path)], timeout=180
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"docker cp {container_path} -> {host_path} failed: "
                f"{(proc.stderr or proc.stdout).strip()}"
            )

    async def kill(self) -> None:
        try:
            proc = await asyncio.shield(self._cli.arun(["rm", "-f", self.container_id], timeout=60))
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"docker rm -f {self.container_id} timed out") from exc
        if proc.returncode != 0:
            stderr = (proc.stderr or "").lower()
            if "no such container" not in stderr:
                detail = (proc.stderr or proc.stdout).strip()
                raise RuntimeError(f"docker rm -f {self.container_id} failed: {detail}")


class DockerWorkflowEvaluator:
    """Runs Olympus workflow arms inside local Docker benchmark containers."""

    def __init__(
        self,
        options: EvalRunOptions,
        *,
        cli: DockerCli | None = None,
    ) -> None:
        self.options = options
        self.cli = cli or DockerCli()
        self._archive_path: Path | None = None
        self._archive_sha256: str | None = None
        self._image_lock = threading.Lock()
        self._image_tag_locks: dict[str, threading.Lock] = {}
        self._rebuilt_tags: set[str] = set()
        self._legacy_tag_owners: dict[str, str] = {}
        self._ambiguous_legacy_tags: set[str] = set()
        self._known_secrets = extract_known_secrets(
            providers_file=options.providers_file,
            extra_envs=options.extra_envs,
        )

    def _ensure_source_archive(self) -> tuple[Path, str]:
        if (
            self._archive_path is None
            or self._archive_sha256 is None
            or not self._archive_path.is_file()
        ):
            self.options.output_dir.mkdir(parents=True, exist_ok=True)
            archive = self.options.output_dir / ".olympus-src.tar.gz"
            stage_source_archive(self.options.source_root, archive)
            self._archive_path = archive
            self._archive_sha256 = _source_tree_digest(self.options.source_root)
        return self._archive_path, self._archive_sha256

    def _trial_dir(self, task: DockerBenchmarkTask, arm: WorkflowArmSpec) -> Path:
        return self.options.output_dir / "trials" / _slug(task.task_id) / _slug(arm.label)

    def _validate_unique_trial_dirs(
        self,
        tasks: Sequence[DockerBenchmarkTask],
        arms: Sequence[WorkflowArmSpec],
    ) -> None:
        seen: dict[Path, tuple[str, str]] = {}
        for task in tasks:
            for arm in arms:
                path = self._trial_dir(task, arm)
                key = (task.task_id, arm.label)
                if path in seen and seen[path] != key:
                    raise ValueError(
                        f"artifact directory collision at {path} between {seen[path]} and {key}"
                    )
                seen[path] = key

    def _resolved_proxy_envs(self) -> dict[str, str]:
        """Compute forwarded host proxy env vars with consistent NO_PROXY/no_proxy."""
        resolved: dict[str, str] = {}
        explicit_lower = {k.lower() for k in self.options.extra_envs}
        network_mode = (self.options.network or "").strip().lower()
        if network_mode in ("isolated", "none"):
            for proxy_key in _PROXY_ENV_KEYS:
                if proxy_key.lower() not in explicit_lower:
                    resolved[proxy_key] = ""
            if "no_proxy" not in explicit_lower:
                resolved["NO_PROXY"] = "127.0.0.1,localhost,::1"
                resolved["no_proxy"] = "127.0.0.1,localhost,::1"
            return resolved
        forward_active = self.options.forward_host_proxy and network_mode == "host"
        if forward_active:
            for proxy_key in _PROXY_ENV_KEYS:
                if proxy_key.lower() in explicit_lower:
                    continue
                proxy_val = os.environ.get(proxy_key)
                if proxy_val:
                    resolved[proxy_key] = proxy_val

        has_any_proxy = bool(resolved) or any(
            k.lower() in ("http_proxy", "https_proxy", "all_proxy") and str(v).strip()
            for k, v in self.options.extra_envs.items()
        )
        has_explicit_no_proxy = "no_proxy" in explicit_lower
        merged_no_proxy: list[str] = []
        if has_explicit_no_proxy:
            for k, v in self.options.extra_envs.items():
                if k.lower() == "no_proxy":
                    for item in str(v).split(","):
                        cleaned = item.strip()
                        if cleaned and cleaned not in merged_no_proxy:
                            merged_no_proxy.append(cleaned)
        elif forward_active:
            for key in ("NO_PROXY", "no_proxy"):
                raw = os.environ.get(key) or ""
                for item in raw.split(","):
                    cleaned = item.strip()
                    if cleaned and cleaned not in merged_no_proxy:
                        merged_no_proxy.append(cleaned)
        if has_any_proxy or merged_no_proxy or has_explicit_no_proxy:
            if has_any_proxy or (forward_active and merged_no_proxy):
                for local_entry in ("127.0.0.1", "localhost"):
                    if local_entry not in merged_no_proxy:
                        merged_no_proxy.append(local_entry)
            combined = ",".join(merged_no_proxy)
            resolved["NO_PROXY"] = combined
            resolved["no_proxy"] = combined
        return resolved

    def _inspect_local_image_id(self, image_ref: str) -> str:
        with suppress(subprocess.TimeoutExpired, OSError):
            proc = self.cli.run(
                ["image", "inspect", "--format", "{{.Id}}", image_ref],
                timeout=20,
            )
            if proc.returncode == 0:
                image_id = (proc.stdout or "").strip()
                if image_id:
                    return image_id
        return ""

    @staticmethod
    def _configured_task_image(task: DockerBenchmarkTask) -> str:
        configured = (task.docker_image or "").strip()
        if configured:
            return configured
        task_toml = task.task_dir.expanduser().resolve() / "task.toml"
        if task_toml.is_file():
            with suppress(OSError, tomllib.TOMLDecodeError):
                config = tomllib.loads(task_toml.read_text(encoding="utf-8"))
                toml_image = (config.get("environment") or {}).get("docker_image")
                if isinstance(toml_image, str) and toml_image.strip():
                    return toml_image.strip()
        return ""

    def _mark_ambiguous_legacy_tags(self, tasks: Sequence[DockerBenchmarkTask]) -> None:
        """Disable legacy tag fallback when multiple tasks collide with different contexts."""
        seen: dict[str, str] = {}
        ambiguous: set[str] = set()
        for task in tasks:
            if self._configured_task_image(task):
                continue
            resolved_dir = task.task_dir.expanduser().resolve()
            dockerfile_path = resolved_dir / "environment" / "Dockerfile"
            if not dockerfile_path.is_file():
                continue
            legacy_tag = f"olympus-judge-{_judge_slug(resolved_dir.name)}:local"
            env_digest = _environment_context_digest(dockerfile_path.parent)
            prev = seen.get(legacy_tag)
            if prev is not None and prev != env_digest:
                ambiguous.add(legacy_tag)
            else:
                seen[legacy_tag] = env_digest
        if ambiguous:
            with self._image_lock:
                self._ambiguous_legacy_tags.update(ambiguous)

    @staticmethod
    def _has_colliding_sibling_context(
        resolved_dir: Path, slug: str, env_digest: str
    ) -> bool:
        """Return True if a sibling task dir shares ``slug`` with a different build context."""
        parent = resolved_dir.parent
        with suppress(OSError):
            for sibling in parent.iterdir():
                if not sibling.is_dir() or sibling.resolve() == resolved_dir:
                    continue
                if _judge_slug(sibling.name) != slug:
                    continue
                sib_dockerfile = sibling / "environment" / "Dockerfile"
                if not sib_dockerfile.is_file():
                    continue
                if _environment_context_digest(sib_dockerfile.parent) != env_digest:
                    return True
        return False

    def _resolve_task_image(self, task: DockerBenchmarkTask) -> tuple[str, str]:
        """Resolve task image and live image ID, reusing cached local images by default."""
        configured = self._configured_task_image(task)
        if configured:
            return configured, self._inspect_local_image_id(configured)
        resolved_dir = task.task_dir.expanduser().resolve()
        dockerfile_path = resolved_dir / "environment" / "Dockerfile"
        if not dockerfile_path.is_file():
            image = task_docker_image(
                resolved_dir,
                image=None,
                build=self.options.build_missing_images,
                cli=self.cli,
            )
            return image, self._inspect_local_image_id(image)
        env_digest = _environment_context_digest(dockerfile_path.parent)
        slug = _judge_slug(resolved_dir.name)
        content_tag = f"olympus-judge-{slug}:local-{env_digest[:12]}"
        legacy_tag = f"olympus-judge-{slug}:local"
        sibling_collision = (
            not self.options.rebuild_images
            and self._has_colliding_sibling_context(resolved_dir, slug, env_digest)
        )
        with self._image_lock:
            if sibling_collision:
                self._ambiguous_legacy_tags.add(legacy_tag)
            tag_lock = self._image_tag_locks.setdefault(content_tag, threading.Lock())
        with tag_lock:
            with self._image_lock:
                already_rebuilt = content_tag in self._rebuilt_tags
                legacy_allowed = (
                    not self.options.rebuild_images
                    and legacy_tag not in self._ambiguous_legacy_tags
                    and self._legacy_tag_owners.get(legacy_tag) in (None, env_digest)
                )
            should_reuse = (not self.options.rebuild_images) or already_rebuilt
            if should_reuse:
                existing_id = self._inspect_local_image_id(content_tag)
                if existing_id:
                    return content_tag, existing_id
                if legacy_allowed:
                    legacy_id = self._inspect_local_image_id(legacy_tag)
                    if legacy_id:
                        with self._image_lock:
                            owner = self._legacy_tag_owners.get(legacy_tag)
                            if owner in (None, env_digest) and (
                                legacy_tag not in self._ambiguous_legacy_tags
                            ):
                                self._legacy_tag_owners[legacy_tag] = env_digest
                                return legacy_tag, legacy_id
            image = task_docker_image(
                resolved_dir,
                image=None,
                tag=content_tag,
                build=self.options.build_missing_images,
                cli=self.cli,
            )
            built_id = self._inspect_local_image_id(image)
            if self.options.rebuild_images:
                with self._image_lock:
                    self._rebuilt_tags.add(content_tag)
            return image, built_id

    def _trial_fingerprint(
        self,
        task: DockerBenchmarkTask,
        arm: WorkflowArmSpec,
        *,
        source_digest: str,
        image: str,
        image_id: str = "",
        gateway_digest: str = "",
        skills_digest: str = "",
    ) -> str:
        host_pi_version = ""
        host_pi_paths: dict[str, str] = {}
        if self.options.host_pi_layout is not None and self.options.pi_bundle is None:
            layout = self.options.host_pi_layout
            host_pi_paths = {
                "pi_bin_dir": str(layout.pi_bin_dir.expanduser().resolve()),
                "pi_exec_name": layout.pi_exec_name,
                "node_bin_dir": str(layout.node_bin_dir.expanduser().resolve()),
                "pi_install_dir": (
                    str(layout.pi_install_dir.expanduser().resolve())
                    if layout.pi_install_dir is not None
                    else ""
                ),
            }
            if layout.pi_install_dir is not None:
                ver_file = layout.pi_install_dir / "current-version"
                with suppress(OSError):
                    if ver_file.is_file():
                        host_pi_version = ver_file.read_text(encoding="utf-8").strip()
        proxy_envs = self._resolved_proxy_envs()
        is_bare = arm.is_bare_pi
        payload: dict[str, Any] = {
            "task_id": task.task_id,
            "task_digest": _task_content_digest(task),
            "image": image,
            "image_id": image_id,
            "environment_digest": _environment_context_digest(task.task_dir / "environment"),
            "source_digest": "" if is_bare else source_digest,
            "arm_runner": arm.runner,
            "pure_pi_runner_version": _PURE_PI_RUNNER_VERSION if is_bare else "",
            "pure_pi_gateway_digest": gateway_digest if is_bare else "",
            "providers_digest": _providers_config_digest(self.options.providers_file),
            "effective_model": self._resolve_effective_model(arm),
            "hillclimb_digest": "" if is_bare else _hillclimb_content_digest(task, arm),
            "allow_unsandboxed_repro": False if is_bare else self.options.allow_unsandboxed_repro,
            "network": self.options.network,
            "strip_git_history": self.options.strip_git_history,
            "gateway_ports": list(self.options.gateway_ports),
            "stall_check_interval_sec": self.options.stall_check_interval_sec,
            "stall_idle_threshold_sec": self.options.stall_idle_threshold_sec,
            "stall_repeat_error_threshold": self.options.stall_repeat_error_threshold,
            "forward_host_proxy": self.options.forward_host_proxy,
            "proxy_envs_digest": hashlib.sha256(
                json.dumps(proxy_envs, sort_keys=True, ensure_ascii=True).encode("utf-8")
            ).hexdigest(),
            "host_uv_enabled": (
                False if is_bare else bool(self.options.uv_bin and self.options.uv_bin.is_file())
            ),
            "opencode_bin": (
                ""
                if is_bare
                else (
                    str(self.options.opencode_bin.expanduser().resolve())
                    if (self.options.opencode_bin and self.options.opencode_bin.is_file())
                    else ""
                )
            ),
            "arm_needs_pi": _arm_needs_pi(arm, self.options.extra_envs),
            "arm_requires_pi": _arm_requires_pi(arm, self.options.extra_envs),
            "host_pi_enabled": (
                self.options.host_pi_layout is not None and self.options.pi_bundle is None
            ),
            "host_pi_paths": host_pi_paths,
            "host_pi_version": host_pi_version,
            "pi_bundle_digest": (
                _file_sha256(self.options.pi_bundle)
                if (self.options.pi_bundle and self.options.pi_bundle.is_file())
                else ""
            ),
            "pi_package": self.options.pi_package,
            "install_pi_fallback": self.options.install_pi_fallback,
            "extra_envs_digest": hashlib.sha256(
                json.dumps(dict(self.options.extra_envs), sort_keys=True, ensure_ascii=True).encode(
                    "utf-8"
                )
            ).hexdigest(),
            "arm": asdict(arm),
            "agent_timeout": (
                "unlimited"
                if (resolved_timeout := self._resolve_agent_timeout(task)) == 0.0
                else resolved_timeout
            ),
            "verifier_timeout": (
                self.options.verifier_timeout_override_sec
                if self.options.verifier_timeout_override_sec is not None
                else task.verifier_timeout_sec
            ),
        }
        if arm.uses_pstack_skills:
            payload["pstack_skills_digest"] = skills_digest
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def _resolve_agent_timeout(self, task: DockerBenchmarkTask) -> float:
        raw = (
            self.options.agent_timeout_override_sec
            if self.options.agent_timeout_override_sec is not None
            else task.agent_timeout_sec
        )
        return validate_agent_timeout(raw, name="agent_timeout")

    def _resolve_effective_model(
        self,
        arm: WorkflowArmSpec,
        envelope: SessionEnvelopeView | None = None,
    ) -> str:
        if arm.is_bare_pi and envelope is not None:
            raw_model = envelope.raw.get("model")
            if isinstance(raw_model, str) and raw_model.strip():
                return raw_model.strip()
        if arm.model:
            return arm.model
        if envelope is not None:
            raw = envelope.raw
            for key in ("model", "primary_model"):
                val = raw.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
        inferred = _resolve_default_model_from_providers(self.options.providers_file, arm.provider)
        return inferred or ""

    def _resolve_pricing(
        self,
        model: str | None,
        *,
        fallback_model: str | None = None,
        provider: str | None = None,
    ) -> ModelPricing | None:
        pricing_table = self.options.pricing_by_model
        if not pricing_table:
            return None
        provider_clean = (provider or "").strip()
        raw_candidates: list[str] = []
        exact_candidates: list[str] = []
        for raw in (model, fallback_model):
            cleaned = (raw or "").strip()
            if not cleaned:
                continue
            if cleaned not in raw_candidates:
                raw_candidates.append(cleaned)
            if cleaned not in exact_candidates:
                exact_candidates.append(cleaned)
            if provider_clean and not cleaned.startswith(f"{provider_clean}/"):
                prefixed = f"{provider_clean}/{cleaned}"
                if prefixed not in exact_candidates:
                    exact_candidates.append(prefixed)
            if provider_clean:
                if cleaned.startswith(f"{provider_clean}/"):
                    stripped = cleaned[len(provider_clean) + 1 :]
                    if stripped and stripped not in exact_candidates:
                        exact_candidates.append(stripped)
            elif cleaned.count("/") == 1:
                # Preserve legacy ``provider/model -> model`` lookup only for single-slash IDs.
                bare_first = cleaned.split("/", 1)[-1]
                if bare_first and bare_first not in exact_candidates:
                    exact_candidates.append(bare_first)
        for cand in exact_candidates:
            if cand in pricing_table:
                return pricing_table[cand]
        for cand in raw_candidates:
            matches = [
                price
                for key, price in pricing_table.items()
                if "/" in key and key.split("/", 1)[-1] == cand
            ]
            if len(matches) == 1:
                return matches[0]
        return None

    async def _discover_workspace(self, container: DockerWorkflowContainer) -> str:
        probe = await container.exec(
            build_repo_discovery_command() + "\n",
            timeout=30,
            shell="/bin/sh",
        )
        candidate = _parse_discovered_repo(probe.stdout)
        if not candidate:
            fallback = await container.exec(
                'for d in /app /testbed /workspace/repo /workspace; do '
                'if [ -d "$d/.git" ] || [ -f "$d/.git" ]; then '
                'echo "OLYMPUS_REPO=$d"; exit 0; fi; done',
                timeout=30,
                shell="/bin/sh",
            )
            candidate = _parse_discovered_repo(fallback.stdout)
        if not candidate:
            raise RuntimeError("could not discover a valid git repository inside container")
        verify = await container.exec(
            'git -c safe.directory="$PWD" rev-parse --is-inside-work-tree 2>/dev/null',
            timeout=20,
            cwd=candidate,
            shell="/bin/sh",
        )
        if verify.exit_code != 0 or verify.stdout.strip() != "true":
            raise RuntimeError(f"discovered workspace {candidate!r} is not a git work tree")
        return candidate

    async def _install_olympus(
        self,
        container: DockerWorkflowContainer,
        archive_path: Path,
    ) -> str:
        await container.copy_host_path(archive_path, DEFAULT_ARCHIVE_CONTAINER_PATH)
        install_cmd = "\n".join(
            [
                "set -eu",
                "rm -rf /tmp/olympus-src && mkdir -p /tmp/olympus-src",
                f"tar -xzf {shlex.quote(DEFAULT_ARCHIVE_CONTAINER_PATH)} -C /tmp/olympus-src",
                "export UV_LINK_MODE=copy",
                f"if {shlex.quote(DEFAULT_HOST_UV_CONTAINER_PATH)} --version >/dev/null 2>&1; "
                'then export PATH="/opt/olympus-host-bin:$PATH"; fi',
                build_install_script(install_target="/tmp/olympus-src", olympus_bin="olympus"),
            ]
        )
        outcome = await container.exec(
            install_cmd,
            timeout=self.options.setup_timeout_sec,
            shell="/bin/sh",
        )
        if outcome.exit_code != 0:
            combined = "\n".join(
                part for part in (outcome.stderr.strip(), outcome.stdout.strip()) if part
            )
            detail = _tail(_redact_text(combined, self._known_secrets)) or "(no output)"
            raise RuntimeError(
                f"failed to install olympus in container (exit={outcome.exit_code}): {detail}"
            )
        lines = [line.strip() for line in outcome.stdout.splitlines() if line.strip()]
        for line in reversed(lines):
            if line.endswith("/olympus") or line == "olympus":
                return line
        return "olympus"

    async def _provision_pi(self, container: DockerWorkflowContainer) -> str:
        """Ensure a working external Pi CLI exists inside ``container`` and return its path."""
        host_layout = self.options.host_pi_layout
        host_pi_exec = (
            f"{DEFAULT_HOST_PI_BIN_DIR_CONTAINER_PATH}/{host_layout.pi_exec_name}"
            if host_layout is not None
            else ""
        )
        has_bundle = self.options.pi_bundle is not None
        if has_bundle:
            bundle_path = self.options.pi_bundle.expanduser().resolve()  # type: ignore[union-attr]
            if not bundle_path.is_file():
                raise FileNotFoundError(f"Pi bundle not found: {bundle_path}")
            await container.copy_host_path(
                bundle_path,
                DEFAULT_PI_BUNDLE_CONTAINER_PATH,
            )

        lines: list[str] = [
            _PI_PROVISION_MARKER,
            "set -eu",
            'PI_BIN=""',
            "check_pi() {",
            '  cand="$1"',
            '  [ -x "$cand" ] || return 1',
            '  "$cand" --version >/dev/null 2>&1 || return 1',
            '  help_out=$("$cand" --help 2>&1) || return 1',
            '  printf "%s\\n" "$help_out" | grep -E -- "--mode" '
            "| grep -Eq '(^|[^[:alnum:]_.-])json([^[:alnum:]_.-]|$)' || return 1",
            "}",
        ]
        if has_bundle:
            q_bundle = shlex.quote(DEFAULT_PI_BUNDLE_CONTAINER_PATH)
            lines.extend(
                [
                    "PI_DIR=/opt/olympus-pi",
                    'if ! mkdir -p "$PI_DIR" 2>/dev/null || [ ! -w "$PI_DIR" ]; then '
                    'PI_DIR=/tmp/olympus-pi; mkdir -p "$PI_DIR"; fi',
                    f'tar -xzf {q_bundle} -C "$PI_DIR"',
                    f"rm -f {q_bundle}",
                    'PI_BIN="$PI_DIR/bin/pi"',
                    'chmod 755 "$PI_BIN"',
                ]
            )
        else:
            lines.extend(
                [
                    # 1. Reuse a working pre-installed Pi CLI in the image if present.
                    'if command -v pi >/dev/null 2>&1 && check_pi "$(command -v pi)"; then',
                    "  PI_BIN=$(command -v pi)",
                ]
            )
            if (
                host_layout is not None
                and not _dir_exposes_pi_secrets(host_layout.pi_bin_dir)
                and not _dir_exposes_pi_secrets(host_layout.node_bin_dir)
            ):
                q_node = shlex.quote(DEFAULT_HOST_NODE_BIN_DIR_CONTAINER_PATH)
                q_pi = shlex.quote(host_pi_exec)
                q_wrap = shlex.quote(DEFAULT_PI_WRAPPER_CONTAINER_PATH)
                lines.extend(
                    [
                        # 2. Probe read-only mounted host Node + Pi (glibc-safe check).
                        f'elif PATH={q_node}:"$PATH" node --version >/dev/null 2>&1 '
                        f'&& PATH={q_node}:"$PATH" check_pi {q_pi}; then',
                        f'  mkdir -p "$(dirname {q_wrap})"',
                        f'  printf \'#!/bin/sh\\nexport PATH="%s:$PATH"\\nexec "%s" "$@"\\n\' '
                        f"{q_node} {q_pi} > {q_wrap}",
                        f"  chmod 755 {q_wrap}",
                        f"  PI_BIN={q_wrap}",
                    ]
                )
            if self.options.install_pi_fallback:
                pkg = shlex.quote(self.options.pi_package)
                lines.extend(
                    [
                        "else",
                        "  PI_DIR=/opt/olympus-pi",
                        '  if ! mkdir -p "$PI_DIR" 2>/dev/null || [ ! -w "$PI_DIR" ]; then '
                        'PI_DIR=/tmp/olympus-pi; mkdir -p "$PI_DIR"; fi',
                        '  NODE_BIN=""',
                        '  if command -v node >/dev/null 2>&1 && command -v npm >/dev/null 2>&1 '
                        "&& node -e \"const [a,b]=process.versions.node.split('.').map(Number); "
                        'process.exit(a>22||(a===22&&b>=19)?0:1)" >/dev/null 2>&1; then',
                        '    NODE_BIN=$(dirname "$(command -v node)")',
                        "  elif command -v curl >/dev/null 2>&1; then",
                        "    ARCH=$(uname -m)",
                        '    case "$ARCH" in x86_64|amd64) NARCH=x64;; '
                        'aarch64|arm64) NARCH=arm64;; '
                        '*) echo "unsupported arch: $ARCH" >&2; exit 1;; esac',
                        '    NODE_DIR="$PI_DIR/node"',
                        '    mkdir -p "$NODE_DIR"',
                        "    curl -fsSL --retry 4 --retry-delay 2 --retry-all-errors "
                        '"https://nodejs.org/dist/v22.21.1/node-v22.21.1-linux-${NARCH}.tar.gz" '
                        "-o /tmp/olympus-node.tar.gz",
                        '    tar -xzf /tmp/olympus-node.tar.gz -C "$NODE_DIR" '
                        "--strip-components=1",
                        "    rm -f /tmp/olympus-node.tar.gz",
                        '    NODE_BIN="$NODE_DIR/bin"',
                        "  else",
                        '    echo "no compatible host Pi, bundle, or curl/node available" >&2',
                        "    exit 1",
                        "  fi",
                        '  PATH="$NODE_BIN:$PATH" npm install -g --ignore-scripts '
                        f'--prefix "$PI_DIR" {pkg} >/dev/null',
                        '  WRAP="$PI_DIR/bin/pi-olympus"',
                        '  printf \'#!/bin/sh\\nexport PATH="%s:$PATH"\\n'
                        'exec "%s/bin/pi" "$@"\\n\' "$NODE_BIN" "$PI_DIR" > "$WRAP"',
                        '  chmod 755 "$WRAP"',
                        '  PI_BIN="$WRAP"',
                    ]
                )
            else:
                lines.extend(
                    [
                        "else",
                        '  echo "Pi CLI unavailable and install_pi_fallback disabled" >&2',
                        "  exit 1",
                        "fi",
                    ]
                )
            if self.options.install_pi_fallback:
                lines.append("fi")
        lines.extend(
            [
                'if [ -w /usr/local/bin ] && [ -x "$PI_BIN" ] && '
                '[ "$PI_BIN" != "/usr/local/bin/pi" ]; then',
                '  ln -sf "$PI_BIN" /usr/local/bin/pi',
                "fi",
                'check_pi "$PI_BIN"',
                'echo "OLYMPUS_PI_BIN=$PI_BIN"',
            ]
        )
        outcome = await container.exec(
            "\n".join(lines),
            timeout=self.options.setup_timeout_sec,
            shell="/bin/sh",
        )
        if outcome.exit_code != 0:
            combined = "\n".join(
                part for part in (outcome.stderr.strip(), outcome.stdout.strip()) if part
            )
            detail = _tail(_redact_text(combined, self._known_secrets)) or "(no output)"
            raise RuntimeError(
                f"failed to provision Pi CLI in container (exit={outcome.exit_code}): {detail}"
            )
        for line in reversed(outcome.stdout.splitlines()):
            stripped = line.strip()
            if stripped.startswith("OLYMPUS_PI_BIN="):
                resolved = stripped.split("=", 1)[1].strip()
                if resolved:
                    return resolved
        raise RuntimeError("Pi provisioning succeeded without reporting OLYMPUS_PI_BIN")

    async def _prepare_hillclimb_config(
        self,
        container: DockerWorkflowContainer,
        task: DockerBenchmarkTask,
        arm: WorkflowArmSpec,
    ) -> str | None:
        raw = arm.hillclimb_config
        if raw:
            if _is_inline_json_object(raw):
                await container.copy_bytes(DEFAULT_HILLCLIMB_CONTAINER_PATH, raw)
                return DEFAULT_HILLCLIMB_CONTAINER_PATH
            candidate = Path(raw).expanduser()
            try:
                is_file = candidate.is_file()
            except OSError as exc:
                raise ValueError(
                    f"invalid --hillclimb-config: expected a JSON object or file path ({exc})"
                ) from exc
            if is_file:
                await container.copy_host_path(candidate, DEFAULT_HILLCLIMB_CONTAINER_PATH)
                return DEFAULT_HILLCLIMB_CONTAINER_PATH
            raise FileNotFoundError(
                f"--hillclimb-config is neither valid JSON nor an existing file: {raw[:120]!r}"
            )
        if "hillclimb" in arm.workflow and task.hillclimb_config_path is not None:
            await container.copy_host_path(
                task.hillclimb_config_path, DEFAULT_HILLCLIMB_CONTAINER_PATH
            )
            return DEFAULT_HILLCLIMB_CONTAINER_PATH
        return None

    def _stall_config(self) -> StallDetectionConfig:
        return StallDetectionConfig(
            check_interval_sec=self.options.stall_check_interval_sec,
            idle_threshold_sec=self.options.stall_idle_threshold_sec,
            repeat_error_threshold=self.options.stall_repeat_error_threshold,
        )

    async def _exec_agent_with_stall_monitor(
        self,
        *,
        container: DockerWorkflowContainer,
        cmd: str,
        workspace: str,
        exec_timeout: float | None,
        events_path: str | None = None,
        db_path: str | None = None,
        base_sha: str = "",
    ) -> tuple[CmdResult, float, bool, bool, str, bool]:
        """Run an in-container agent command with optional progress-based stall detection."""
        stall_cfg = self._stall_config()
        live_state = _LiveStreamState()
        run_token = f"olympus-run-{uuid.uuid4().hex}"
        tagged_cmd = f"export OLYMPUS_AGENT_RUN_TOKEN={shlex.quote(run_token)}\n{cmd}"
        agent_start = time.monotonic()

        if not stall_cfg.enabled:
            agent_res = await container.exec(
                tagged_cmd,
                timeout=exec_timeout,
                cwd=workspace,
                shell="/bin/bash",
            )
            agent_duration = round(time.monotonic() - agent_start, 3)
            timed_out = (
                exec_timeout is not None
                and agent_res.exit_code == 124
                and "timed out" in agent_res.stderr.lower()
            )
            termination_confirmed = True
            if timed_out:
                term_res = await container.exec(
                    build_terminate_pgid_command(
                        DEFAULT_AGENT_PGID_FILE, run_token=run_token
                    ),
                    timeout=30,
                    shell="/bin/sh",
                )
                termination_confirmed = (
                    term_res.exit_code == 0 and "STILL_ALIVE" not in term_res.stdout
                )
            return agent_res, agent_duration, timed_out, False, "", termination_confirmed

        baseline = StallProbeSnapshot(
            workspace_digest="",
            workspace_dirty=False,
            output_bytes=0,
            db_event_count=0,
            head_sha=base_sha,
        )
        monitor = StallMonitor(stall_cfg, start_time=agent_start, baseline=baseline)
        agent_task = asyncio.create_task(
            container.exec_monitored(
                tagged_cmd,
                timeout=exec_timeout,
                cwd=workspace,
                shell="/bin/bash",
                live_state=live_state,
            )
        )
        stalled = False
        stall_reason = ""
        termination_confirmed = True
        prev_events_bytes = 0
        prev_db_events = 0
        prev_db_cursor = 0

        try:
            while not agent_task.done():
                done, _ = await asyncio.wait({agent_task}, timeout=stall_cfg.check_interval_sec)
                if done:
                    break
                probe_res = await container.exec(
                    build_stall_probe_command(
                        workspace,
                        events_path=events_path,
                        db_path=db_path,
                        events_offset=prev_events_bytes,
                        db_offset=prev_db_cursor,
                    ),
                    timeout=30,
                    cwd=workspace,
                    shell="/bin/sh",
                )
                if agent_task.done():
                    break
                parsed_probe = (
                    parse_stall_probe_stdout(probe_res.stdout)
                    if probe_res.exit_code == 0
                    else None
                )
                if parsed_probe is None:
                    log.warning("stall probe returned no valid JSON; keeping prior baseline")
                    continue

                live_bytes, live_delta = live_state.consume_delta()
                events_bytes = int(parsed_probe.get("events_bytes") or 0)
                db_events = int(parsed_probe.get("db_event_count") or 0)
                db_cursor = int(parsed_probe.get("db_cursor") or db_events)
                total_output_bytes = live_bytes + events_bytes

                error_sources: list[str] = []
                if live_delta:
                    error_sources.append(live_delta)
                if events_bytes > prev_events_bytes:
                    ev_tail = str(parsed_probe.get("events_tail") or "")
                    if ev_tail:
                        error_sources.append(ev_tail)
                if db_cursor > prev_db_cursor or db_events > prev_db_events:
                    db_tail = str(parsed_probe.get("db_error_tail") or "")
                    if db_tail:
                        error_sources.append(db_tail)
                prev_events_bytes = max(prev_events_bytes, events_bytes)
                prev_db_events = max(prev_db_events, db_events)
                prev_db_cursor = max(prev_db_cursor, db_cursor)

                error_sig, error_sample = (
                    extract_error_signature("\n".join(error_sources))
                    if error_sources
                    else ("", "")
                )
                snapshot = StallProbeSnapshot(
                    workspace_digest=str(parsed_probe.get("workspace_digest") or ""),
                    workspace_dirty=bool(parsed_probe.get("workspace_dirty")),
                    output_bytes=total_output_bytes,
                    db_event_count=db_events,
                    error_signature=error_sig,
                    error_sample=error_sample,
                    head_sha=str(parsed_probe.get("head_sha") or ""),
                )
                decision = monitor.observe(snapshot, now=time.monotonic())
                if decision.stalled:
                    stalled = True
                    stall_reason = decision.reason
                    log.warning("Agent stalled (%s); terminating process tree", stall_reason)
                    term_res = await container.exec(
                        build_terminate_pgid_command(
                            DEFAULT_AGENT_PGID_FILE, run_token=run_token
                        ),
                        timeout=30,
                        shell="/bin/sh",
                    )
                    termination_confirmed = (
                        term_res.exit_code == 0 and "STILL_ALIVE" not in term_res.stdout
                    )
                    try:
                        await asyncio.wait_for(asyncio.shield(agent_task), timeout=10.0)
                    except TimeoutError:
                        await live_state.terminate_host_process()
                        try:
                            await asyncio.wait_for(asyncio.shield(agent_task), timeout=5.0)
                        except TimeoutError:
                            agent_task.cancel()
                    break

            if agent_task.cancelled():
                agent_res = CmdResult(
                    stdout="",
                    stderr=f"agent terminated after stall: {stall_reason}",
                    exit_code=124,
                )
            else:
                try:
                    agent_res = await agent_task
                except asyncio.CancelledError:
                    if not stalled:
                        raise
                    agent_res = CmdResult(
                        stdout="",
                        stderr=f"agent terminated after stall: {stall_reason}",
                        exit_code=124,
                    )
        except BaseException:
            if not agent_task.done():
                agent_task.cancel()
                with suppress(BaseException):
                    await agent_task
            raise

        agent_duration = round(time.monotonic() - agent_start, 3)
        timed_out = (
            not stalled
            and exec_timeout is not None
            and agent_res.exit_code == 124
            and "timed out" in agent_res.stderr.lower()
        )
        if timed_out:
            term_res = await container.exec(
                build_terminate_pgid_command(DEFAULT_AGENT_PGID_FILE, run_token=run_token),
                timeout=30,
                shell="/bin/sh",
            )
            termination_confirmed = (
                term_res.exit_code == 0 and "STILL_ALIVE" not in term_res.stdout
            )
        return agent_res, agent_duration, timed_out, stalled, stall_reason, termination_confirmed

    async def _run_olympus_agent(
        self,
        *,
        container: DockerWorkflowContainer,
        trial_dir: Path,
        workspace: str,
        olympus_bin: str,
        arm: WorkflowArmSpec,
        hillclimb_path: str | None,
        pi_bin: str | None,
        agent_timeout: float | None,
        secrets: Sequence[str],
        base_sha: str = "",
    ) -> _AgentExecutionOutcome:
        session_cmd = build_session_start_command(
            olympus_bin=olympus_bin,
            workspace=workspace,
            state_dir=DEFAULT_STATE_DIR,
            arm=arm,
            instruction_path=DEFAULT_INSTRUCTION_CONTAINER_PATH,
            hillclimb_config_container_path=hillclimb_path,
            pgid_file=DEFAULT_AGENT_PGID_FILE,
            pi_bin=pi_bin,
        )
        exec_timeout = effective_subprocess_timeout(agent_timeout)
        db_path = f"{DEFAULT_STATE_DIR}/olympus.db"
        (
            agent_res,
            agent_duration,
            timed_out,
            stalled,
            stall_reason,
            termination_confirmed,
        ) = await self._exec_agent_with_stall_monitor(
            container=container,
            cmd=session_cmd,
            workspace=workspace,
            exec_timeout=exec_timeout,
            db_path=db_path,
            base_sha=base_sha,
        )

        _atomic_write_text(
            trial_dir / "agent_stdout.log",
            _redact_text(agent_res.stdout, secrets),
        )
        _atomic_write_text(
            trial_dir / "agent_stderr.log",
            _redact_text(agent_res.stderr, secrets),
        )

        envelope = parse_session_envelope(agent_res.stdout)
        if envelope is None:
            raw_err = agent_res.stderr or agent_res.stdout
            err_detail = _tail(_redact_text(raw_err, secrets))
            envelope = SessionEnvelopeView.failure(
                f"olympus session stalled: {stall_reason}"
                if stalled
                else (
                    "olympus session timed out"
                    if timed_out
                    else (err_detail or "olympus session produced no JSON envelope")
                )
            )
        run_id = envelope.run_id

        safe_envelope = _redact_structure(dict(envelope.raw), secrets)
        _atomic_write_text(
            trial_dir / "envelope.json",
            json.dumps(safe_envelope, indent=2, ensure_ascii=False) + "\n",
        )

        usage: dict[str, Any] = zero_token_usage()
        env_usage = normalize_token_usage(envelope.raw.get("token_usage"))
        if env_usage is not None:
            usage = env_usage
        budget_res = await container.exec(
            build_budget_settled_command(db_path, run_id or None),
            timeout=30,
            shell="/bin/sh",
        )
        db_usage = parse_budget_settled_stdout(budget_res.stdout)
        usage = merge_token_usage(usage if env_usage is not None else None, db_usage) or usage

        trace_res = await container.exec(
            build_node_trace_command(db_path, run_id or None),
            timeout=30,
            shell="/bin/sh",
        )
        raw_trace = parse_node_trace_stdout(trace_res.stdout)
        node_trace = _redact_structure(raw_trace, secrets)
        _atomic_write_text(
            trial_dir / "node_trace.json",
            json.dumps(node_trace, indent=2, ensure_ascii=False) + "\n",
        )
        drivers_res = await container.exec(
            build_drivers_used_command(db_path, run_id or None),
            timeout=20,
            shell="/bin/sh",
        )
        drivers_used = parse_drivers_used_stdout(drivers_res.stdout)

        return _AgentExecutionOutcome(
            envelope=envelope,
            usage=usage,
            node_trace=node_trace,
            drivers_used=drivers_used,
            run_id=run_id,
            agent_duration_sec=agent_duration,
            timed_out=timed_out,
            termination_confirmed=termination_confirmed,
            stalled=stalled,
            stall_reason=stall_reason,
        )

    async def _run_pure_pi_agent(
        self,
        *,
        container: DockerWorkflowContainer,
        trial_dir: Path,
        workspace: str,
        pi_bin: str,
        arm: WorkflowArmSpec,
        gateway: PurePiGatewayConfig,
        agent_timeout: float | None,
        secrets: Sequence[str],
        append_system_prompt_path: str | None = None,
        base_sha: str = "",
    ) -> _AgentExecutionOutcome:
        pi_cmd = build_pure_pi_command(
            pi_bin=pi_bin,
            arm=arm,
            gateway_provider=gateway.pi_provider,
            gateway_model=gateway.model_id,
            append_system_prompt_path=append_system_prompt_path,
            instruction_path=DEFAULT_INSTRUCTION_CONTAINER_PATH,
            events_path=DEFAULT_PURE_PI_EVENTS_PATH,
            pgid_file=DEFAULT_AGENT_PGID_FILE,
        )
        exec_timeout = effective_subprocess_timeout(agent_timeout)
        (
            agent_res,
            agent_duration,
            timed_out,
            stalled,
            stall_reason,
            termination_confirmed,
        ) = await self._exec_agent_with_stall_monitor(
            container=container,
            cmd=pi_cmd,
            workspace=workspace,
            exec_timeout=exec_timeout,
            events_path=DEFAULT_PURE_PI_EVENTS_PATH,
            base_sha=base_sha,
        )

        events_res = await container.exec(
            build_pure_pi_events_read_command(DEFAULT_PURE_PI_EVENTS_PATH),
            timeout=30,
            shell="/bin/sh",
        )
        raw_events = events_res.stdout if events_res.stdout.strip() else agent_res.stdout

        _atomic_write_text(
            trial_dir / "agent_stdout.log",
            _redact_text(raw_events, secrets),
        )
        _atomic_write_text(
            trial_dir / "agent_stderr.log",
            _redact_text(agent_res.stderr, secrets),
        )

        parsed = parse_pure_pi_jsonl(
            raw_events,
            exit_code=agent_res.exit_code,
            timed_out=timed_out,
            stderr=_redact_text(agent_res.stderr, secrets),
            actor=arm.workflow,
        )
        envelope = parsed.to_envelope_view(
            fallback_model=gateway.model_id,
            runner=arm.workflow,
        )

        safe_envelope = _redact_structure(dict(envelope.raw), secrets)
        _atomic_write_text(
            trial_dir / "envelope.json",
            json.dumps(safe_envelope, indent=2, ensure_ascii=False) + "\n",
        )
        node_trace = _redact_structure(parsed.node_trace, secrets)
        _atomic_write_text(
            trial_dir / "node_trace.json",
            json.dumps(node_trace, indent=2, ensure_ascii=False) + "\n",
        )

        return _AgentExecutionOutcome(
            envelope=envelope,
            usage=parsed.token_usage,
            node_trace=node_trace,
            drivers_used=["pi"],
            run_id="",
            agent_duration_sec=agent_duration,
            timed_out=timed_out,
            termination_confirmed=termination_confirmed,
            stalled=stalled,
            stall_reason=stall_reason,
        )

    async def run_trial(
        self,
        task: DockerBenchmarkTask,
        arm: WorkflowArmSpec,
    ) -> TrialResult:
        trial_dir = self._trial_dir(task, arm)
        result_path = trial_dir / "result.json"
        total_start = time.monotonic()
        setup_duration = 0.0
        agent_duration = 0.0
        verifier_duration = 0.0
        image = task.docker_image or ""
        fingerprint = ""
        usage: dict[str, Any] = zero_token_usage()
        node_trace: list[dict[str, Any]] = []
        drivers_used: list[str] = []
        patch_lines = 0
        patch_files: list[str] = []
        patch_status = "not_captured"
        run_id = ""
        verifier_tail = ""
        stall_reason = ""
        effective_model = self._resolve_effective_model(arm)
        agent_timeout = self._resolve_agent_timeout(task)
        container: DockerWorkflowContainer | None = None
        gateway_relay: LocalGatewayRelay | None = None
        git_backup_dir: Path | None = None
        git_dir_container_path: str | None = None
        trial_secrets: tuple[str, ...] = self._known_secrets

        try:
            proxy_envs = self._resolved_proxy_envs()
            base_envs: dict[str, str] = {}
            if not arm.is_bare_pi:
                base_envs["UV_LINK_MODE"] = "copy"
                base_envs["OLYMPUS_NON_INTERACTIVE"] = "1"
                if self.options.allow_unsandboxed_repro:
                    base_envs["OLYMPUS_ALLOW_UNSANDBOXED_REPRO"] = "1"
            base_envs.update(proxy_envs)
            base_envs.update(dict(self.options.extra_envs))
            if "NO_PROXY" in proxy_envs and "no_proxy" in proxy_envs:
                base_envs["NO_PROXY"] = proxy_envs["NO_PROXY"]
                base_envs["no_proxy"] = proxy_envs["no_proxy"]

            pure_pi_gateway: PurePiGatewayConfig | None = None
            pstack_skills_prompt: str | None = None
            archive_path: Path | None = None
            source_digest = ""
            gateway_digest = ""
            skills_digest = ""
            if arm.is_bare_pi:
                pure_pi_gateway = resolve_pure_pi_gateway(
                    arm,
                    providers_file=self.options.providers_file,
                    container_envs=base_envs,
                )
                for env_k, env_v in pure_pi_gateway.extra_envs:
                    base_envs[env_k] = env_v
                if pure_pi_gateway.extra_secrets:
                    trial_secrets = tuple(
                        sorted(
                            set(self._known_secrets) | set(pure_pi_gateway.extra_secrets),
                            key=len,
                            reverse=True,
                        )
                    )
                gateway_digest = pure_pi_gateway.fingerprint_digest()
                if arm.uses_pstack_skills:
                    pstack_skills_prompt = load_pstack_skill_prompt(self.options.source_root)
                    skills_digest = hashlib.sha256(
                        pstack_skills_prompt.encode("utf-8")
                    ).hexdigest()
                if not effective_model and pure_pi_gateway.model_id:
                    effective_model = pure_pi_gateway.model_id
            else:
                archive_path, source_digest = self._ensure_source_archive()

            image, image_id = await asyncio.to_thread(self._resolve_task_image, task)
            fingerprint = self._trial_fingerprint(
                task,
                arm,
                source_digest=source_digest,
                image=image,
                image_id=image_id,
                gateway_digest=gateway_digest,
                skills_digest=skills_digest,
            )
            if self.options.resume and result_path.is_file():
                with suppress(OSError, json.JSONDecodeError, KeyError, ValueError):
                    cached = TrialResult.from_dict(
                        json.loads(result_path.read_text(encoding="utf-8"))
                    )
                    retryable = cached.failure_category in _RETRYABLE_CATEGORIES
                    if cached.trial_fingerprint == fingerprint and (
                        not retryable or not self.options.retry_infra_errors
                    ):
                        if cached.agent_timeout_sec is None:
                            cached = replace(cached, agent_timeout_sec=agent_timeout)
                        log.info("Reusing cached trial %s / %s", task.task_id, arm.label)
                        return cached

            trial_dir.mkdir(parents=True, exist_ok=True)
            setup_start = time.monotonic()

            mounts: list[tuple[Path, str, bool]] = []
            envs = dict(base_envs)
            if not arm.is_bare_pi:
                if self.options.providers_file and self.options.providers_file.is_file():
                    mounts.append(
                        (
                            self.options.providers_file.expanduser().resolve(),
                            DEFAULT_PROVIDERS_CONTAINER_PATH,
                            True,
                        )
                    )
                    envs["OLYMPUS_PROVIDERS_FILE"] = DEFAULT_PROVIDERS_CONTAINER_PATH
                if self.options.uv_cache_dir and self.options.uv_cache_dir.is_dir():
                    mounts.append(
                        (
                            self.options.uv_cache_dir.expanduser().resolve(),
                            "/root/.cache/uv",
                            False,
                        )
                    )
                    envs["UV_CACHE_DIR"] = "/root/.cache/uv"
                    if is_isolated_network(self.options.network) and "UV_OFFLINE" not in envs:
                        envs["UV_OFFLINE"] = "1"
                if self.options.uv_bin and self.options.uv_bin.is_file():
                    uv_host = self.options.uv_bin.expanduser().resolve()
                    mounts.append((uv_host, DEFAULT_HOST_UV_CONTAINER_PATH, True))
                if self.options.uv_python_dir and _uv_python_dir_has_313(
                    self.options.uv_python_dir.expanduser().resolve()
                ):
                    py_dir = self.options.uv_python_dir.expanduser().resolve()
                    mounts.append((py_dir, str(py_dir), True))
                    envs["UV_PYTHON_INSTALL_DIR"] = str(py_dir)
                if (
                    _arm_uses_opencode(arm, self.options.extra_envs)
                    and self.options.opencode_bin
                    and self.options.opencode_bin.is_file()
                ):
                    opencode_host = self.options.opencode_bin.expanduser().resolve()
                    mounts.append((opencode_host, "/usr/local/bin/opencode", True))

            arm_needs_pi = _arm_needs_pi(arm, self.options.extra_envs)
            arm_requires_pi = _arm_requires_pi(arm, self.options.extra_envs)
            if (
                arm_needs_pi
                and self.options.pi_bundle is None
                and self.options.host_pi_layout is not None
            ):
                layout = self.options.host_pi_layout
                pi_bin_dir = layout.pi_bin_dir.expanduser().resolve()
                node_bin_dir = layout.node_bin_dir.expanduser().resolve()
                if (
                    pi_bin_dir.is_dir()
                    and node_bin_dir.is_dir()
                    and not _dir_exposes_pi_secrets(pi_bin_dir)
                    and not _dir_exposes_pi_secrets(node_bin_dir)
                ):
                    mounts.append(
                        (
                            pi_bin_dir,
                            DEFAULT_HOST_PI_BIN_DIR_CONTAINER_PATH,
                            True,
                        )
                    )
                    mounts.append(
                        (
                            node_bin_dir,
                            DEFAULT_HOST_NODE_BIN_DIR_CONTAINER_PATH,
                            True,
                        )
                    )
                    if layout.pi_install_dir and layout.pi_install_dir.is_dir():
                        install_dir = layout.pi_install_dir.expanduser().resolve()
                        if not _dir_exposes_pi_secrets(install_dir):
                            mounts.append(
                                (
                                    install_dir,
                                    DEFAULT_HOST_PI_INSTALL_DIR_CONTAINER_PATH,
                                    True,
                                )
                            )

            gateway_targets: tuple[LocalGatewayTarget, ...] = ()
            if is_isolated_network(self.options.network):
                gateway_targets, remote_gateway_urls = discover_local_gateway_targets(
                    providers_file=self.options.providers_file,
                    arm_base_url=arm.base_url,
                    pure_pi_models_json=(
                        pure_pi_gateway.models_json if pure_pi_gateway is not None else None
                    ),
                    container_envs=envs,
                    explicit_ports=self.options.gateway_ports,
                )
                if gateway_targets:
                    gateway_relay = LocalGatewayRelay(gateway_targets)
                    relay_socket_dir = await gateway_relay.start()
                    mounts.append((relay_socket_dir, DEFAULT_GATEWAY_RELAY_CONTAINER_DIR, False))
                elif remote_gateway_urls:
                    log.warning(
                        "Isolated network mode active with remote LLM endpoints %s and no "
                        "local loopback gateway; container cannot reach external hosts directly",
                        remote_gateway_urls,
                    )

            container = await DockerWorkflowContainer.create(
                image=image_id or image,
                envs=envs,
                mounts=mounts,
                network=self.options.network,
                cli=self.cli,
            )
            olympus_bin = ""
            pi_bin: str | None = None
            if arm.is_bare_pi:
                pi_bin = await self._provision_pi(container)
                if pure_pi_gateway is not None and pure_pi_gateway.models_json is not None:
                    models_path = f"{DEFAULT_PURE_PI_CFG_DIR}/models.json"
                    await container.copy_bytes(models_path, pure_pi_gateway.models_json)
                    chmod_res = await container.exec(
                        f"chmod 700 {shlex.quote(DEFAULT_PURE_PI_CFG_DIR)} && "
                        f"chmod 600 {shlex.quote(models_path)}",
                        timeout=20,
                        shell="/bin/sh",
                    )
                    if chmod_res.exit_code != 0:
                        detail = _tail(_redact_text(chmod_res.stderr, trial_secrets))
                        raise RuntimeError(f"failed to secure pure_pi models.json: {detail}")
                if pstack_skills_prompt is not None:
                    await container.copy_bytes(
                        DEFAULT_PURE_PI_SKILLS_PROMPT_PATH, pstack_skills_prompt
                    )
            else:
                if archive_path is None:
                    raise RuntimeError("Olympus source archive was not prepared")
                olympus_bin = await self._install_olympus(container, archive_path)
                if arm_needs_pi:
                    try:
                        pi_bin = await self._provision_pi(container)
                    except RuntimeError:
                        if arm_requires_pi:
                            raise
                        oc_probe = await container.exec(
                            "command -v opencode >/dev/null 2>&1 "
                            "&& opencode --version >/dev/null 2>&1",
                            timeout=15,
                            shell="/bin/sh",
                        )
                        if oc_probe.exit_code != 0:
                            raise
                        # Disable any incompatible PATH `pi` so runtime `auto` selects opencode.
                        pi_bin = "/nonexistent/olympus-pi-disabled"
                        log.warning(
                            "Pi CLI provisioning failed for auto arm %s; falling back to container "
                            "opencode",
                            arm.label,
                        )
            if gateway_relay is not None and gateway_targets:
                relay_res = await container.exec(
                    build_gateway_relay_command(
                        gateway_targets,
                        socket_dir=DEFAULT_GATEWAY_RELAY_CONTAINER_DIR,
                    ),
                    timeout=30,
                    shell="/bin/sh",
                )
                if (
                    relay_res.exit_code != 0
                    or "OLYMPUS_GATEWAY_RELAY_READY" not in relay_res.stdout
                ):
                    detail = _tail(
                        _redact_text(relay_res.stderr or relay_res.stdout, trial_secrets)
                    )
                    raise RuntimeError(
                        f"failed to start in-container local gateway relay: {detail}"
                    )

            workspace = await self._discover_workspace(container)

            prep_lines = [
                "set -eu",
                "git config --global --add safe.directory '*'",
                'git config --global user.name "${GIT_AUTHOR_NAME:-Olympus Eval}"',
                'git config --global user.email "${GIT_AUTHOR_EMAIL:-eval@olympus.local}"',
            ]
            if not arm.is_bare_pi:
                quoted_state = shlex.quote(DEFAULT_STATE_DIR)
                prep_lines.append(f"rm -rf {quoted_state} && mkdir -p {quoted_state}")
            prep = await container.exec(
                "\n".join(prep_lines),
                timeout=30,
                cwd=workspace,
                shell="/bin/sh",
            )
            if prep.exit_code != 0:
                detail = _tail(_redact_text(prep.stderr, trial_secrets))
                raise RuntimeError(f"workspace setup failed: {detail}")
            base_sha_res = await container.exec(
                'git -c safe.directory="$PWD" rev-parse --verify HEAD^{commit}',
                timeout=20,
                cwd=workspace,
                shell="/bin/sh",
            )
            sha_lines = [line.strip() for line in base_sha_res.stdout.splitlines() if line.strip()]
            if base_sha_res.exit_code != 0 or not sha_lines:
                raise RuntimeError(
                    f"failed to resolve base HEAD commit in {workspace}: {base_sha_res.stderr}"
                )
            base_sha = sha_lines[-1]

            if self.options.strip_git_history:
                git_dir_container_path = posixpath.join(workspace, ".git")
                git_backup_dir = Path(tempfile.mkdtemp(prefix="olympus-eval-git-bak-"))
                await container.copy_from_container(
                    git_dir_container_path,
                    git_backup_dir / "gitdir",
                )
                sanitize_res = await container.exec(
                    build_git_sanitize_command(base_sha),
                    timeout=60,
                    cwd=workspace,
                    shell="/bin/sh",
                )
                if sanitize_res.exit_code != 0:
                    detail = _tail(
                        _redact_text(sanitize_res.stderr or sanitize_res.stdout, trial_secrets)
                    )
                    raise RuntimeError(f"git anti-leakage sanitization failed: {detail}")
                parse_git_sanitize_stdout(sanitize_res.stdout, expected_base_sha=base_sha)

            await container.copy_bytes(DEFAULT_INSTRUCTION_CONTAINER_PATH, task.instruction)
            hillclimb_path = (
                None
                if arm.is_bare_pi
                else await self._prepare_hillclimb_config(container, task, arm)
            )
            setup_duration = round(time.monotonic() - setup_start, 3)

            if arm.is_bare_pi:
                if pi_bin is None or pure_pi_gateway is None:
                    raise RuntimeError("pure_pi prerequisites (pi_bin/gateway) were not prepared")
                outcome = await self._run_pure_pi_agent(
                    container=container,
                    trial_dir=trial_dir,
                    workspace=workspace,
                    pi_bin=pi_bin,
                    arm=arm,
                    gateway=pure_pi_gateway,
                    agent_timeout=agent_timeout,
                    secrets=trial_secrets,
                    append_system_prompt_path=(
                        DEFAULT_PURE_PI_SKILLS_PROMPT_PATH
                        if pstack_skills_prompt is not None
                        else None
                    ),
                    base_sha=base_sha,
                )
            else:
                outcome = await self._run_olympus_agent(
                    container=container,
                    trial_dir=trial_dir,
                    workspace=workspace,
                    olympus_bin=olympus_bin,
                    arm=arm,
                    hillclimb_path=hillclimb_path,
                    pi_bin=pi_bin,
                    agent_timeout=agent_timeout,
                    secrets=trial_secrets,
                    base_sha=base_sha,
                )

            envelope = outcome.envelope
            usage = outcome.usage
            node_trace = outcome.node_trace
            drivers_used = outcome.drivers_used
            run_id = outcome.run_id
            agent_duration = outcome.agent_duration_sec
            timed_out = outcome.timed_out
            stalled = outcome.stalled
            stall_reason = _redact_text(outcome.stall_reason, trial_secrets)
            termination_confirmed = outcome.termination_confirmed
            effective_model = self._resolve_effective_model(arm, envelope)

            if termination_confirmed:
                patch_res = await container.exec(
                    build_patch_capture_command(workspace, base_sha),
                    timeout=60,
                    cwd=workspace,
                    shell="/bin/sh",
                )
                if patch_res.exit_code != 0:
                    patch_status = f"capture_failed(exit={patch_res.exit_code})"
                    patch_text = ""
                else:
                    patch_text, patch_status = parse_patch_capture_stdout(patch_res.stdout)
                if patch_text and _contains_credentials(patch_text, trial_secrets):
                    patch_status = (
                        f"{patch_status},credentials_redacted"
                        if patch_status != "ok"
                        else "credentials_redacted"
                    )
                    patch_text = _redact_text(patch_text, trial_secrets)
                _atomic_write_text(trial_dir / "final.patch", patch_text)
                patch_lines, patch_files = _patch_stats(patch_text)
            else:
                patch_status = (
                    "skipped_unterminated_stall" if stalled else "skipped_unterminated_timeout"
                )
                _atomic_write_text(trial_dir / "final.patch", "")

            reward: float | None = None
            resolved = False
            verifier_status = "ok"
            verifier_tail = ""
            verifier_exit_code = 0

            if stalled:
                verifier_status = "skipped_agent_stalled"
                verifier_tail = (
                    f"verifier skipped after agent stall ({stall_reason})"
                    if termination_confirmed
                    else (
                        "verifier skipped: stalled agent process group remained alive "
                        f"({stall_reason})"
                    )
                )
                _atomic_write_text(trial_dir / "verifier.log", verifier_tail + "\n")
            elif timed_out:
                verifier_status = "skipped_agent_timeout"
                verifier_tail = (
                    "verifier skipped after agent timeout"
                    if termination_confirmed
                    else "verifier skipped: timed-out agent process group remained alive"
                )
                _atomic_write_text(trial_dir / "verifier.log", verifier_tail + "\n")
            else:
                verifier_start = time.monotonic()
                if git_backup_dir is not None and git_dir_container_path is not None:
                    # Restore original .git from host backup after the agent has finished so
                    # SWE-bench /tests/test.sh can check out gold tests without leaking history
                    # during the agent turn. Working-tree edits stay untouched via --mixed reset.
                    rm_git = await container.exec(
                        f"rm -rf {shlex.quote(git_dir_container_path)}",
                        timeout=30,
                        cwd=workspace,
                        shell="/bin/sh",
                    )
                    if rm_git.exit_code != 0:
                        raise RuntimeError(
                            f"failed to clear sanitized .git before verifier: {rm_git.stderr}"
                        )
                    await container.copy_host_path(
                        git_backup_dir / "gitdir",
                        git_dir_container_path,
                    )
                    reset_git = await container.exec(
                        'git -c safe.directory="$PWD" config --bool core.bare false && '
                        f'git -c safe.directory="$PWD" reset --mixed -q {shlex.quote(base_sha)}',
                        timeout=30,
                        cwd=workspace,
                        shell="/bin/sh",
                    )
                    if reset_git.exit_code != 0:
                        raise RuntimeError(
                            f"failed to restore .git index before verifier: {reset_git.stderr}"
                        )
                clean_res = await container.exec(
                    "rm -rf /tests /logs/verifier && mkdir -p /logs/verifier /logs/artifacts",
                    timeout=30,
                    shell="/bin/sh",
                )
                if clean_res.exit_code != 0:
                    raise RuntimeError(
                        f"failed to prepare /tests and /logs/verifier: {clean_res.stderr}"
                    )
                await container.copy_host_path(task.task_dir / "tests", "/tests")
                verifier_timeout = (
                    self.options.verifier_timeout_override_sec
                    if self.options.verifier_timeout_override_sec is not None
                    else task.verifier_timeout_sec
                )
                verifier_res = await container.exec(
                    "unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy; "
                    "chmod +x /tests/test.sh 2>/dev/null || true; bash /tests/test.sh",
                    timeout=verifier_timeout,
                    cwd=workspace,
                    shell="/bin/bash",
                )
                verifier_duration = round(time.monotonic() - verifier_start, 3)
                verifier_exit_code = verifier_res.exit_code
                verifier_timed_out = (
                    verifier_res.exit_code == 124 and "timed out" in verifier_res.stderr.lower()
                )
                verifier_tail = _redact_text(
                    _tail(
                        f"{verifier_res.stdout}\n{verifier_res.stderr}",
                        max_lines=18,
                        max_chars=1000,
                    ),
                    trial_secrets,
                )
                verifier_log = (
                    f"exit_code={verifier_res.exit_code}\n"
                    f"--- STDOUT ---\n{verifier_res.stdout}\n"
                    f"--- STDERR ---\n{verifier_res.stderr}\n"
                )
                _atomic_write_text(
                    trial_dir / "verifier.log",
                    _redact_text(verifier_log, trial_secrets),
                )
                if verifier_timed_out:
                    verifier_status = "timeout"
                else:
                    reward_res = await container.exec(
                        f"if [ -f {shlex.quote(DEFAULT_REWARD_PATH)} ]; then "
                        f"cat {shlex.quote(DEFAULT_REWARD_PATH)}; else exit 44; fi",
                        timeout=20,
                        shell="/bin/sh",
                    )
                    if reward_res.exit_code == 44:
                        verifier_status = "missing_reward"
                    elif reward_res.exit_code != 0:
                        verifier_status = f"reward_read_failed(exit={reward_res.exit_code})"
                    else:
                        parsed_reward = parse_reward_text(reward_res.stdout)
                        if parsed_reward is None:
                            verifier_status = "invalid_reward"
                        else:
                            reward = parsed_reward
                            resolved = reward >= 1.0

            status = "stalled" if stalled else ("timeout" if timed_out else envelope.status)
            failure_category = classify_failure(
                resolved=resolved,
                status=status,
                patch_lines=patch_lines,
                timed_out=timed_out,
                stalled=stalled,
                infra_error=False,
                verifier_status=verifier_status,
            )
            failure_excerpt = ""
            if not resolved:
                parts: list[str] = []
                if stalled:
                    parts.append(
                        f"agent stalled: {stall_reason}"
                        + ("" if termination_confirmed else " (process group still alive)")
                    )
                elif timed_out:
                    parts.append(
                        f"agent timed out after {format_agent_timeout(agent_timeout)}"
                        + ("" if termination_confirmed else " (process group still alive)")
                    )
                elif verifier_status != "ok":
                    parts.append(f"verifier {verifier_status} (exit={verifier_exit_code})")
                if envelope.error:
                    parts.append(envelope.error.strip()[:400])
                elif envelope.message and status != "completed":
                    parts.append(envelope.message.strip()[:400])
                if envelope.unresolved_blockers:
                    parts.append("blockers=" + "; ".join(envelope.unresolved_blockers)[:300])
                if not parts and patch_lines == 0:
                    parts.append("no workspace diff produced")
                if not parts and reward is not None:
                    parts.append(f"verifier reward={reward:.2f} (exit={verifier_exit_code})")
                failure_excerpt = _redact_text(" | ".join(parts), trial_secrets)

            pricing = self._resolve_pricing(
                effective_model, fallback_model=arm.model, provider=arm.provider
            )
            estimated_cost = pricing.estimate(usage) if pricing else None
            cost_currency = pricing.currency if (pricing and estimated_cost is not None) else None

            result = TrialResult(
                task_id=task.task_id,
                category=task.category,
                arm=arm.label,
                workflow=arm.workflow,
                model=effective_model,
                image=image,
                resolved=resolved,
                reward=reward,
                status=status,
                failure_category=failure_category,
                run_id=run_id,
                setup_duration_sec=setup_duration,
                agent_duration_sec=agent_duration,
                verifier_duration_sec=verifier_duration,
                total_duration_sec=round(time.monotonic() - total_start, 3),
                token_usage=usage,
                estimated_cost=estimated_cost,
                cost_currency=cost_currency,
                patch_lines=patch_lines,
                patch_files=patch_files,
                node_trace=node_trace,
                last_node=_last_trace_node(node_trace),
                failure_excerpt=failure_excerpt,
                verifier_tail=verifier_tail,
                artifact_dir=str(trial_dir),
                trial_fingerprint=fingerprint,
                patch_status=patch_status,
                drivers_used=drivers_used,
                agent_timeout_sec=agent_timeout,
                stall_reason=stall_reason,
            )
        except Exception as exc:
            log.error(
                "Trial failed with infra error (%s / %s): %s",
                task.task_id,
                arm.label,
                _redact_text(f"{type(exc).__name__}: {exc}", trial_secrets),
            )
            pricing = self._resolve_pricing(
                effective_model, fallback_model=arm.model, provider=arm.provider
            )
            estimated_cost = (
                pricing.estimate(usage) if pricing and usage.get("total_tokens") else None
            )
            cost_currency = pricing.currency if (pricing and estimated_cost is not None) else None
            result = TrialResult(
                task_id=task.task_id,
                category=task.category,
                arm=arm.label,
                workflow=arm.workflow,
                model=effective_model,
                image=image,
                resolved=False,
                reward=None,
                status="infra_error",
                failure_category="infra_error",
                run_id=run_id,
                setup_duration_sec=setup_duration,
                agent_duration_sec=agent_duration,
                verifier_duration_sec=verifier_duration,
                total_duration_sec=round(time.monotonic() - total_start, 3),
                token_usage=usage,
                estimated_cost=estimated_cost,
                cost_currency=cost_currency,
                patch_lines=patch_lines,
                patch_files=patch_files,
                node_trace=node_trace,
                last_node=_last_trace_node(node_trace),
                failure_excerpt=_redact_text(
                    f"{type(exc).__name__}: {exc}", trial_secrets
                )[:800],
                verifier_tail=verifier_tail,
                artifact_dir=str(trial_dir),
                trial_fingerprint=fingerprint,
                patch_status=patch_status,
                drivers_used=drivers_used,
                agent_timeout_sec=agent_timeout,
                stall_reason=stall_reason,
            )
        finally:
            if container is not None and not self.options.keep_containers:
                with suppress(RuntimeError):
                    await asyncio.shield(container.kill())
            if gateway_relay is not None:
                with suppress(OSError, RuntimeError):
                    await asyncio.shield(gateway_relay.stop())
            if git_backup_dir is not None:
                shutil.rmtree(git_backup_dir, ignore_errors=True)

        _atomic_write_text(
            result_path,
            json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n",
        )
        return result

    async def run_matrix(
        self,
        tasks: Sequence[DockerBenchmarkTask],
        arms: Sequence[WorkflowArmSpec],
        *,
        concurrency: int = 1,
    ) -> list[TrialResult]:
        self._validate_unique_trial_dirs(tasks, arms)
        self._mark_ambiguous_legacy_tags(tasks)
        semaphore = asyncio.Semaphore(max(1, concurrency))

        async def _guarded(task: DockerBenchmarkTask, arm: WorkflowArmSpec) -> TrialResult:
            async with semaphore:
                return await self.run_trial(task, arm)

        coros = [_guarded(task, arm) for task in tasks for arm in arms]
        return list(await asyncio.gather(*coros))


def _summarize_agent_timeout(
    results: Sequence[TrialResult],
    *,
    override_sec: float | None = None,
) -> tuple[float | None, str]:
    if override_sec is not None:
        normalized = validate_agent_timeout(override_sec, name="agent_timeout")
        return normalized, format_agent_timeout(normalized)
    if not results:
        return None, "per-task"
    has_unknown = any(r.agent_timeout_sec is None for r in results)
    distinct = {r.agent_timeout_sec for r in results if r.agent_timeout_sec is not None}
    if not distinct:
        return None, "per-task"
    if has_unknown:
        labels = ", ".join([*(format_agent_timeout(v) for v in sorted(distinct)), "unknown"])
        return None, f"mixed ({labels})"
    if len(distinct) == 1:
        val = next(iter(distinct))
        return val, format_agent_timeout(val)
    labels = ", ".join(format_agent_timeout(v) for v in sorted(distinct))
    return None, f"mixed ({labels})"


def summarize_scorecard(
    results: Sequence[TrialResult],
    *,
    arm_order: Sequence[str] | None = None,
    task_order: Sequence[str] | None = None,
    agent_timeout_sec: float | None = None,
) -> dict[str, Any]:
    """Aggregate TrialResults into a structured A/B comparison scorecard."""
    arms = list(arm_order) if arm_order else list(dict.fromkeys(r.arm for r in results))
    tasks = list(task_order) if task_order else list(dict.fromkeys(r.task_id for r in results))
    by_key = {(r.task_id, r.arm): r for r in results}
    resolved_timeout_sec, resolved_timeout_label = _summarize_agent_timeout(
        results, override_sec=agent_timeout_sec
    )

    arm_summaries: dict[str, dict[str, Any]] = {}
    for arm in arms:
        arm_rows = [r for r in results if r.arm == arm]
        total = len(arm_rows)
        valid_rows = [r for r in arm_rows if r.failure_category not in _RETRYABLE_CATEGORIES]
        resolved = sum(1 for r in arm_rows if r.resolved)
        tokens = [int(r.token_usage.get("total_tokens") or 0) for r in arm_rows]
        input_tokens = sum(int(r.token_usage.get("input_tokens") or 0) for r in arm_rows)
        output_tokens = sum(int(r.token_usage.get("output_tokens") or 0) for r in arm_rows)
        cache_read = sum(int(r.token_usage.get("cache_read_tokens") or 0) for r in arm_rows)
        agent_secs = [r.agent_duration_sec for r in arm_rows]
        verifier_secs = [r.verifier_duration_sec for r in arm_rows]
        setup_secs = [r.setup_duration_sec for r in arm_rows]
        costs = [r.estimated_cost for r in arm_rows if r.estimated_cost is not None]
        currencies = {r.cost_currency for r in arm_rows if r.cost_currency}
        failures = dict(Counter(r.failure_category for r in arm_rows))
        drivers_used = sorted({d for r in arm_rows for d in r.drivers_used if d})
        arm_timeout_sec, arm_timeout_label = _summarize_agent_timeout(
            arm_rows, override_sec=agent_timeout_sec
        )

        denom = input_tokens + cache_read
        arm_summaries[arm] = {
            "workflow": arm_rows[0].workflow if arm_rows else arm,
            "model": arm_rows[0].model if arm_rows else "",
            "drivers_used": drivers_used,
            "agent_timeout_sec": arm_timeout_sec,
            "agent_timeout": arm_timeout_label,
            "total": total,
            "valid_trials": len(valid_rows),
            "infra_or_verifier_errors": total - len(valid_rows),
            "resolved": resolved,
            "stalled": sum(
                1 for r in arm_rows if r.status == "stalled" or r.failure_category == "stalled"
            ),
            "resolve_rate": round(resolved / total, 4) if total else 0.0,
            "valid_resolve_rate": round(resolved / len(valid_rows), 4) if valid_rows else 0.0,
            "total_tokens": sum(tokens),
            "avg_tokens": round(sum(tokens) / total, 1) if total else 0.0,
            "median_tokens": round(statistics.median(tokens), 1) if tokens else 0.0,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_tokens": cache_read,
            "cache_hit_rate": round(cache_read / denom, 4) if denom > 0 else 0.0,
            "avg_agent_sec": round(sum(agent_secs) / total, 2) if total else 0.0,
            "median_agent_sec": round(statistics.median(agent_secs), 2) if agent_secs else 0.0,
            "avg_verifier_sec": round(sum(verifier_secs) / total, 2) if total else 0.0,
            "avg_setup_sec": round(sum(setup_secs) / total, 2) if total else 0.0,
            "total_cost": round(sum(costs), 6) if costs else None,
            "cost_currency": next(iter(currencies)) if len(currencies) == 1 else None,
            "failure_breakdown": failures,
        }

    head_to_head: dict[str, Any] | None = None
    if len(arms) == 2:
        arm_a, arm_b = arms
        both_pass: list[str] = []
        only_a: list[str] = []
        only_b: list[str] = []
        both_fail: list[str] = []
        for task_id in tasks:
            ra = by_key.get((task_id, arm_a))
            rb = by_key.get((task_id, arm_b))
            if ra is None or rb is None:
                continue
            if ra.resolved and rb.resolved:
                both_pass.append(task_id)
            elif ra.resolved:
                only_a.append(task_id)
            elif rb.resolved:
                only_b.append(task_id)
            else:
                both_fail.append(task_id)
        sum_a = arm_summaries[arm_a]
        sum_b = arm_summaries[arm_b]
        head_to_head = {
            "arm_a": arm_a,
            "arm_b": arm_b,
            "both_pass": both_pass,
            "only_arm_a": only_a,
            "only_arm_b": only_b,
            "both_fail": both_fail,
            "resolve_rate_delta": round(sum_a["resolve_rate"] - sum_b["resolve_rate"], 4),
            "token_ratio_a_over_b": (
                round(sum_a["avg_tokens"] / sum_b["avg_tokens"], 3)
                if sum_b["avg_tokens"] > 0
                else None
            ),
            "agent_time_ratio_a_over_b": (
                round(sum_a["avg_agent_sec"] / sum_b["avg_agent_sec"], 3)
                if sum_b["avg_agent_sec"] > 0
                else None
            ),
        }

    failure_traces = [
        {
            "task_id": r.task_id,
            "arm": r.arm,
            "failure_category": r.failure_category,
            "status": r.status,
            "stall_reason": r.stall_reason,
            "reward": r.reward,
            "patch_lines": r.patch_lines,
            "patch_status": r.patch_status,
            "total_tokens": int(r.token_usage.get("total_tokens") or 0),
            "agent_duration_sec": r.agent_duration_sec,
            "last_node": r.last_node,
            "failure_excerpt": r.failure_excerpt,
            "verifier_tail": r.verifier_tail,
            "artifact_dir": r.artifact_dir,
        }
        for r in results
        if not r.resolved
    ]

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "agent_timeout_sec": resolved_timeout_sec,
        "agent_timeout": resolved_timeout_label,
        "arms": arms,
        "tasks": tasks,
        "arm_summaries": arm_summaries,
        "head_to_head": head_to_head,
        "trials": [r.to_dict() for r in results],
        "failure_traces": failure_traces,
    }


def render_scorecard_markdown(scorecard: Mapping[str, Any]) -> str:
    """Render a concise, decision-ready Markdown scorecard."""
    arms: list[str] = list(scorecard["arms"])
    tasks: list[str] = list(scorecard["tasks"])
    summaries: Mapping[str, Mapping[str, Any]] = scorecard["arm_summaries"]
    trials = {(t["task_id"], t["arm"]): t for t in scorecard["trials"]}
    agent_timeout_label = str(scorecard.get("agent_timeout") or "per-task")

    lines = [
        "# Olympus Docker Workflow Eval Scorecard",
        "",
        f"- Generated: `{scorecard['generated_at']}`",
        f"- Tasks: `{len(tasks)}` | Arms: `{', '.join(arms)}`",
        f"- agent_timeout: {agent_timeout_label}",
        "",
        "## Arm Summary",
        "",
        (
            "| Arm | Workflow | Drivers | Model | Resolve Rate (Valid) | Avg Tokens (Med) "
            "| Cache Hit | Avg Agent (s) | Avg Verifier (s) | Avg Setup (s) "
            "| Est. Cost | Failures |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for arm in arms:
        s = summaries[arm]
        drivers_str = ", ".join(s.get("drivers_used") or []) or "-"
        rate = (
            f"{s['resolved']}/{s['total']} ({s['resolve_rate'] * 100:.1f}%; "
            f"valid {s['valid_trials']})"
        )
        tok = f"{s['avg_tokens']:,.0f} ({s['median_tokens']:,.0f})"
        cache = f"{s['cache_hit_rate'] * 100:.1f}%"
        cost_str = (
            f"{s['total_cost']:.4f} {s['cost_currency'] or ''}".strip()
            if s["total_cost"] is not None
            else "-"
        )
        fail_str = ", ".join(
            f"{k}:{v}" for k, v in sorted(s["failure_breakdown"].items()) if k != "passed"
        ) or "-"
        lines.append(
            f"| `{arm}` | `{s['workflow']}` | `{drivers_str}` | `{s['model'] or '-'}` "
            f"| {rate} | {tok} | "
            f"{cache} | {s['avg_agent_sec']:.1f} | {s['avg_verifier_sec']:.1f} "
            f"| {s['avg_setup_sec']:.1f} | {cost_str} | {fail_str} |"
        )

    h2h = scorecard.get("head_to_head")
    if isinstance(h2h, Mapping):
        lines.extend(
            [
                "",
                f"## Head-to-Head (`{h2h['arm_a']}` vs `{h2h['arm_b']}`)",
                "",
                f"- Resolve Rate Delta (`{h2h['arm_a']} - {h2h['arm_b']}`): "
                f"`{h2h['resolve_rate_delta'] * 100:+.1f} pp`",
                f"- Both Pass: `{len(h2h['both_pass'])}` | "
                f"Only `{h2h['arm_a']}`: `{len(h2h['only_arm_a'])}` | "
                f"Only `{h2h['arm_b']}`: `{len(h2h['only_arm_b'])}` | "
                f"Both Fail: `{len(h2h['both_fail'])}`",
                f"- Token Ratio (`A/B`): `{h2h['token_ratio_a_over_b']}` | "
                f"Agent Time Ratio (`A/B`): `{h2h['agent_time_ratio_a_over_b']}`",
            ]
        )

    header = "| Task | " + " | ".join(f"`{arm}`" for arm in arms) + " |"
    sep = "| --- | " + " | ".join("---" for _ in arms) + " |"
    lines.extend(["", "## Per-Task Matrix", "", header, sep])
    for task_id in tasks:
        cells = []
        for arm in arms:
            row = trials.get((task_id, arm))
            if not row:
                cells.append("-")
                continue
            badge = "PASS" if row["resolved"] else f"FAIL({row['failure_category']})"
            tok_k = int((row["token_usage"] or {}).get("total_tokens") or 0) / 1000.0
            cells.append(
                f"{badge} · {tok_k:.1f}k tok · {row['agent_duration_sec']:.0f}s · "
                f"{row['patch_lines']}L"
            )
        lines.append(f"| `{task_id}` | " + " | ".join(cells) + " |")

    failure_traces = scorecard.get("failure_traces") or []
    if failure_traces:
        lines.extend(
            [
                "",
                "## Failure Trace Slices",
                "",
                "| Task | Arm | Category | Last Node | Patch | Excerpt |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for item in failure_traces:
            excerpt = str(item.get("failure_excerpt") or "").replace("\n", " ").replace("|", "\\|")
            if len(excerpt) > 160:
                excerpt = excerpt[:157] + "..."
            last_node = str(item.get("last_node") or "-").replace("|", "\\|")
            lines.append(
                f"| `{item['task_id']}` | `{item['arm']}` | `{item['failure_category']}` | "
                f"`{last_node}` | {item['patch_lines']}L | {excerpt} |"
            )

    return "\n".join(lines) + "\n"


def write_scorecard_artifacts(
    output_dir: Path,
    results: Sequence[TrialResult],
    *,
    arm_order: Sequence[str] | None = None,
    task_order: Sequence[str] | None = None,
    agent_timeout_sec: float | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    scorecard = summarize_scorecard(
        results,
        arm_order=arm_order,
        task_order=task_order,
        agent_timeout_sec=agent_timeout_sec,
    )
    json_path = output_dir / "scorecard.json"
    md_path = output_dir / "scorecard.md"
    _atomic_write_text(json_path, json.dumps(scorecard, indent=2, ensure_ascii=False) + "\n")
    _atomic_write_text(md_path, render_scorecard_markdown(scorecard))
    return json_path, md_path, scorecard


def _parse_env_pairs(raw_items: Sequence[str]) -> dict[str, str]:
    envs: dict[str, str] = {}
    for item in raw_items:
        if "=" not in item:
            raise ValueError(f"--env expects 'KEY=VALUE', got {item!r}")
        key, val = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"--env missing variable name in {item!r}")
        envs[key] = val
    return envs


def _parse_arm_cli_args(raw_items: Sequence[str]) -> dict[str, list[str]]:
    per_arm: dict[str, list[str]] = {}
    for item in raw_items:
        if ":" not in item:
            raise ValueError(f"--arm-arg expects '<label>:<args>', got {item!r}")
        label, raw_args = item.split(":", 1)
        label = label.strip()
        if not label:
            raise ValueError(f"--arm-arg missing arm label in {item!r}")
        per_arm.setdefault(label, []).extend(shlex.split(raw_args))
    return per_arm


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run end-to-end Docker workflow A/B evaluation for Olympus4SWE."
    )
    parser.add_argument(
        "--tasks-root",
        type=Path,
        required=True,
        help="Root directory containing Harbor-format benchmark task subdirectories.",
    )
    parser.add_argument(
        "--task",
        action="append",
        default=[],
        help="Specific task directory name under --tasks-root (repeatable).",
    )
    parser.add_argument(
        "--category",
        action="append",
        default=[],
        help="Filter tasks by [metadata].category (repeatable, e.g. debugging).",
    )
    parser.add_argument(
        "--prefix",
        default=None,
        help="Filter tasks by directory name prefix (e.g. swebenchpro_ or deepswe_).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of tasks to run after filtering.",
    )
    parser.add_argument(
        "--arm",
        action="append",
        default=[],
        help=(
            "Workflow arm spec: workflow, label=workflow, or label=workflow@model "
            "(repeatable; supports 'pure_pi' and 'pi_pstack_skill' bare-Pi baselines)."
        ),
    )
    parser.add_argument(
        "--arm-arg",
        action="append",
        default=[],
        help="Per-arm extra CLI args as '<label>:<args>' (repeatable).",
    )
    parser.add_argument("--provider", default=None, help="Olympus --provider override.")
    parser.add_argument("--model", default=None, help="Olympus --model override.")
    parser.add_argument("--base-url", default=None, help="Olympus --base-url override.")
    parser.add_argument("--stage-driver", default=None, help="Olympus --stage-driver override.")
    parser.add_argument("--worker-driver", default=None, help="Olympus --worker-driver override.")
    parser.add_argument(
        "--reviewer-driver", default=None, help="Olympus --reviewer-driver override."
    )
    parser.add_argument(
        "--providers-file",
        type=Path,
        default=Path.home() / ".olympus" / "providers.json",
        help="Host providers.json mounted read-only into containers.",
    )
    parser.add_argument(
        "--hillclimb-config",
        default=None,
        help="Optional HillclimbConfig JSON string or path for pstack_hillclimb arms.",
    )
    parser.add_argument(
        "--network",
        default=DEFAULT_NETWORK_MODE,
        help=(
            "Docker network mode (default: isolated = --network none + local loopback "
            "gateway UDS relay; also supports host, none, or a named Docker network)."
        ),
    )
    parser.add_argument(
        "--gateway-port",
        action="append",
        type=_parse_gateway_port_arg,
        default=[],
        help=(
            "Additional local loopback LLM gateway TCP port to expose to isolated containers "
            "via UDS relay (repeatable)."
        ),
    )
    parser.add_argument(
        "--no-strip-git-history",
        action="store_true",
        help=(
            "Disable the anti-leakage git history stripping gate inside containers "
            "(for local debugging only)."
        ),
    )
    parser.add_argument(
        "--no-forward-proxy",
        action="store_true",
        help="Do not forward host HTTP/HTTPS/NO_PROXY env vars into host-network containers.",
    )
    parser.add_argument(
        "--disallow-unsandboxed-repro",
        action="store_true",
        help="Do not set OLYMPUS_ALLOW_UNSANDBOXED_REPRO=1 inside eval Docker containers.",
    )
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        help="Extra container environment variable as KEY=VALUE (repeatable).",
    )
    parser.add_argument(
        "--uv-cache-dir",
        type=Path,
        default=Path.home() / ".cache" / "uv",
        help="Host uv cache directory mounted into containers to speed up installation.",
    )
    parser.add_argument(
        "--uv-python-dir",
        type=Path,
        default=Path.home() / ".local" / "share" / "uv" / "python",
        help="Host uv Python install directory mounted read-only into containers.",
    )
    parser.add_argument(
        "--uv-bin",
        type=Path,
        default=None,
        help="Host uv binary mounted read-only at /opt/olympus-host-bin/uv for setup.",
    )
    parser.add_argument(
        "--no-host-uv",
        action="store_true",
        help="Disable mounting the host uv binary into containers.",
    )
    parser.add_argument(
        "--no-uv-cache",
        action="store_true",
        help="Disable mounting host uv cache and Python dir into containers.",
    )
    parser.add_argument(
        "--opencode-bin",
        type=Path,
        default=None,
        help="Host opencode binary mounted into containers when using an opencode driver.",
    )
    parser.add_argument(
        "--pi-bin",
        type=Path,
        default=None,
        help="Host Pi launcher binary mounted read-only into containers when using Pi.",
    )
    parser.add_argument(
        "--node-bin",
        type=Path,
        default=None,
        help="Host Node binary mounted read-only alongside host Pi.",
    )
    parser.add_argument(
        "--no-host-pi",
        action="store_true",
        help="Disable mounting host Pi and Node into containers (use --pi-bundle or fallback).",
    )
    parser.add_argument(
        "--pi-bundle",
        type=Path,
        default=None,
        help="Optional prebuilt Pi .tar.gz bundle uploaded into containers.",
    )
    parser.add_argument(
        "--pi-package",
        default=DEFAULT_PI_PACKAGE,
        help=f"Fallback npm package for Pi install (default: {DEFAULT_PI_PACKAGE}).",
    )
    parser.add_argument(
        "--agent-timeout",
        type=_parse_agent_timeout_arg,
        default=None,
        help="Override per-task agent timeout in seconds (0 = unlimited).",
    )
    parser.add_argument(
        "--stall-check-interval",
        type=_parse_stall_check_interval_arg,
        default=DEFAULT_STALL_CHECK_INTERVAL_SEC,
        help=(
            "Progress-based stall detection check interval in seconds "
            f"(default: {int(DEFAULT_STALL_CHECK_INTERVAL_SEC)}; 0 disables)."
        ),
    )
    parser.add_argument(
        "--stall-idle-threshold",
        type=_parse_stall_idle_threshold_arg,
        default=DEFAULT_STALL_IDLE_THRESHOLD_SEC,
        help=(
            "Maximum seconds without workspace or meaningful output progress before "
            f"marking a trial stalled (default: {int(DEFAULT_STALL_IDLE_THRESHOLD_SEC)})."
        ),
    )
    parser.add_argument(
        "--stall-repeat-error-threshold",
        type=_parse_stall_repeat_error_threshold_arg,
        default=DEFAULT_STALL_REPEAT_ERROR_THRESHOLD,
        help=(
            "Consecutive checks repeating the same error without workspace progress "
            f"before marking stalled (default: {DEFAULT_STALL_REPEAT_ERROR_THRESHOLD}; "
            "0 disables)."
        ),
    )
    parser.add_argument(
        "--no-stall-detection",
        action="store_true",
        help="Disable progress-based stall detection.",
    )
    parser.add_argument(
        "--verifier-timeout",
        type=float,
        default=None,
        help="Override per-task verifier timeout in seconds.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of concurrent Docker trials.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for per-trial artifacts and scorecard.{json,md}.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Re-run trials even when result.json already exists.",
    )
    parser.add_argument(
        "--rebuild-images",
        action="store_true",
        help="Force docker build even when olympus-judge-<task>:local already exists.",
    )
    parser.add_argument(
        "--keep-containers",
        action="store_true",
        help="Do not remove containers after completion (for debugging).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List discovered tasks and arms without launching containers.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = build_arg_parser().parse_args(argv)
    tasks = discover_tasks(
        args.tasks_root,
        task_ids=args.task,
        categories=args.category,
        prefix=args.prefix,
        limit=args.limit,
    )
    if not tasks:
        raise SystemExit("No matching Harbor-format tasks found.")

    raw_arms = args.arm or ["pstack_bugfix", "repo_fast_patch"]
    per_arm_args = _parse_arm_cli_args(args.arm_arg)
    arms = []
    for item in raw_arms:
        parsed = WorkflowArmSpec.parse(
            item,
            default_provider=args.provider,
            default_model=args.model,
            default_base_url=args.base_url,
            default_stage_driver=args.stage_driver,
            default_worker_driver=args.worker_driver,
            default_reviewer_driver=args.reviewer_driver,
            default_hillclimb_config=args.hillclimb_config,
        )
        extras = tuple(per_arm_args.get(parsed.label, ()))
        if extras:
            parsed = WorkflowArmSpec(**{**asdict(parsed), "extra_cli_args": extras})
        arms.append(parsed)

    stall_check_interval = 0.0 if args.no_stall_detection else args.stall_check_interval
    if args.dry_run:
        plan = {
            "agent_timeout": format_agent_timeout(args.agent_timeout),
            "network": args.network,
            "strip_git_history": not args.no_strip_git_history,
            "stall_detection": {
                "enabled": stall_check_interval > 0.0,
                "check_interval_sec": stall_check_interval,
                "idle_threshold_sec": args.stall_idle_threshold,
                "repeat_error_threshold": args.stall_repeat_error_threshold,
            },
            "tasks": [
                {
                    "task_id": t.task_id,
                    "category": t.category,
                    "difficulty": t.difficulty,
                    "docker_image": t.docker_image,
                    "agent_timeout": format_agent_timeout(
                        args.agent_timeout
                        if args.agent_timeout is not None
                        else t.agent_timeout_sec
                    ),
                }
                for t in tasks
            ],
            "arms": [asdict(a) for a in arms],
        }
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0

    providers_file = (
        args.providers_file.expanduser().resolve()
        if args.providers_file and args.providers_file.expanduser().is_file()
        else None
    )
    uv_cache_dir = (
        None
        if args.no_uv_cache
        else (
            args.uv_cache_dir.expanduser().resolve()
            if args.uv_cache_dir and args.uv_cache_dir.expanduser().is_dir()
            else None
        )
    )
    uv_python_dir = (
        None
        if args.no_uv_cache
        else (
            args.uv_python_dir.expanduser().resolve()
            if args.uv_python_dir and args.uv_python_dir.expanduser().is_dir()
            else None
        )
    )
    uv_bin_raw = args.uv_bin
    if uv_bin_raw is None and not args.no_host_uv:
        discovered_uv = shutil.which("uv")
        uv_bin_raw = Path(discovered_uv) if discovered_uv else None
    uv_bin = (
        None
        if args.no_host_uv
        else (
            uv_bin_raw.expanduser().resolve()
            if uv_bin_raw and uv_bin_raw.expanduser().is_file()
            else None
        )
    )
    opencode_raw = args.opencode_bin
    if opencode_raw is None:
        discovered = shutil.which("opencode")
        opencode_raw = Path(discovered) if discovered else None
    opencode_bin = (
        opencode_raw.expanduser().resolve()
        if opencode_raw and opencode_raw.expanduser().is_file()
        else None
    )
    host_pi_layout = (
        None
        if args.no_host_pi
        else discover_host_pi_layout(pi_bin=args.pi_bin, node_bin=args.node_bin)
    )
    pi_bundle: Path | None = None
    if args.pi_bundle is not None:
        candidate_bundle = args.pi_bundle.expanduser().resolve()
        if not candidate_bundle.is_file():
            raise FileNotFoundError(f"Pi bundle not found: {candidate_bundle}")
        pi_bundle = candidate_bundle
    options = EvalRunOptions(
        output_dir=args.output_dir.expanduser().resolve(),
        providers_file=providers_file,
        network=args.network,
        strip_git_history=not args.no_strip_git_history,
        gateway_ports=tuple(args.gateway_port),
        stall_check_interval_sec=stall_check_interval,
        stall_idle_threshold_sec=args.stall_idle_threshold,
        stall_repeat_error_threshold=args.stall_repeat_error_threshold,
        uv_cache_dir=uv_cache_dir,
        uv_python_dir=uv_python_dir,
        uv_bin=uv_bin,
        host_pi_layout=host_pi_layout,
        pi_bundle=pi_bundle,
        pi_package=args.pi_package,
        forward_host_proxy=not args.no_forward_proxy,
        allow_unsandboxed_repro=not args.disallow_unsandboxed_repro,
        opencode_bin=opencode_bin,
        agent_timeout_override_sec=args.agent_timeout,
        verifier_timeout_override_sec=args.verifier_timeout,
        rebuild_images=args.rebuild_images,
        resume=not args.no_resume,
        keep_containers=args.keep_containers,
        pricing_by_model=load_key_ledger_pricing(),
        extra_envs=_parse_env_pairs(args.env),
    )
    evaluator = DockerWorkflowEvaluator(options)
    results = asyncio.run(evaluator.run_matrix(tasks, arms, concurrency=args.concurrency))
    json_path, md_path, _ = write_scorecard_artifacts(
        options.output_dir,
        results,
        arm_order=[a.label for a in arms],
        task_order=[t.task_id for t in tasks],
        agent_timeout_sec=options.agent_timeout_override_sec,
    )
    print(f"Scorecard written to:\n  {md_path}\n  {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
