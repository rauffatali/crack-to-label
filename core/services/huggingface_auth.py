"""Shared Hugging Face authentication, access checks, and secret-safe persistence."""

from __future__ import annotations

import ipaddress
import os
import re
import tempfile
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from core.models.weights import get_repo_root


class HFErrorCode(str, Enum):
    MISSING_TOKEN = "missing_token"
    INVALID_TOKEN = "invalid_token"
    REPOSITORY_ACCESS_REQUIRED = "repository_access_required"
    REPOSITORY_ACCESS_PENDING = "repository_access_pending"
    REPOSITORY_ACCESS_DENIED = "repository_access_denied"
    REPOSITORY_TERMS_REQUIRED = "repository_terms_required"
    REPOSITORY_PRIVATE = "repository_private"
    REPOSITORY_NOT_FOUND = "repository_not_found"
    REVISION_NOT_FOUND = "revision_not_found"
    FILE_NOT_FOUND = "file_not_found"
    NETWORK_UNAVAILABLE = "network_unavailable"
    RATE_LIMITED = "rate_limited"
    LOCAL_CACHE_INCOMPLETE = "local_cache_incomplete"
    UNSUPPORTED_MODEL = "unsupported_model"
    MODEL_LOAD_FAILED = "model_load_failed"
    TOKEN_PERSISTENCE_FAILED = "token_persistence_failed"
    STALE_LOAD_ATTEMPT = "stale_load_attempt"


SAFE_MESSAGES: dict[HFErrorCode, str] = {
    HFErrorCode.MISSING_TOKEN: "A Hugging Face access token is required for this model.",
    HFErrorCode.INVALID_TOKEN: "The Hugging Face token was rejected or has expired.",
    HFErrorCode.REPOSITORY_ACCESS_REQUIRED: "This account does not have access to the selected Hugging Face repository.",
    HFErrorCode.REPOSITORY_ACCESS_PENDING: "Repository access is still pending on Hugging Face.",
    HFErrorCode.REPOSITORY_ACCESS_DENIED: "Hugging Face has not granted this account access to the repository.",
    HFErrorCode.REPOSITORY_TERMS_REQUIRED: "Accept the repository conditions on Hugging Face before retrying.",
    HFErrorCode.REPOSITORY_PRIVATE: "The selected repository is private or unavailable to this account.",
    HFErrorCode.REPOSITORY_NOT_FOUND: "The selected Hugging Face repository could not be found.",
    HFErrorCode.REVISION_NOT_FOUND: "The requested model revision is unavailable.",
    HFErrorCode.FILE_NOT_FOUND: "The required model file is unavailable in this repository.",
    HFErrorCode.NETWORK_UNAVAILABLE: "Hugging Face could not be reached. Check the network or local cache.",
    HFErrorCode.RATE_LIMITED: "Hugging Face temporarily rate-limited this request. Try again later.",
    HFErrorCode.LOCAL_CACHE_INCOMPLETE: "The local Hugging Face cache is incomplete and more files are required.",
    HFErrorCode.UNSUPPORTED_MODEL: "This model is not supported by the selected runner.",
    HFErrorCode.MODEL_LOAD_FAILED: "The model could not be loaded.",
    HFErrorCode.TOKEN_PERSISTENCE_FAILED: "The token was validated for this session but could not be saved to the project .env.",
    HFErrorCode.STALE_LOAD_ATTEMPT: "That model-load request is no longer active.",
}


class HFAuthError(RuntimeError):
    """Internal error retaining a cause while exposing only a stable code/message."""

    def __init__(self, code: HFErrorCode, cause: BaseException | None = None):
        super().__init__(SAFE_MESSAGES[code])
        self.code = code
        self.cause = cause

    @property
    def safe_message(self) -> str:
        return SAFE_MESSAGES[self.code]


@dataclass(frozen=True)
class TokenResolution:
    token: Optional[str]
    source: str

    @property
    def configured(self) -> bool:
        return bool(self.token)


@dataclass(frozen=True)
class HFValidationResult:
    account: Optional[str]
    repository_id: Optional[str]
    repository_access: bool
    revision: Optional[str] = None
    filename: Optional[str] = None


def _safe_status_code(exc: BaseException) -> Optional[int]:
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if status is None:
        status = getattr(exc, "status_code", None)
    try:
        return int(status) if status is not None else None
    except (TypeError, ValueError):
        return None


def classify_hf_exception(exc: BaseException, *, phase: str = "load") -> HFAuthError:
    """Map Hugging Face exceptions to a stable, secret-safe application error."""
    try:
        from huggingface_hub.errors import (
            EntryNotFoundError,
            GatedRepoError,
            LocalEntryNotFoundError,
            RepositoryNotFoundError,
            RevisionNotFoundError,
            HfHubHTTPError,
            OfflineModeIsEnabled,
        )
    except ImportError:  # pragma: no cover - optional dependency
        EntryNotFoundError = LocalEntryNotFoundError = RepositoryNotFoundError = RevisionNotFoundError = ()
        GatedRepoError = HfHubHTTPError = OfflineModeIsEnabled = ()

    if isinstance(exc, HFAuthError):
        return exc
    cause = getattr(exc, "__cause__", None)
    if cause is not None and cause is not exc:
        nested = classify_hf_exception(cause, phase=phase)
        if nested.code != HFErrorCode.MODEL_LOAD_FAILED:
            return nested
    if isinstance(exc, RevisionNotFoundError):
        return HFAuthError(HFErrorCode.REVISION_NOT_FOUND, exc)
    if isinstance(exc, (EntryNotFoundError,)):
        return HFAuthError(HFErrorCode.FILE_NOT_FOUND, exc)
    if isinstance(exc, LocalEntryNotFoundError):
        return HFAuthError(HFErrorCode.LOCAL_CACHE_INCOMPLETE, exc)
    if isinstance(exc, OfflineModeIsEnabled):
        return HFAuthError(HFErrorCode.NETWORK_UNAVAILABLE, exc)
    if isinstance(exc, RepositoryNotFoundError):
        code = HFErrorCode.REPOSITORY_PRIVATE if "private" in str(exc).lower() else HFErrorCode.REPOSITORY_NOT_FOUND
        return HFAuthError(code, exc)
    if isinstance(exc, GatedRepoError):
        return HFAuthError(
            HFErrorCode.INVALID_TOKEN if phase == "token" else HFErrorCode.REPOSITORY_ACCESS_REQUIRED,
            exc,
        )

    status = _safe_status_code(exc)
    text = str(exc).lower()
    if status == 401:
        return HFAuthError(HFErrorCode.INVALID_TOKEN, exc)
    if status == 429:
        return HFAuthError(HFErrorCode.RATE_LIMITED, exc)
    if status == 403 and phase == "token":
        return HFAuthError(HFErrorCode.INVALID_TOKEN, exc)
    if status == 403 or "gated" in text or "accept the conditions" in text:
        if "pending" in text:
            code = HFErrorCode.REPOSITORY_ACCESS_PENDING
        elif "terms" in text or "condition" in text:
            code = HFErrorCode.REPOSITORY_TERMS_REQUIRED
        elif "denied" in text:
            code = HFErrorCode.REPOSITORY_ACCESS_DENIED
        else:
            code = HFErrorCode.REPOSITORY_ACCESS_REQUIRED
        return HFAuthError(code, exc)
    if isinstance(exc, HfHubHTTPError) and status in {404}:
        return HFAuthError(HFErrorCode.REPOSITORY_NOT_FOUND, exc)
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)) or any(
        marker in text for marker in ("connection", "timeout", "temporarily unavailable", "network")
    ):
        return HFAuthError(HFErrorCode.NETWORK_UNAVAILABLE, exc)
    return HFAuthError(HFErrorCode.MODEL_LOAD_FAILED, exc)


def resolve_token(session: Any, *, include_cache: bool = True) -> TokenResolution:
    """Resolve a token without exposing it to callers outside the backend."""
    session_token = getattr(session, "hf_token", None)
    if session_token:
        return TokenResolution(str(session_token), "session")

    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        value = os.environ.get(name)
        if value:
            return TokenResolution(value, name)

    if include_cache:
        try:
            from huggingface_hub import get_token

            cached = get_token()
            if cached:
                return TokenResolution(cached, "cli_cache")
        except Exception:
            # Credential-cache failures must not prevent anonymous public loads.
            pass
    return TokenResolution(None, "none")


def validate_token_for_descriptor(token: str, descriptor: Any) -> HFValidationResult:
    """Validate identity, approved repository access, and required file metadata."""
    if not token or not token.strip():
        raise HFAuthError(HFErrorCode.MISSING_TOKEN)
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        try:
            identity = api.whoami(token=token)
        except Exception as exc:
            raise classify_hf_exception(exc, phase="token") from exc
        account = identity.get("name") or identity.get("preferred_username") or identity.get("username")

        repository_id = getattr(descriptor, "repository_id", None)
        revision = getattr(descriptor, "repository_revision", None)
        filename = getattr(descriptor, "repository_filename", None)
        if repository_id:
            try:
                info = api.model_info(repository_id, revision=revision, token=token, files_metadata=True)
                if filename:
                    siblings = getattr(info, "siblings", None) or []
                    names = {getattr(item, "rfilename", None) for item in siblings}
                    if names and filename not in names:
                        raise HFAuthError(HFErrorCode.FILE_NOT_FOUND)
            except HFAuthError:
                raise
            except Exception as exc:
                raise classify_hf_exception(exc, phase="repository") from exc
        return HFValidationResult(
            account=str(account) if account else None,
            repository_id=repository_id,
            repository_access=bool(repository_id),
            revision=revision,
            filename=filename,
        )
    except HFAuthError:
        raise
    except Exception as exc:
        raise classify_hf_exception(exc, phase="token") from exc


def persist_hf_token(token: str, env_path: Path | None = None) -> None:
    """Atomically update only the active HF_TOKEN line in the project .env."""
    if not token:
        raise HFAuthError(HFErrorCode.MISSING_TOKEN)
    path = env_path or (get_repo_root() / ".env")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        original = path.read_text(encoding="utf-8") if path.exists() else ""
        newline = "\r\n" if "\r\n" in original else "\n"
        lines = original.splitlines(keepends=True)
        pattern = re.compile(r"^(\s*)(?:export\s+)?HF_TOKEN\s*=.*?(\r?\n)?$")
        replaced = False
        output: list[str] = []
        for line in lines:
            if not line.lstrip().startswith("#") and pattern.match(line):
                if not replaced:
                    output.append(f"HF_TOKEN={token}{newline}")
                    replaced = True
                continue
            output.append(line)
        if not replaced:
            if output and not output[-1].endswith(("\n", "\r")):
                output.append(newline)
            output.append(f"HF_TOKEN={token}{newline}")

        fd, temp_name = tempfile.mkstemp(prefix=".env.", suffix=".tmp", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
                handle.write("".join(output))
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.chmod(temp_name, 0o600)
            except OSError:
                pass
            os.replace(temp_name, path)
        finally:
            try:
                if os.path.exists(temp_name):
                    os.unlink(temp_name)
            except OSError:
                pass
    except HFAuthError:
        raise
    except Exception as exc:
        raise HFAuthError(HFErrorCode.TOKEN_PERSISTENCE_FAILED, exc) from exc


def is_loopback_request(request: Any) -> bool:
    """Reject token submission from non-loopback clients."""
    bound_host = os.environ.get("CTL_BACKEND_HOST", "127.0.0.1")
    if str(bound_host).lower() not in {"localhost", "127.0.0.1", "::1"}:
        try:
            if not ipaddress.ip_address(str(bound_host)).is_loopback:
                return False
        except ValueError:
            return False
    host = getattr(getattr(request, "client", None), "host", None)
    if not host:
        return False
    if str(host).lower() in {"localhost", "testclient"}:
        return True
    try:
        return ipaddress.ip_address(str(host)).is_loopback
    except ValueError:
        return False
