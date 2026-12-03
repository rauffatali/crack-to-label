from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path


RELEASE_COMPONENTS = r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?:\.([1-9][0-9]*))?"
RELEASE_TAG_RE = re.compile(rf"v{RELEASE_COMPONENTS}")
PROJECT_VERSION_RE = re.compile(rf"{RELEASE_COMPONENTS}(?:\.dev(0|[1-9][0-9]*))?")


class UpdateError(Exception):
    pass


@dataclass(frozen=True)
class Version:
    major: int
    minor: int
    patch: int
    dev: int | None = None
    revision: int = 0

    @property
    def precedence(self) -> tuple[int, int, int, int, int, int]:
        if self.dev is None:
            return (self.major, self.minor, self.patch, self.revision, 1, 0)
        return (self.major, self.minor, self.patch, self.revision, 0, self.dev)


def parse_release_tag(value: str) -> Version:
    match = RELEASE_TAG_RE.fullmatch(value)
    if match is None:
        raise UpdateError(f"Invalid release tag {value!r}; expected vMAJOR.MINOR.PATCH[.REVISION].")
    return parse_project_version(value[1:])


def parse_project_version(value: str) -> Version:
    match = PROJECT_VERSION_RE.fullmatch(value)
    if match is None:
        raise UpdateError(
            f"Unsupported project version {value!r}; expected MAJOR.MINOR.PATCH[.REVISION][.devN]."
        )
    major, minor, patch, revision, dev = match.groups()
    return Version(int(major), int(minor), int(patch), dev=int(dev) if dev is not None else None,
                   revision=int(revision or 0))


def git(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=root,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    except OSError as error:
        raise UpdateError(f"Could not run Git: {error}") from error
    if check and result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or f"exit code {result.returncode}"
        raise UpdateError(f"git {' '.join(args)} failed: {detail}")
    return result


def current_version(root: Path) -> tuple[Version, str]:
    head = git(root, "rev-parse", "--verify", "HEAD").stdout.strip()
    tags = git(
        root,
        "tag",
        "--list",
        "--sort=refname",
        "--format=%(refname:short)",
        "v[0-9]*.[0-9]*.[0-9]*",
    ).stdout.splitlines()
    release_tags_at_head: list[str] = []
    for tag in tags:
        try:
            parse_release_tag(tag)
        except UpdateError:
            continue
        peeled = git(
            root,
            "rev-parse",
            "--verify",
            f"refs/tags/{tag}^{{commit}}",
            check=False,
        )
        if peeled.returncode == 0 and peeled.stdout.strip() == head:
            release_tags_at_head.append(tag)

    if len(release_tags_at_head) > 1:
        names = ", ".join(release_tags_at_head)
        raise UpdateError(
            f"Current checkout has ambiguous stable release tags at HEAD: {names}. "
            "Resolve the tags before switching versions."
        )
    if release_tags_at_head:
        tag = release_tags_at_head[0]
        return parse_release_tag(tag), tag

    try:
        with (root / "pyproject.toml").open("rb") as project_file:
            project = tomllib.load(project_file)
        value = str(project["project"]["version"])
    except (OSError, KeyError, tomllib.TOMLDecodeError) as error:
        raise UpdateError(f"Could not read project.version from pyproject.toml: {error}") from error

    return parse_project_version(value), value


def ensure_clean_tracked_files(root: Path) -> None:
    status = git(root, "status", "--porcelain", "--untracked-files=normal").stdout.splitlines()
    dirty = [line for line in status if line[:2] != "??"]
    if dirty:
        raise UpdateError("Working tree has local tracked changes. Commit or stash them before switching versions.")


def validate_direction(
    direction: str,
    target: Version,
    current: Version,
    current_label: str,
    tag: str,
) -> None:
    if direction == "upgrade" and target.precedence <= current.precedence:
        if target.precedence == current.precedence:
            raise UpdateError(f"{tag} is already the current version ({current_label}).")
        raise UpdateError(
            f"{tag} is not higher than the current version ({current_label}); "
            f"use --downgrade {tag}."
        )
    if direction == "downgrade" and target.precedence >= current.precedence:
        if target.precedence == current.precedence:
            raise UpdateError(f"{tag} is already the current version ({current_label}).")
        raise UpdateError(
            f"{tag} is not lower than the current version ({current_label}); "
            f"use --upgrade {tag}."
        )


def fetch_release_tag(root: Path, tag: str) -> str:
    ref = f"refs/tags/{tag}"
    remote_tag = git(root, "ls-remote", "--exit-code", "--refs", "origin", ref, check=False)
    if remote_tag.returncode == 2:
        raise UpdateError(f"Release tag {tag} was not found on origin.")
    if remote_tag.returncode != 0:
        raise UpdateError(f"Could not query origin for release tag {tag}.")

    fetched = git(root, "fetch", "origin", f"{ref}:{ref}", check=False)
    if fetched.returncode != 0:
        raise UpdateError(f"Could not fetch release tag {tag} from origin.")
    return git(root, "rev-parse", "--verify", f"{ref}^{{commit}}").stdout.strip()


def launch_target(root: Path, mode: str) -> int:
    if not mode:
        return 0

    child_env = os.environ.copy()
    child_env.pop("CTK_UPDATE_TARGET", None)

    if os.name == "nt":
        launcher = root / "run.bat"
        if not launcher.is_file():
            raise UpdateError(f"Target version does not contain {launcher.name}.")
        command = subprocess.list2cmdline([str(launcher), f"--{mode}"])
        command_line = f'{subprocess.list2cmdline([os.environ.get("COMSPEC", "cmd.exe")])} /d /c call {command}'
        return subprocess.run(command_line, cwd=root, env=child_env, check=False).returncode

    launcher = root / "run.sh"
    if not launcher.is_file():
        raise UpdateError(f"Target version does not contain {launcher.name}.")
    return subprocess.run(
        ["bash", str(launcher), f"--{mode}"], cwd=root, env=child_env, check=False
    ).returncode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Switch to an exact Crack-to-Label release tag.")
    parser.add_argument("--direction", choices=("upgrade", "downgrade"), required=True)
    parser.add_argument(
        "--target",
        default=os.environ.get("CTK_UPDATE_TARGET"),
        help="Release tag, for example v0.2.2",
    )
    parser.add_argument("--mode", choices=("", "ctk", "web"), default="")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.environ.pop("CTK_UPDATE_TARGET", None)
    root = Path(__file__).resolve().parents[1]

    try:
        if git(root, "rev-parse", "--is-inside-work-tree", check=False).returncode != 0:
            raise UpdateError("Versioned updates require a Git checkout.")

        if args.target is None:
            raise UpdateError("A release tag is required, for example v0.2.2.")
        current, current_label = current_version(root)
        target = parse_release_tag(args.target)
        validate_direction(args.direction, target, current, current_label, args.target)
        ensure_clean_tracked_files(root)
        target_commit = fetch_release_tag(root, args.target)

        git(root, "checkout", "--no-overwrite-ignore", "--detach", target_commit)
        actual_head = git(root, "rev-parse", "HEAD").stdout.strip()
        if actual_head != target_commit:
            raise UpdateError(
                f"Checkout verification failed: expected {target_commit}, got {actual_head}."
            )
        symbolic_head = git(root, "symbolic-ref", "-q", "HEAD", check=False)
        if symbolic_head.returncode != 1:
            raise UpdateError("Checkout verification failed: HEAD is not detached.")

        print(f"Checked out {args.target} at {actual_head}.")
        return launch_target(root, args.mode)
    except UpdateError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
