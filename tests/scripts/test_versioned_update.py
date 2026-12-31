from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
UPDATER_SOURCE = REPOSITORY_ROOT / "scripts" / "versioned_update.py"
GIT_CONFIG_TEMP = tempfile.TemporaryDirectory(prefix="ctk-git-config-")
GIT_CONFIG_ROOT = Path(GIT_CONFIG_TEMP.name)
GIT_HOME = GIT_CONFIG_ROOT / "home"
GIT_XDG_CONFIG_HOME = GIT_CONFIG_ROOT / "xdg"
GIT_HOOKS = GIT_CONFIG_ROOT / "hooks"
GIT_TEMPLATES = GIT_CONFIG_ROOT / "templates"
GIT_GLOBAL_CONFIG = GIT_CONFIG_ROOT / "empty.gitconfig"
for directory in (GIT_HOME, GIT_XDG_CONFIG_HOME, GIT_HOOKS, GIT_TEMPLATES):
    directory.mkdir()
GIT_GLOBAL_CONFIG.write_text("", encoding="utf-8")
GIT_ENV = {
    key: value
    for key, value in os.environ.items()
    if not key.startswith("GIT_CONFIG_")
    and key not in {
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_COMMON_DIR",
        "GIT_TEMPLATE_DIR",
        "GIT_AUTHOR_NAME",
        "GIT_AUTHOR_EMAIL",
        "GIT_AUTHOR_DATE",
        "GIT_COMMITTER_NAME",
        "GIT_COMMITTER_EMAIL",
        "GIT_COMMITTER_DATE",
    }
}
GIT_ENV.update(
    {
        "HOME": str(GIT_HOME),
        "USERPROFILE": str(GIT_HOME),
        "XDG_CONFIG_HOME": str(GIT_XDG_CONFIG_HOME),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": str(GIT_GLOBAL_CONFIG),
        "GIT_TEMPLATE_DIR": str(GIT_TEMPLATES),
    }
)
SPEC = importlib.util.spec_from_file_location("versioned_update", UPDATER_SOURCE)
assert SPEC is not None and SPEC.loader is not None
versioned_update = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = versioned_update
SPEC.loader.exec_module(versioned_update)


def git(cwd: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=GIT_ENV,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return result.stdout.strip()


def configure_repository(path: Path) -> None:
    git(path, "config", "user.name", "Updater Test")
    git(path, "config", "user.email", "updater-test@example.invalid")
    git(path, "config", "commit.gpgSign", "false")
    git(path, "config", "tag.gpgSign", "false")
    git(path, "config", "core.hooksPath", str(GIT_HOOKS))


def assert_detached(test_case: unittest.TestCase, cwd: Path) -> None:
    result = subprocess.run(
        ["git", "symbolic-ref", "-q", "HEAD"],
        cwd=cwd,
        env=GIT_ENV,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    test_case.assertEqual(result.returncode, 1, result.stdout + result.stderr)


def make_repository(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "source"
    source.mkdir()
    git(source, "init", "--initial-branch=main")
    configure_repository(source)

    (source / "pyproject.toml").write_text(
        '[project]\nname = "crack-to-label"\nversion = "0.1.0"\n', encoding="utf-8"
    )
    (source / ".gitignore").write_text("ignored-conflict.txt\n", encoding="utf-8")
    (source / "release.txt").write_text("v0.2.2\n", encoding="utf-8")
    (source / "run.sh").write_text(
        '#!/usr/bin/env bash\n'
        'printf "%s" "$1" > launched.txt\n'
        'if [[ ${CTK_UPDATE_TARGET+x} ]]; then printf present > target-env-probe.txt; '
        'else printf absent > target-env-probe.txt; fi\n',
        encoding="utf-8",
    )
    (source / "run.bat").write_text(
        "@echo off\r\n"
        "if defined CTK_UPDATE_TARGET (echo present>target-env-probe.txt) "
        "else (echo absent>target-env-probe.txt)\r\n"
        "echo %1>launched.txt\r\n",
        encoding="utf-8",
    )
    git(source, "add", ".")
    git(source, "commit", "-m", "release v0.2.2")
    git(source, "tag", "-a", "v0.2.2", "-m", "release v0.2.2")

    (source / "pyproject.toml").write_text(
        '[project]\nname = "crack-to-label"\nversion = "0.2.3.dev0"\n', encoding="utf-8"
    )
    (source / "release.txt").write_text("main development\n", encoding="utf-8")
    shutil.copy2(REPOSITORY_ROOT / "run.bat", source / "run.bat")
    shutil.copy2(REPOSITORY_ROOT / "run.sh", source / "run.sh")
    git(source, "add", ".")
    git(source, "commit", "-m", "begin v0.2.3 development")

    git(source, "switch", "-c", "release-v0.2.3")
    (source / "pyproject.toml").write_text(
        '[project]\nname = "crack-to-label"\nversion = "0.2.3"\n', encoding="utf-8"
    )
    (source / "release.txt").write_text("v0.2.3\n", encoding="utf-8")
    (source / "release-only.txt").write_text("target-only\n", encoding="utf-8")
    (source / "ignored-conflict.txt").write_text("target version\n", encoding="utf-8")
    git(source, "add", ".")
    git(source, "add", "-f", "ignored-conflict.txt")
    git(source, "commit", "-m", "release v0.2.3")
    git(source, "tag", "-a", "v0.2.3", "-m", "release v0.2.3")
    git(source, "switch", "main")

    origin = tmp_path / "origin.git"
    subprocess.run(
        ["git", "clone", "--bare", str(source), str(origin)],
        env=GIT_ENV,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    configure_repository(origin)
    client = tmp_path / "client"
    subprocess.run(
        ["git", "clone", str(origin), str(client)],
        env=GIT_ENV,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    configure_repository(client)
    helper = client / "scripts" / "versioned_update.py"
    helper.parent.mkdir(parents=True)
    shutil.copy2(UPDATER_SOURCE, helper)
    return source, client


def invoke(
    client: Path,
    direction: str,
    target: str,
    mode: str = "",
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    helper = client / "scripts" / "versioned_update.py"
    return subprocess.run(
        [
            sys.executable,
            str(helper),
            "--direction",
            direction,
            "--target",
            target,
            "--mode",
            mode,
        ],
        cwd=client,
        env=GIT_ENV if env is None else env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


class VersionedUpdateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.tmp_path = Path(self.temp_dir.name)
        _, self.client = make_repository(self.tmp_path)
        self.assertEqual(GIT_ENV["GIT_CONFIG_NOSYSTEM"], "1")
        self.assertEqual(GIT_ENV["GIT_CONFIG_GLOBAL"], str(GIT_GLOBAL_CONFIG))
        self.assertEqual(GIT_ENV["GIT_TEMPLATE_DIR"], str(GIT_TEMPLATES))
        self.assertEqual(GIT_ENV["HOME"], str(GIT_HOME))
        self.assertEqual(GIT_ENV["XDG_CONFIG_HOME"], str(GIT_XDG_CONFIG_HOME))
        self.assertEqual(git(self.client, "config", "--bool", "--get", "commit.gpgSign"), "false")
        self.assertEqual(git(self.client, "config", "--bool", "--get", "tag.gpgSign"), "false")
        self.assertEqual(
            Path(git(self.client, "config", "--path", "--get", "core.hooksPath")).resolve(),
            GIT_HOOKS.resolve(),
        )

    def test_version_ordering_handles_numeric_components_and_dev_versions(self) -> None:
        low = versioned_update.parse_release_tag("v0.2.9")
        high = versioned_update.parse_release_tag("v0.2.10")
        dev = versioned_update.parse_project_version("0.2.10.dev0")

        self.assertLess(low.precedence, high.precedence)
        self.assertLess(dev.precedence, high.precedence)
        patch_dev = versioned_update.parse_project_version("0.2.15.1.dev0")
        patch = versioned_update.parse_release_tag("v0.2.15.1")
        self.assertLess(versioned_update.parse_release_tag("v0.2.15").precedence, patch_dev.precedence)
        self.assertLess(patch_dev.precedence, patch.precedence)
        lake_dev = versioned_update.parse_project_version("0.2.16.dev0")
        self.assertLess(patch.precedence, lake_dev.precedence)
        self.assertLess(lake_dev.precedence, versioned_update.parse_release_tag("v0.2.16").precedence)
        for invalid in ("v0.2.15.0", "v0.2.15.01", "v0.2.15.1.dev0", "v0.2.15.1.1"):
            with self.subTest(invalid=invalid), self.assertRaises(versioned_update.UpdateError):
                versioned_update.parse_release_tag(invalid)

    def test_revision_bootstrap_preserves_files_and_enables_directional_switching(self) -> None:
        source = self.tmp_path / "source"
        origin = self.tmp_path / "origin.git"
        client = self.tmp_path / "legacy client"
        legacy = os.environ.get("CTL_LEGACY_RELEASE_SOURCE")
        (source / "scripts").mkdir()

        def commit_release(version, release_source, include_launchers=True):
            (source / "pyproject.toml").write_text(f'[project]\nversion = "{version}"\n', encoding="utf-8")
            shutil.copyfile(release_source / "scripts" / "versioned_update.py", source / "scripts" / "versioned_update.py")
            if include_launchers:
                for launcher in ("run.bat", "run.sh"):
                    shutil.copyfile(release_source / launcher, source / launcher)
            git(source, "add", "pyproject.toml", "scripts/versioned_update.py", "run.bat", "run.sh")
            git(source, "commit", "-m", f"fixture {version}")
            git(source, "tag", "-a", f"v{version}", "-m", f"fixture {version}")

        def launch(tag):
            command = ["cmd", "/d", "/c", "run.bat"] if os.name == "nt" else ["bash", "./run.sh"]
            return subprocess.run([*command, "--upgrade", tag, "--web"], cwd=client, env=GIT_ENV,
                                  text=True, capture_output=True, timeout=60, check=False)

        with (source / ".gitignore").open("a", encoding="utf-8") as ignore:
            ignore.write("settings.local\n")
        git(source, "add", ".gitignore")
        git(source, "commit", "-m", "preserve installation-local settings")
        commit_release("0.2.15", Path(legacy) if legacy else REPOSITORY_ROOT)
        git(source, "push", str(origin), "refs/tags/v0.2.15")
        git(self.tmp_path, "clone", "--no-tags", "--branch", "v0.2.15", str(origin), str(client))
        configure_repository(client)
        settings, dataset = client / "settings.local", client / "project-data.bin"
        settings.write_bytes(b"fixture configuration")
        dataset.write_bytes(b"fixture data")

        commit_release("0.2.15.1", REPOSITORY_ROOT)
        next_release = git(source, "rev-parse", "refs/tags/v0.2.15.1^{commit}")
        (source / "run.sh").write_text('printf "%s" "$1" > launched.txt\n', encoding="utf-8")
        (source / "run.bat").write_text("@echo off\necho %1>launched.txt\n", encoding="utf-8")
        commit_release("0.2.16", REPOSITORY_ROOT, include_launchers=False)
        git(source, "push", str(origin), "refs/tags/v0.2.15.1", "refs/tags/v0.2.16")

        if legacy:
            old = launch("v0.2.15.1")
            self.assertNotEqual(old.returncode, 0)
            self.assertIn("Invalid release tag", old.stdout + old.stderr)
            self.assertEqual(git(client, "describe", "--tags", "--exact-match", "HEAD"), "v0.2.15")
        self.assertEqual(git(client, "remote", "get-url", "origin"), str(origin))
        self.assertEqual(git(client, "status", "--porcelain", "--untracked-files=no"), "")
        git(client, "fetch", "--no-tags", "origin", "refs/tags/v0.2.15.1:refs/tags/v0.2.15.1")
        git(client, "checkout", "--no-overwrite-ignore", "--detach", "refs/tags/v0.2.15.1^{commit}")
        self.assertEqual(git(client, "describe", "--tags", "--exact-match", "HEAD"), "v0.2.15.1")
        self.assertEqual(git(client, "rev-parse", "HEAD"), next_release)
        assert_detached(self, client)
        future = launch("v0.2.16")
        self.assertEqual(future.returncode, 0, future.stdout + future.stderr)
        self.assertEqual((client / "launched.txt").read_text().strip(), "--web")
        self.assertEqual(git(client, "describe", "--tags", "--exact-match", "HEAD"), "v0.2.16")
        wrong = invoke(client, "upgrade", "v0.2.15.1")
        self.assertNotEqual(wrong.returncode, 0)
        self.assertIn("use --downgrade", wrong.stderr)
        downgrade = invoke(client, "downgrade", "v0.2.15.1")
        self.assertEqual(downgrade.returncode, 0, downgrade.stderr)
        self.assertEqual(git(client, "rev-parse", "HEAD"), next_release)
        self.assertEqual(settings.read_bytes(), b"fixture configuration")
        self.assertEqual(dataset.read_bytes(), b"fixture data")

    def test_project_version_is_used_when_head_has_no_stable_release_tag(self) -> None:
        current, label = versioned_update.current_version(self.client)

        self.assertEqual(label, "0.2.3.dev0")
        self.assertEqual(current, versioned_update.parse_project_version("0.2.3.dev0"))

    def test_single_lightweight_release_tag_is_current(self) -> None:
        git(self.client, "tag", "v0.2.4")

        current, label = versioned_update.current_version(self.client)

        self.assertEqual(label, "v0.2.4")
        self.assertEqual(current, versioned_update.parse_release_tag("v0.2.4"))

    def test_single_annotated_release_tag_is_current(self) -> None:
        git(self.client, "tag", "-a", "v0.2.4", "-m", "release v0.2.4")

        current, label = versioned_update.current_version(self.client)

        self.assertEqual(label, "v0.2.4")
        self.assertEqual(current, versioned_update.parse_release_tag("v0.2.4"))

    def test_multiple_release_tags_at_head_fail_before_remote_or_ref_mutation(self) -> None:
        git(self.client, "tag", "v1.0.0")
        git(self.client, "tag", "-a", "v2.0.0", "-m", "release v2.0.0")
        git(self.client, "remote", "set-url", "origin", str(self.tmp_path / "missing-origin.git"))
        original_head = git(self.client, "rev-parse", "HEAD")
        original_refs = git(self.client, "show-ref")
        original_status = git(self.client, "status", "--porcelain")

        result = invoke(self.client, "upgrade", "v0.2.4")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ambiguous stable release tags at HEAD: v1.0.0, v2.0.0", result.stderr)
        self.assertNotIn("Could not query origin", result.stderr)
        self.assertEqual(git(self.client, "rev-parse", "HEAD"), original_head)
        self.assertEqual(git(self.client, "show-ref"), original_refs)
        self.assertEqual(git(self.client, "status", "--porcelain"), original_status)

    def test_upgrade_checks_out_exact_higher_release(self) -> None:
        target_commit = git(self.client, "rev-parse", "v0.2.3^{commit}")

        result = invoke(self.client, "upgrade", "v0.2.3")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(git(self.client, "rev-parse", "HEAD"), target_commit)
        assert_detached(self, self.client)
        self.assertIn("Checked out v0.2.3", result.stdout)

    def test_update_finishes_before_running_the_replacement_launcher(self) -> None:
        source = self.tmp_path / "source"
        (source / "run.bat").write_text("@echo off\necho launched>launched.txt\n", encoding="utf-8")
        (source / "run.sh").write_text("#!/usr/bin/env bash\nprintf launched > launched.txt\n", encoding="utf-8")
        git(source, "add", "run.bat", "run.sh")
        git(source, "commit", "-m", "replace both launchers")
        git(source, "push", str(self.tmp_path / "origin.git"), "main")
        command = ["cmd", "/d", "/c", "run.bat"] if os.name == "nt" else ["bash", "./run.sh"]

        result = subprocess.run(
            [*command, "--update"], cwd=self.client, env=GIT_ENV,
            text=True, capture_output=True, timeout=60, check=False,
        )

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(git(self.client, "rev-parse", "HEAD"), git(source, "rev-parse", "HEAD"))
        self.assertIn("Update complete.", result.stdout)
        self.assertFalse((self.client / "launched.txt").exists())

    def test_downgrade_checks_out_release_and_launches_its_launcher(self) -> None:
        target_commit = git(self.client, "rev-parse", "v0.2.2^{commit}")
        child_environment = GIT_ENV.copy()
        child_environment["CTK_UPDATE_TARGET"] = "v9.9.9"

        result = invoke(self.client, "downgrade", "v0.2.2", "web", env=child_environment)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(git(self.client, "rev-parse", "HEAD"), target_commit)
        assert_detached(self, self.client)
        self.assertEqual((self.client / "launched.txt").read_text(encoding="utf-8").strip(), "--web")
        self.assertEqual(
            (self.client / "target-env-probe.txt").read_text(encoding="utf-8").strip(), "absent"
        )

    @unittest.skipUnless(os.name == "nt", "requires cmd.exe")
    def test_windows_launcher_finishes_after_its_file_is_replaced(self) -> None:
        target_commit = git(self.client, "rev-parse", "v0.2.2^{commit}")
        command = f'call "{self.client / "run.bat"}" --downgrade v0.2.2 --web'

        result = subprocess.run(
            command,
            cwd=self.client,
            env=GIT_ENV,
            shell=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(git(self.client, "rev-parse", "HEAD"), target_commit)
        assert_detached(self, self.client)
        self.assertEqual((self.client / "launched.txt").read_text(encoding="utf-8").strip(), "--web")
        self.assertEqual(
            (self.client / "target-env-probe.txt").read_text(encoding="utf-8").strip(), "absent"
        )

    @unittest.skipUnless(os.name == "nt", "requires cmd.exe")
    def test_windows_hostile_target_is_data_and_does_not_run_a_command(self) -> None:
        original_head = git(self.client, "rev-parse", "HEAD")
        original_refs = git(self.client, "show-ref")
        original_status = git(self.client, "status", "--porcelain")
        hostile_targets = (
            "v0.2.3&echo INJECTED>cmd-injected-amp.txt",
            "v0.2.3|echo INJECTED>cmd-injected-pipe.txt",
            "v0.2.3>cmd-injected-gt.txt",
            "v0.2.3<cmd-injected-lt.txt",
            "v0.2.3^&echo INJECTED>cmd-injected-caret.txt",
            "v0.2.3(whatever)",
            'v0.2.3"embedded',
            "v0.2.3 with spaces",
            "v0.2.3!CTK_HOSTILE_MARKER!",
            "v0.2.3%CTK_HOSTILE_MARKER%",
            "--help",
            "-",
            "refs/heads/main",
        )

        for hostile_target in hostile_targets:
            with self.subTest(target=hostile_target):
                command = (
                    f'"{os.environ.get("COMSPEC", "cmd.exe")}" /d /v:off /s /c '
                    f'""{self.client / "run.bat"}" --upgrade "%CTK_HOSTILE_TARGET%""'
                )
                environment = GIT_ENV.copy()
                environment["CTK_HOSTILE_MARKER"] = "EXPANDED"
                environment["CTK_HOSTILE_TARGET"] = hostile_target
                result = subprocess.run(
                    command,
                    executable=os.environ.get("COMSPEC", "cmd.exe"),
                    cwd=self.client,
                    env=environment,
                    shell=False,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=False,
                )

                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("Invalid release tag", result.stderr)
                self.assertIn(f"Invalid release tag {hostile_target!r}", result.stderr)
                self.assertEqual(list(self.client.glob("cmd-injected-*.txt")), [])
                self.assertEqual(git(self.client, "rev-parse", "HEAD"), original_head)
                self.assertEqual(git(self.client, "show-ref"), original_refs)
                self.assertEqual(git(self.client, "status", "--porcelain"), original_status)

    def test_wrong_direction_warns_without_switching(self) -> None:
        cases = (
            ("upgrade", "v0.2.2", "use --downgrade"),
            ("downgrade", "v0.2.3", "use --upgrade"),
        )
        for direction, target, expected_hint in cases:
            with self.subTest(direction=direction, target=target), tempfile.TemporaryDirectory() as temp:
                _, client = make_repository(Path(temp))
                original_head = git(client, "rev-parse", "HEAD")

                result = invoke(client, direction, target)

                self.assertNotEqual(result.returncode, 0)
                self.assertIn(expected_hint, result.stderr)
                self.assertEqual(git(client, "rev-parse", "HEAD"), original_head)

    def test_wrong_direction_does_not_fetch_or_create_target_tag(self) -> None:
        git(self.client, "tag", "-d", "v0.2.2")
        original_head = git(self.client, "rev-parse", "HEAD")

        result = invoke(self.client, "upgrade", "v0.2.2")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("use --downgrade", result.stderr)
        self.assertEqual(git(self.client, "rev-parse", "HEAD"), original_head)
        self.assertNotIn("refs/tags/v0.2.2", git(self.client, "show-ref", "--tags"))

    def test_equal_target_does_not_query_origin(self) -> None:
        git(self.client, "checkout", "--detach", "v0.2.2")
        git(self.client, "remote", "set-url", "origin", str(self.tmp_path / "missing-origin.git"))

        result = invoke(self.client, "upgrade", "v0.2.2")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("already the current version (v0.2.2)", result.stderr)
        self.assertNotIn("Could not query origin", result.stderr)

    def test_remote_query_failure_is_not_reported_as_a_missing_tag(self) -> None:
        secret_path = self.tmp_path / "private-remote-path.git"
        git(self.client, "remote", "set-url", "origin", str(secret_path))

        result = invoke(self.client, "upgrade", "v0.2.3")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Could not query origin", result.stderr)
        self.assertNotIn("not found on origin", result.stderr)
        self.assertNotIn(str(secret_path), result.stderr)

    def test_fetch_failure_is_reported_without_remote_diagnostics(self) -> None:
        secret_path = self.tmp_path / "private-origin.git"
        subprocess.run(
            ["git", "clone", "--bare", str(self.tmp_path / "origin.git"), str(secret_path)],
            env=GIT_ENV,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        git(self.client, "tag", "-f", "v0.2.3", "v0.2.2^{commit}")
        git(self.client, "remote", "set-url", "origin", str(secret_path))

        result = invoke(self.client, "upgrade", "v0.2.3")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Could not fetch release tag v0.2.3 from origin", result.stderr)
        self.assertNotIn(str(secret_path), result.stderr)
        self.assertEqual(git(self.client, "rev-parse", "HEAD"), git(self.client, "rev-parse", "main"))

    def test_release_tag_overrides_stale_metadata_at_exact_release(self) -> None:
        git(self.client, "checkout", "--detach", "v0.2.2")
        original_head = git(self.client, "rev-parse", "HEAD")

        result = invoke(self.client, "upgrade", "v0.2.2")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("already the current version (v0.2.2)", result.stderr)
        self.assertEqual(git(self.client, "rev-parse", "HEAD"), original_head)

    def test_tracked_edits_are_preserved_and_block_switching(self) -> None:
        original_head = git(self.client, "rev-parse", "HEAD")
        (self.client / "release.txt").write_text("local edit\n", encoding="utf-8")

        result = invoke(self.client, "downgrade", "v0.2.2")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("local tracked changes", result.stderr)
        self.assertEqual(git(self.client, "rev-parse", "HEAD"), original_head)
        self.assertEqual((self.client / "release.txt").read_text(encoding="utf-8"), "local edit\n")

    def test_staged_tracked_edits_are_preserved_and_block_switching(self) -> None:
        original_head = git(self.client, "rev-parse", "HEAD")
        (self.client / "release.txt").write_text("staged local edit\n", encoding="utf-8")
        git(self.client, "add", "release.txt")

        result = invoke(self.client, "downgrade", "v0.2.2")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("local tracked changes", result.stderr)
        self.assertEqual(git(self.client, "rev-parse", "HEAD"), original_head)
        self.assertEqual((self.client / "release.txt").read_text(encoding="utf-8"), "staged local edit\n")
        self.assertTrue(git(self.client, "diff", "--cached", "--", "release.txt"))

    def test_successful_switch_preserves_nonconflicting_untracked_and_ignored_files(self) -> None:
        untracked = self.client / "local-notes.txt"
        ignored = self.client / "local-cache.txt"
        untracked.write_text("keep untracked\n", encoding="utf-8")
        exclude = self.client / ".git" / "info" / "exclude"
        exclude.parent.mkdir(parents=True, exist_ok=True)
        exclude.write_text("local-cache.txt\n", encoding="utf-8")
        ignored.write_text("keep ignored\n", encoding="utf-8")

        result = invoke(self.client, "downgrade", "v0.2.2")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(untracked.read_text(encoding="utf-8"), "keep untracked\n")
        self.assertEqual(ignored.read_text(encoding="utf-8"), "keep ignored\n")
        assert_detached(self, self.client)

    def test_checkout_conflict_preserves_untracked_file(self) -> None:
        original_head = git(self.client, "rev-parse", "HEAD")
        conflict = self.client / "release-only.txt"
        conflict.write_text("keep me\n", encoding="utf-8")

        result = invoke(self.client, "upgrade", "v0.2.3")

        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(git(self.client, "rev-parse", "HEAD"), original_head)
        self.assertEqual(conflict.read_text(encoding="utf-8"), "keep me\n")

    def test_checkout_conflict_preserves_ignored_file(self) -> None:
        original_head = git(self.client, "rev-parse", "HEAD")
        conflict = self.client / "ignored-conflict.txt"
        conflict.write_text("keep ignored data\n", encoding="utf-8")

        result = invoke(self.client, "upgrade", "v0.2.3")

        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(git(self.client, "rev-parse", "HEAD"), original_head)
        self.assertEqual(conflict.read_text(encoding="utf-8"), "keep ignored data\n")

    def test_missing_or_malformed_release_does_not_switch(self) -> None:
        original_head = git(self.client, "rev-parse", "HEAD")

        malformed = invoke(self.client, "upgrade", "0.2.4")
        missing = invoke(self.client, "upgrade", "v0.2.4")

        self.assertNotEqual(malformed.returncode, 0)
        self.assertIn("Invalid release tag", malformed.stderr)
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn("not found on origin", missing.stderr)
        self.assertEqual(git(self.client, "rev-parse", "HEAD"), original_head)


if __name__ == "__main__":
    unittest.main()
