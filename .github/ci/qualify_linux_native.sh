#!/usr/bin/env bash
# The only administrative change is a temporary path-specific userns profile
# for a private copy of the qualification interpreter on the hosted VM.
set -euo pipefail

[[ "${GITHUB_ACTIONS:-}" == true && "${RUNNER_ENVIRONMENT:-}" == github-hosted &&
   "${RUNNER_OS:-}" == Linux && "$(id -u)" != 0 ]] || {
    echo "This qualification requires a non-root GitHub-hosted Linux VM." >&2
    exit 1
}
cd "$GITHUB_WORKSPACE"
native_python="$GITHUB_WORKSPACE/.venv/bin/ctl-native-python"
[[ "$native_python" =~ ^/[a-zA-Z0-9._/-]+$ && ! -e "$native_python" && ! -L "$native_python" ]]
restriction=/proc/sys/kernel/apparmor_restrict_unprivileged_userns
[[ "$(cat "$restriction")" == 1 ]]
command -v apparmor_parser >/dev/null || [[ -x /usr/sbin/apparmor_parser ]]
profile="$(mktemp "$RUNNER_TEMP/ctl-native-qualification.XXXXXX")"
loaded=0
cleanup() {
    local rc=$?
    trap - EXIT
    if [[ "$loaded" == 1 ]]; then
        sudo -n apparmor_parser -R "$profile" || rc=1
    fi
    rm -f -- "$profile" "$native_python" || rc=1
    [[ "$(cat "$restriction")" == 1 ]] || rc=1
    exit "$rc"
}
trap cleanup EXIT
install -m 0755 "$(readlink -f .venv/bin/python)" "$native_python"
# Canonical's application-specific unprivileged user namespace permission.
# No wildcard paths, global sysctl change, or change to other profiles.
cat >"$profile" <<EOF
abi <abi/4.0>,
include <tunables/global>
profile ctl-native-qualification "$native_python" flags=(unconfined) {
    userns,
}
EOF
sudo -n apparmor_parser -a "$profile"
loaded=1
[[ "$(cat "$restriction")" == 1 ]]
preflight_status=0
"$native_python" -B - <<'PY' || preflight_status=$?
import os
from pathlib import Path
import sys
from core.trainer.training_namespace_owner import _namespace_identity, probe_writable_startup

assert os.geteuid() != 0
assert Path(sys.prefix) == Path.cwd() / ".venv"
assert Path(sys.executable).resolve() == Path.cwd() / ".venv/bin/ctl-native-python"
label = Path("/proc/self/attr/current").read_text().strip()
assert label.split(" ", 1)[0] == "ctl-native-qualification", label
before = _namespace_identity()
probe_writable_startup()
assert _namespace_identity() == before
print("CI_WRITABLE_PREFLIGHT_PASSED", label, flush=True)
PY
if (( preflight_status != 0 )); then
    # Retain exact startup-stage/errno diagnostics even if admission is denied.
    diagnostic_status=0
    "$native_python" -B -m unittest tests.core.trainer.test_provider_native_integration.ProviderNativeIntegration.test_production_writable_provider_seals_retained_checkpoint -v || diagnostic_status=$?
    printf 'Writable preflight failed: %s; focused diagnostic exit: %s\n' "$preflight_status" "$diagnostic_status" >&2
    exit "$preflight_status"
fi
# Preserve the existing mandatory integration selection and all assertions.
"$native_python" -B -m unittest tests.core.trainer.test_provider_native_integration -v
