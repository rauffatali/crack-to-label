#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$SCRIPT_DIR"
VENV_DIR="$REPO_ROOT/.venv"
ROOT_REQUIREMENTS="$REPO_ROOT/requirements.txt"
WEB_BACKEND_REQUIREMENTS="$REPO_ROOT/gui/web/backend/requirements.txt"
FRONTEND_DIR="$REPO_ROOT/gui/web/frontend"

usage() {
	cat <<'EOF'
Usage:
	./run.sh --update
	./run.sh --update --ctk
	./run.sh --update --web
	./run.sh --upgrade TAG [--ctk|--web]
	./run.sh --downgrade TAG [--ctk|--web]
	Stable TAG accepts vMAJOR.MINOR.PATCH or vMAJOR.MINOR.PATCH.REVISION.
	./run.sh --ctk
	./run.sh --web
EOF
}

die() {
	echo "Error: $*" >&2
	exit 1
}

command_exists() {
	command -v "$1" >/dev/null 2>&1
}

update_repo() {
	if ! command_exists git; then
		die "git is required for --update but was not found on PATH."
	fi

	cd "$REPO_ROOT"

	if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
		die "This folder is not a git repository. --update requires a git checkout."
	fi

	local dirty_tracked="no"
	while IFS= read -r line; do
		[[ -z "$line" ]] && continue
		if [[ "${line:0:2}" != "??" ]]; then
			dirty_tracked="yes"
			break
		fi
	done < <(git status --porcelain)
	if [[ "$dirty_tracked" == "yes" ]]; then
		die "Working tree has local changes. Please commit/stash them before updating."
	fi

	echo "Updating repository..."
	git fetch --prune --tags

	local stable_branch=""
	if git show-ref --verify --quiet refs/remotes/origin/main; then
		stable_branch="main"
	elif git show-ref --verify --quiet refs/remotes/origin/master; then
		stable_branch="master"
	fi

	if git rev-parse --abbrev-ref --symbolic-full-name "@{u}" >/dev/null 2>&1; then
		git pull --ff-only
		return 0
	fi

	if [[ -n "$stable_branch" ]]; then
		echo "No upstream configured. Switching to $stable_branch and fast-forwarding..."
		if git show-ref --verify --quiet "refs/heads/$stable_branch"; then
			git checkout "$stable_branch"
		else
			git checkout -B "$stable_branch" "origin/$stable_branch"
		fi
		git pull --ff-only
		return 0
	fi

	die "Could not determine a stable branch to update (expected origin/main or origin/master)."
}

find_system_python() {
	local candidate
	for candidate in python3.12 python3 python; do
		if command_exists "$candidate" && python_is_supported "$candidate"; then
			echo "$candidate"
			return 0
		fi
	done
	die "Python 3.12.x is required but was not found on PATH."
}

python_is_supported() {
	local python_cmd="$1"
	"$python_cmd" -c 'import sys; raise SystemExit(0 if (3, 12) <= sys.version_info < (3, 13) else 1)' >/dev/null 2>&1
}

check_python_modules() {
	local python_cmd="$1"
	shift
	"$python_cmd" - "$@" <<'PY'
import importlib
import sys

missing = []
for name in sys.argv[1:]:
    try:
        importlib.import_module(name)
    except Exception:
        missing.append(name)
raise SystemExit(1 if missing else 0)
PY
}

prompt_python_target() {
	local existing_venv="$1"
	local answer

	while true; do
		if [[ "$existing_venv" == "yes" ]]; then
			read -r -p "Missing Python packages. Install into the existing .venv, the system Python, or cancel? [v/s/c]: " answer || return 1
		else
			read -r -p "Missing Python packages. Create a local .venv, use the system Python, or cancel? [v/s/c]: " answer || return 1
		fi

		case "${answer,,}" in
			v|venv|yes|y|"")
				echo "venv"
				return 0
				;;
			s|sys|system)
				echo "system"
				return 0
				;;
			c|cancel|n|no)
				return 1
				;;
		esac
	done
}

install_python_dependencies() {
	local python_cmd="$1"
	shift
	echo "Installing Python dependencies..."
	if ! "$python_cmd" -m pip --version >/dev/null 2>&1; then
		echo "Bootstrapping pip in the selected Python environment..."
		"$python_cmd" -m ensurepip --upgrade
	fi
	"$python_cmd" -m pip install -r "$ROOT_REQUIREMENTS" "$@"
}

ensure_python_setup() {
	local mode="$1"
	local python_cmd
	local modules=()
	local extra_requirements=()
	local venv_exists="no"

	if [[ -x "$VENV_DIR/bin/python" ]] && python_is_supported "$VENV_DIR/bin/python"; then
		python_cmd="$VENV_DIR/bin/python"
		venv_exists="yes"
	elif [[ -x "$VENV_DIR/bin/python" ]]; then
		die "The existing .venv uses an unsupported Python version. Recreate it with Python 3.12.x."
	else
		python_cmd="$(find_system_python)"
	fi

	case "$mode" in
		ctk)
			modules=(customtkinter torch torchvision cv2 numpy PIL)
			;;
		web)
			modules=(fastapi uvicorn customtkinter torch torchvision cv2 numpy PIL)
			extra_requirements=(-r "$WEB_BACKEND_REQUIREMENTS")
			;;
		*)
			die "Unknown mode: $mode"
			;;
	esac

	if check_python_modules "$python_cmd" "${modules[@]}"; then
		printf '%s\n' "$python_cmd"
		return 0
	fi

	echo "Python dependencies for --$mode are missing."
	local install_target
	install_target="$(prompt_python_target "$venv_exists")" || return 1

	if [[ "$install_target" == "venv" ]]; then
		if [[ ! -x "$VENV_DIR/bin/python" ]]; then
			echo "Creating a local virtual environment at $VENV_DIR..."
			"$python_cmd" -m venv "$VENV_DIR"
		fi
		python_cmd="$VENV_DIR/bin/python"
	fi

	install_python_dependencies "$python_cmd" "${extra_requirements[@]}"

	if ! check_python_modules "$python_cmd" "${modules[@]}"; then
		die "Python dependencies are still missing after installation."
	fi

	printf '%s\n' "$python_cmd"
}

ensure_frontend_dependencies() {
	if [[ -d "$FRONTEND_DIR/node_modules" ]]; then
		return 0
	fi

	if ! command_exists npm; then
		die "npm is required for the web UI but was not found on PATH."
	fi

	echo "Frontend dependencies are missing. Running npm ci..."
	(cd "$FRONTEND_DIR" && npm ci)
}

run_ctk() {
	local python_cmd
	python_cmd="$(ensure_python_setup ctk)"
	echo "Starting CTK app..."
	exec "$python_cmd" "$REPO_ROOT/main.py"
}

run_web() {
	local python_cmd
	python_cmd="$(ensure_python_setup web)"
	ensure_frontend_dependencies
	export CTL_PYTHON="$python_cmd"
	echo "Starting web app..."
	cd "$FRONTEND_DIR"
	exec npm run desktop
}

main() {
	local do_update="no"
	local version_action=""
	local target_version=""
	local mode=""

	while [[ $# -gt 0 ]]; do
		case "$1" in
			--update)
				if [[ -n "$version_action" ]]; then
					die "Use only one of --update, --upgrade, or --downgrade."
				fi
				do_update="yes"
				shift
				;;
			--upgrade|--downgrade)
				if [[ -n "$version_action" || "$do_update" == "yes" ]]; then
					die "Use only one of --update, --upgrade, or --downgrade."
				fi
				if [[ $# -lt 2 ]]; then
					die "$1 requires a release tag such as v0.2.2."
				fi
				version_action="${1#--}"
				target_version="$2"
				shift 2
				;;
			--ctk)
				mode="ctk"
				shift
				;;
			--web)
				mode="web"
				shift
				;;
			-h|--help|help)
				usage
				return 0
				;;
			"")
				shift
				;;
			*)
				usage
				return 1
				;;
		esac
	done

	if [[ -n "$version_action" ]]; then
		local python_cmd
		python_cmd="$(find_system_python)"
		"$python_cmd" "$REPO_ROOT/scripts/versioned_update.py" \
			--direction "$version_action" --target "$target_version" --mode "$mode"
		return $?
	fi

	if [[ "$do_update" == "yes" ]]; then
		update_repo
		if [[ -z "$mode" ]]; then
			echo "Update complete."
			return 0
		fi
	fi

	case "$mode" in
		ctk)
			run_ctk
			;;
		web)
			run_web
			;;
		"")
			usage
			return 1
			;;
	esac
}

main "$@"
