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

find_system_python() {
	if command_exists python3; then
		echo "python3"
		return 0
	fi
	if command_exists python; then
		echo "python"
		return 0
	fi
	die "Python 3 is required but was not found on PATH."
}

check_python_modules() {
	local python_cmd="$1"
	shift
	"$python_cmd" - "$@" <<'PY'
import importlib.util
import sys

missing = [name for name in sys.argv[1:] if importlib.util.find_spec(name) is None]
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

	if [[ -x "$VENV_DIR/bin/python" ]]; then
		python_cmd="$VENV_DIR/bin/python"
		venv_exists="yes"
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

	echo "Frontend dependencies are missing. Running npm install..."
	(cd "$FRONTEND_DIR" && npm install)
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
	case "${1:-}" in
		--ctk)
			run_ctk
			;;
		--web)
			run_web
			;;
		-h|--help|help|"")
			usage
			;;
		*)
			usage
			exit 1
			;;
	esac
}

main "$@"