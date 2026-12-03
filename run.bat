@echo off
setlocal EnableExtensions EnableDelayedExpansion

set "SCRIPT_DIR=%~dp0"
pushd "%SCRIPT_DIR%" >nul || exit /b 1
set "REPO_ROOT=%CD%"
set "VENV_DIR=%REPO_ROOT%\.venv"
set "ROOT_REQUIREMENTS=%REPO_ROOT%\requirements.txt"
set "WEB_BACKEND_REQUIREMENTS=%REPO_ROOT%\gui\web\backend\requirements.txt"
set "FRONTEND_DIR=%REPO_ROOT%\gui\web\frontend"

set "MODE="
set "APP_MODE="
set "DO_UPDATE=0"
set "VERSION_ACTION="
set "CTK_UPDATE_TARGET="

:parse_args
if "%~1"=="" goto :args_done
if /I "%~1"=="--update" goto :parse_update
if /I "%~1"=="--upgrade" goto :parse_upgrade
if /I "%~1"=="--downgrade" goto :parse_downgrade
if /I "%~1"=="--ctk" set "MODE=--ctk" & set "APP_MODE=ctk" & shift & goto :parse_args
if /I "%~1"=="--web" set "MODE=--web" & set "APP_MODE=web" & shift & goto :parse_args
if /I "%~1"=="-h" goto :usage
if /I "%~1"=="--help" goto :usage
if /I "%~1"=="help" goto :usage
echo Error: Unknown option "%~1"
goto :usage

:parse_update
if defined VERSION_ACTION goto :conflicting_update_modes
set "DO_UPDATE=1"
shift
goto :parse_args

:parse_upgrade
if defined VERSION_ACTION goto :conflicting_update_modes
if "%DO_UPDATE%"=="1" goto :conflicting_update_modes
set "VERSION_ACTION=upgrade"
goto :parse_version_target

:parse_downgrade
if defined VERSION_ACTION goto :conflicting_update_modes
if "%DO_UPDATE%"=="1" goto :conflicting_update_modes
set "VERSION_ACTION=downgrade"

:parse_version_target
shift
rem Keep raw tag data out of the helper command line and preserve literal exclamation marks.
setlocal DisableDelayedExpansion
set "CTK_UPDATE_TARGET=%~1"
if not defined CTK_UPDATE_TARGET goto :missing_version_target
shift
goto :parse_args

:conflicting_update_modes
echo Error: Use only one of --update, --upgrade, or --downgrade.
goto :usage

:missing_version_target
echo Error: --upgrade and --downgrade require a release tag such as v0.2.2.
goto :usage

:args_done
if defined VERSION_ACTION goto :run_versioned_update
if "%DO_UPDATE%"=="1" call :update_repo || exit /b 1
if /I "%MODE%"=="--ctk" goto :run_ctk
if /I "%MODE%"=="--web" goto :run_web
if "%DO_UPDATE%"=="1" (
	echo Update complete.
	popd
	exit /b 0
)
goto :usage

:usage
echo Usage: run.bat [--update] [--ctk ^| --web]
echo        run.bat --update
echo        run.bat --upgrade TAG [--ctk ^| --web]
echo        run.bat --downgrade TAG [--ctk ^| --web]
echo Stable TAG accepts vMAJOR.MINOR.PATCH or vMAJOR.MINOR.PATCH.REVISION.
popd
exit /b 1

:run_versioned_update
call :find_python || exit /b 1
"%PYTHON_CMD%" %PYTHON_ARGS% "%REPO_ROOT%\scripts\versioned_update.py" --direction "%VERSION_ACTION%" --mode "%APP_MODE%"
set "VERSIONED_UPDATE_EXIT=%ERRORLEVEL%"
popd
exit /b %VERSIONED_UPDATE_EXIT%

:update_repo
where git >nul 2>nul
if errorlevel 1 (
	echo Error: git is required for --update but was not found on PATH.
	exit /b 1
)

git rev-parse --is-inside-work-tree >nul 2>nul
if errorlevel 1 (
	echo Error: This folder is not a git repository. --update requires a git checkout.
	exit /b 1
)

set "DIRTY_TRACKED=0"
for /f "delims=" %%G in ('git status --porcelain') do (
	set "LINE=%%G"
	if /I not "!LINE:~0,2!"=="??" set "DIRTY_TRACKED=1"
)
if "%DIRTY_TRACKED%"=="1" (
	echo Error: Working tree has local changes. Please commit/stash them before updating.
	exit /b 1
)

echo Updating repository...
git fetch --prune --tags
if errorlevel 1 exit /b 1

set "STABLE_BRANCH="
git show-ref --verify --quiet refs/remotes/origin/main
if not errorlevel 1 set "STABLE_BRANCH=main"
if "%STABLE_BRANCH%"=="" (
	git show-ref --verify --quiet refs/remotes/origin/master
	if not errorlevel 1 set "STABLE_BRANCH=master"
)

set "UPSTREAM="
for /f "delims=" %%U in ('git rev-parse --abbrev-ref --symbolic-full-name "@{u}" 2^>nul') do set "UPSTREAM=%%U"

if not "%UPSTREAM%"=="" (
	git pull --ff-only
	exit /b %ERRORLEVEL%
)

if not "%STABLE_BRANCH%"=="" (
	echo No upstream configured. Switching to %STABLE_BRANCH% and fast-forwarding...
	git show-ref --verify --quiet refs/heads/%STABLE_BRANCH%
	if not errorlevel 1 (
		git checkout %STABLE_BRANCH%
	) else (
		git checkout -B %STABLE_BRANCH% origin/%STABLE_BRANCH%
	)
	if errorlevel 1 exit /b 1
	git pull --ff-only
	exit /b %ERRORLEVEL%
)

echo Error: Could not determine a stable branch to update (expected origin/main or origin/master).
exit /b 1

:find_python
set "PYTHON_CMD="
set "PYTHON_ARGS="
where py >nul 2>nul
if not errorlevel 1 (
	py -3.12 -c "import sys; raise SystemExit(0 if (3, 12) <= sys.version_info < (3, 13) else 1)" >nul 2>nul
	if not errorlevel 1 (
		set "PYTHON_CMD=py"
		set "PYTHON_ARGS=-3.12"
		exit /b 0
	)
)
where python >nul 2>nul
if not errorlevel 1 (
	python -c "import sys; raise SystemExit(0 if (3, 12) <= sys.version_info < (3, 13) else 1)" >nul 2>nul
	if not errorlevel 1 (
		set "PYTHON_CMD=python"
		set "PYTHON_ARGS="
		exit /b 0
	)
)
echo Error: Python 3.12.x is required but was not found on PATH.
popd
exit /b 1
exit /b 0

:check_modules
"%PYTHON_CMD%" %PYTHON_ARGS% -c "import importlib, sys; missing=[]; exec('for name in sys.argv[1:]:\n try: importlib.import_module(name)\n except Exception: missing.append(name)'); raise SystemExit(1 if missing else 0)" %*
exit /b %ERRORLEVEL%

:prompt_python_target
set "INSTALL_TARGET="
if exist "%VENV_DIR%\Scripts\python.exe" (
	choice /c VSC /n /m "Missing Python packages. Install into the existing .venv, the system Python, or cancel? [V]env / [S]ystem / [C]ancel: "
) else (
	choice /c VSC /n /m "Missing Python packages. Create a local .venv, use the system Python, or cancel? [V]env / [S]ystem / [C]ancel: "
)
if errorlevel 3 goto :prompt_cancel
if errorlevel 2 set "INSTALL_TARGET=system" & goto :prompt_done
set "INSTALL_TARGET=venv"
:prompt_done
exit /b 0

:prompt_cancel
exit /b 1

:install_python
echo Installing Python dependencies...
"%PYTHON_CMD%" %PYTHON_ARGS% -m pip --version >nul 2>nul
if errorlevel 1 (
	echo Bootstrapping pip in the selected Python environment...
	"%PYTHON_CMD%" %PYTHON_ARGS% -m ensurepip --upgrade
	if errorlevel 1 exit /b 1
)
if /I "%MODE%"=="--web" (
	"%PYTHON_CMD%" %PYTHON_ARGS% -m pip install -r "%ROOT_REQUIREMENTS%" -r "%WEB_BACKEND_REQUIREMENTS%"
) else (
	"%PYTHON_CMD%" %PYTHON_ARGS% -m pip install -r "%ROOT_REQUIREMENTS%"
)
exit /b %ERRORLEVEL%

:ensure_python_setup
call :find_python || exit /b 1
set "SYSTEM_PYTHON_CMD=%PYTHON_CMD%"
set "SYSTEM_PYTHON_ARGS=%PYTHON_ARGS%"
if exist "%VENV_DIR%\Scripts\python.exe" (
	"%VENV_DIR%\Scripts\python.exe" -c "import sys; raise SystemExit(0 if (3, 12) <= sys.version_info < (3, 13) else 1)" >nul 2>nul
	if errorlevel 1 (
		echo Error: The existing .venv uses an unsupported Python version. Recreate it with Python 3.12.x.
		exit /b 1
	)
	set "PYTHON_CMD=%VENV_DIR%\Scripts\python.exe"
	set "PYTHON_ARGS="
) else (
	rem Keep the system interpreter unless the user chooses a new local venv.
)

if /I "%MODE%"=="--ctk" (
	call :check_modules customtkinter torch torchvision cv2 numpy PIL
) else (
	call :check_modules fastapi uvicorn customtkinter torch torchvision cv2 numpy PIL
)
if not errorlevel 1 exit /b 0

echo Python dependencies for %MODE% are missing.
call :prompt_python_target || exit /b 1
if /I "%INSTALL_TARGET%"=="system" (
	set "PYTHON_CMD=%SYSTEM_PYTHON_CMD%"
	set "PYTHON_ARGS=%SYSTEM_PYTHON_ARGS%"
)
if /I "%INSTALL_TARGET%"=="venv" (
	if not exist "%VENV_DIR%\Scripts\python.exe" (
		echo Creating a local virtual environment at %VENV_DIR%...
		"%PYTHON_CMD%" %PYTHON_ARGS% -m venv "%VENV_DIR%"
		if errorlevel 1 exit /b 1
	)
	set "PYTHON_CMD=%VENV_DIR%\Scripts\python.exe"
	set "PYTHON_ARGS="
)
call :install_python || exit /b 1

if /I "%MODE%"=="--ctk" (
	call :check_modules customtkinter torch torchvision cv2 numpy PIL
) else (
	call :check_modules fastapi uvicorn customtkinter torch torchvision cv2 numpy PIL
)
if errorlevel 1 (
	echo Error: Python dependencies are still missing after installation.
	exit /b 1
)
exit /b 0

:ensure_frontend_dependencies
if exist "%FRONTEND_DIR%\node_modules" exit /b 0
where npm >nul 2>nul || (
	echo Error: npm is required for the web UI but was not found on PATH.
	exit /b 1
)
echo Frontend dependencies are missing. Running npm ci...
pushd "%FRONTEND_DIR%" >nul || exit /b 1
call npm ci
set "NPM_STATUS=%ERRORLEVEL%"
popd >nul
exit /b %NPM_STATUS%

:run_ctk
call :ensure_python_setup || exit /b 1
echo Starting CTK app...
"%PYTHON_CMD%" %PYTHON_ARGS% "%REPO_ROOT%\main.py"
set "EXIT_STATUS=%ERRORLEVEL%"
popd
exit /b %EXIT_STATUS%

:run_web
call :ensure_python_setup || exit /b 1
call :ensure_frontend_dependencies || exit /b 1
set "CTL_PYTHON=%PYTHON_CMD%"
echo Starting web app...
pushd "%FRONTEND_DIR%" >nul || exit /b 1
call npm run desktop
set "EXIT_STATUS=%ERRORLEVEL%"
popd >nul
popd
exit /b %EXIT_STATUS%
