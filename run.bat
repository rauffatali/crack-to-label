@echo off
setlocal EnableExtensions EnableDelayedExpansion

set "SCRIPT_DIR=%~dp0"
pushd "%SCRIPT_DIR%" >nul || exit /b 1
set "REPO_ROOT=%CD%"
set "VENV_DIR=%REPO_ROOT%\.venv"
set "ROOT_REQUIREMENTS=%REPO_ROOT%\requirements.txt"
set "WEB_BACKEND_REQUIREMENTS=%REPO_ROOT%\gui\web\backend\requirements.txt"
set "FRONTEND_DIR=%REPO_ROOT%\gui\web\frontend"

set "MODE=%~1"
if /I "%MODE%"=="--ctk" goto :run_ctk
if /I "%MODE%"=="--web" goto :run_web
if /I "%MODE%"=="-h" goto :usage
if /I "%MODE%"=="--help" goto :usage
if /I "%MODE%"=="help" goto :usage
goto :usage

:usage
echo Usage: run.bat --ctk ^| --web
popd
exit /b 1

:find_python
set "PYTHON_CMD=python"
set "PYTHON_ARGS="
where python >nul 2>nul
if errorlevel 1 (
	echo Error: Python 3 is required but was not found on PATH.
	popd
	exit /b 1
)
exit /b 0

:check_modules
"%PYTHON_CMD%" %PYTHON_ARGS% -c "import importlib.util, sys; missing=[name for name in sys.argv[1:] if importlib.util.find_spec(name) is None]; raise SystemExit(1 if missing else 0)" %*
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
echo Frontend dependencies are missing. Running npm install...
pushd "%FRONTEND_DIR%" >nul || exit /b 1
npm install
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
npm run desktop
set "EXIT_STATUS=%ERRORLEVEL%"
popd >nul
popd
exit /b %EXIT_STATUS%