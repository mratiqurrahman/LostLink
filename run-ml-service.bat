@echo off
setlocal
set "PROJECT_ROOT=%~dp0"
if not defined ML_SHARED_TOKEN set "ML_SHARED_TOKEN=local-development-ml-token"
set "ML_DEVICE=cpu"
set "ML_PORT=5000"
set "HF_HOME=%PROJECT_ROOT%LostLink_AI_Cache"
set "REMBG_HOME=%PROJECT_ROOT%LostLink_AI_Cache"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "ML_DEVICE=cpu"
where py >nul 2>nul || (echo Python 3.11 is required. Install Python and enable the py launcher. & exit /b 1)
if not exist "%PROJECT_ROOT%ml-service\.venv\Scripts\python.exe" (
  py -3.11 -m venv "%PROJECT_ROOT%ml-service\.venv"
  if errorlevel 1 exit /b 1
)
call "%PROJECT_ROOT%ml-service\.venv\Scripts\activate.bat"
echo Installing / verifying MIRA-Net service dependencies. This may take some time.
python -m pip install --upgrade pip
python -m pip install "torch>=2.2" --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 exit /b 1
python -m pip install -r "%PROJECT_ROOT%ml-service\requirements.txt"
if errorlevel 1 exit /b 1
cd /d "%PROJECT_ROOT%ml-service"
echo Starting MIRA-Net no-image ranking service at http://localhost:5000
python app.py
