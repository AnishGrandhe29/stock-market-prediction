@echo off
rem One-command launcher: installs deps, trains if needed, starts API (8000) and UI (3000).
setlocal
cd /d "%~dp0"
pip install -q -r backend\requirements.txt || goto :err
if not exist models\forecaster.pkl (
    echo Training model for the first time - takes a few minutes...
    python backend\train.py || goto :err
)
if not exist frontend\node_modules ( pushd frontend && call npm install && popd )
start "NIFTY API" cmd /k python -m uvicorn api:app --app-dir backend --port 8000
start "NIFTY UI" cmd /k "cd frontend && npm run dev"
echo Open http://localhost:3000
exit /b 0
:err
echo Setup failed.
exit /b 1
