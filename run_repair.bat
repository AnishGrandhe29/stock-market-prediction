@echo off
echo ============================================================
echo  NIFTY ACMI++ Full Repair Pipeline
echo  Steps 1-3, 6-7: Feature fix, Scaler, Train, Validate
echo ============================================================
echo.

set ROOT=a:\4-2(project)\Gift-Nifty\stock-market-prediction

cd /d "%ROOT%"

echo [1/2] Checking Python and dependencies...
python -c "import torch, yfinance, ta, sklearn, joblib; print('All deps OK')" 2>&1
if errorlevel 1 (
    echo ERROR: Missing dependencies. Install with:
    echo   pip install torch yfinance ta scikit-learn joblib pandas numpy
    pause
    exit /b 1
)

echo.
echo [2/2] Running NIFTY training pipeline...
echo   This will:
echo     - Step 1: Build features using canonical feature_config.py names
echo     - Step 2: Fit fresh StandardScaler on NIFTY 50 data
echo     - Step 3: Train ACMIPlusPlus with strict checkpoint saving
echo     - Step 6: 40 epochs on 3 years of NIFTY data
echo     - Step 7: Validate and print sample predictions
echo.

python training\nifty_acmi_train.py

if errorlevel 1 (
    echo.
    echo ERROR: Training failed. Check output above.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  Training complete!
echo  Outputs written to models\ folder:
echo    acmi_nifty_best.pt    - NIFTY checkpoint
echo    scalers_nifty.pkl     - StandardScaler (42 features)
echo    training_report.txt   - validation results
echo.
echo  Next: Restart the backend server to load new model.
echo ============================================================
pause
