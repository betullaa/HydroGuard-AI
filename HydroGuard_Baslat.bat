
@echo off
cd /d "%~dp0"

echo HydroGuard baslatiliyor...

if not exist ".venv\Scripts\streamlit.exe" (
    echo Python sanal ortami bulunamadi!
    pause
    exit /b 1
)

".venv\Scripts\streamlit.exe" run app.py

pause
