@echo off
rem Setup is verified on every launch, including retries after an interrupted install.
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" bootstrap.py %*
) else (
    python bootstrap.py %*
)
if errorlevel 1 goto :failed
exit /b

:failed
echo Setup failed. Use 64-bit CPython 3.12, 3.13 or 3.14, except 3.14.1.
echo See logs\setup-*.log for details. Correct the problem and launch again to retry.
pause
exit /b 1
