@echo off
setlocal
set "MPLBACKEND=Agg"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PY=python"
if not exist "%PY%" (
    echo 找不到虚拟环境解释器：%PY%
    exit /b 1
)
"%PY%" "%~dp0reconstruct_domains.py" %*
exit /b %ERRORLEVEL%
