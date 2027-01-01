@echo off
setlocal
set MPLBACKEND=Agg
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
python "%~dp0generate_ltem.py" %*
endlocal
