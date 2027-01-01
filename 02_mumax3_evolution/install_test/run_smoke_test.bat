@echo off
setlocal
if defined MUMAX3_EXE (
  set MUMAX3=%MUMAX3_EXE%
) else (
  set MUMAX3=mumax3
)
cd /d "%~dp0"
"%MUMAX3%" -f -o smoke_test.out smoke_test.mx3
echo ExitCode=%ERRORLEVEL%
