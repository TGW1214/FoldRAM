@echo off
setlocal
pushd "%~dp0"
rem Use python.exe from PATH. If it is missing or older, ask the Python launcher for 3.14.
set "RUN=python.exe"
set "WINDOW=pythonw.exe"
%RUN% -B -c "from compression import zstd; import tkinter, sqlite3" 2>nul
if errorlevel 1 (
  set "RUN=py.exe -3.14"
  set "WINDOW=pyw.exe -3.14"
)
%RUN% -B -c "from compression import zstd; import tkinter, sqlite3" 2>nul
if errorlevel 1 (
  echo FoldRAM needs Python 3.14 with Tcl/Tk and SQLite.
  pause
  popd
  exit /b 1
)
start "" %WINDOW% -B "%~dp0FoldRAM_Desktop.pyw"
popd
