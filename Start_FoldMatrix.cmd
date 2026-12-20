@echo off
setlocal
pushd "%~dp0"
rem Use python.exe from PATH. If it is missing or older, ask the Python launcher for 3.14.
set "RUN=python.exe"
set "WINDOW=pythonw.exe"
%RUN% -B -c "import tkinter, foldmatrix" 2>nul
if errorlevel 1 (
  set "RUN=py.exe -3.14"
  set "WINDOW=pyw.exe -3.14"
)
%RUN% -B -c "import tkinter, foldmatrix" 2>nul
if errorlevel 1 (
  echo FoldRAM Matrix requires Python 3.14 with Tcl/Tk.
  pause
  popd
  exit /b 1
)
start "" %WINDOW% -B "%~dp0matrix_demo.py"
popd
