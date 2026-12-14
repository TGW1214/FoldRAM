@echo off
setlocal
pushd "%~dp0"
python.exe -B -c "import tkinter" 2>nul
if errorlevel 1 (
  echo FoldRAM Matrix requires Python 3.14 with Tcl/Tk.
  pause
  popd
  exit /b 1
)
start "" pythonw.exe -B "%~dp0matrix_demo.py"
popd
