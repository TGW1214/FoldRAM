@echo off
setlocal
pushd "%~dp0"
python.exe -B -c "import tkinter, foldquery, foldquery_ui" 2>nul
if errorlevel 1 (
  echo FoldRAM Query requires Python 3.14 with Tcl/Tk. Run python.exe -B foldquery_ui.py for details.
  pause
  popd
  exit /b 1
)
start "" pythonw.exe -B "%~dp0foldquery_ui.py"
popd
