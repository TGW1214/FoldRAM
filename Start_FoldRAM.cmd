@echo off
setlocal
pushd "%~dp0"
python.exe -B -c "from compression import zstd; import tkinter, sqlite3" 2>nul
if errorlevel 1 (
  echo FoldRAM needs Python 3.14 with Tcl/Tk and SQLite.
  pause
  popd
  exit /b 1
)
start "" pythonw.exe -B "%~dp0FoldRAM_Desktop.pyw"
popd
