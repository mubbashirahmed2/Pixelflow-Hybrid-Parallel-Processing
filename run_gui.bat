@echo off
rem Launch the PixelFlow desktop dashboard.
cd /d "%~dp0"
python python\pixelflow_gui.py
if errorlevel 1 pause
