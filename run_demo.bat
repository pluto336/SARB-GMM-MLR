@echo off
set KMP_DUPLICATE_LIB_OK=TRUE
cd /d %~dp0
python app\app.py
