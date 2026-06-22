@echo off
REM Plex Launcher for Windows
REM Usage: plex.bat [arguments]

cd /d "P:\mcp_gguf_agent"
call venv\Scripts\activate.bat
python -m plex.cli.main %*
