@echo off
REM MCP Universal LLM Agent Server Launcher
REM Usage: run_server.bat --config config.json

set VENV="P:\mcp_gguf_agent\venv\Scripts\python.exe"
set SERVER="P:\mcp_gguf_agent\server.py"

%VENV% %SERVER% --config "P:\mcp_gguf_agent\config.json" %*
