# Plex Launcher for PowerShell
# Usage: .\plex.ps1 [arguments]

$projectRoot = "P:\mcp_gguf_agent"
Set-Location $projectRoot
& "$projectRoot\venv\Scripts\Activate.ps1"
python -m plex.cli.main @args
