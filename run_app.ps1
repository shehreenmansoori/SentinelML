param(
    [int]$UiPort = 3001
)

$ProjectRoot = $PSScriptRoot

$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    throw "Virtual environment not found at $PythonExe. Run: python -m venv .venv"
}

$LogsDir = Join-Path $ProjectRoot "logs"
if (-not (Test-Path $LogsDir)) {
    New-Item -ItemType Directory -Path $LogsDir | Out-Null
}

Write-Output "Starting Drift Monitor Dashboard"

$UiOutLog = Join-Path $LogsDir "ui.stdout.log"
$UiErrLog = Join-Path $LogsDir "ui.stderr.log"
$UiProc = Start-Process -FilePath $PythonExe `
    -ArgumentList "-m streamlit run app/streamlit_app.py --server.port $UiPort" `
    -WorkingDirectory $ProjectRoot `
    -RedirectStandardOutput $UiOutLog `
    -RedirectStandardError $UiErrLog `
    -PassThru -NoNewWindow

Write-Output ""
Write-Output "Dashboard started - PID $($UiProc.Id)"
Write-Output ""
Write-Output "UI:   http://localhost:$UiPort"
Write-Output ""
Write-Output "Logs: $LogsDir"
Write-Output "Press Ctrl+C to stop."

Wait-Process -Id $UiProc.Id
