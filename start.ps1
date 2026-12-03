$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$backend = Start-Process -FilePath "$root\backend\venv\Scripts\python.exe" `
  -ArgumentList "-m", "uvicorn", "app.main:app", "--app-dir", "backend", "--host", "127.0.0.1", "--port", "8000" `
  -NoNewWindow -PassThru

Write-Host "CausalTwin starting -> Backend: http://127.0.0.1:8000 | Frontend: http://localhost:5173" -ForegroundColor Cyan
Write-Host "Press Ctrl+C to stop both servers." -ForegroundColor DarkGray

try {
  npm --prefix frontend run dev
} finally {
  if ($backend -and -not $backend.HasExited) {
    Stop-Process -Id $backend.Id -Force
  }
}
