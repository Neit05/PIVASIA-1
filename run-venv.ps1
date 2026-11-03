# Chạy toàn bộ hệ thống bằng môi trường ảo Python (tools + extractor + planner web), chạy nền, 1 lệnh.
#
#   .\run-venv.ps1            # khởi động 3 service (nền) + chờ sẵn sàng
#   .\run-venv.ps1 down       # dừng cả 3
#   .\run-venv.ps1 status     # service nào đang chạy
#   .\run-venv.ps1 logs       # 40 dòng log cuối của mỗi service (log đầy đủ: logs\venv\)
#
# Venv: mỗi thư mục tools/, extractor/, planner/ dùng .venv-local (nếu có) hoặc .venv (cài theo README mục 2b).
# Cấu hình / API key: file .env chung ở gốc repo. Sửa code / .env / file JSON trong planner/agent -> chạy down rồi up lại.
param([ValidateSet("up", "down", "logs", "status")] [string]$Action = "up")

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$LogDir = Join-Path $PSScriptRoot "logs\venv"

$Services = @(
    @{ Name = "tools";     Dir = "tools";     Port = 8000; Health = "http://127.0.0.1:8000/health";
       Args = @("-m", "industrial_data_agent", "serve", "--host", "127.0.0.1", "--port", "8000") },
    @{ Name = "extractor"; Dir = "extractor"; Port = 8001; Health = "http://127.0.0.1:8001/health";
       Args = @("-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8001") },
    @{ Name = "web";       Dir = "planner"; Port = 8080; Health = "http://127.0.0.1:8080/health";
       Args = @("-m", "uvicorn", "agent.web:app", "--host", "127.0.0.1", "--port", "8080") }
)

function Get-PortOwner([int]$Port) {
    $conn = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($conn) { Get-Process -Id $conn.OwningProcess -ErrorAction SilentlyContinue }
}

function Show-Status {
    foreach ($s in $Services) {
        $p = Get-PortOwner $s.Port
        if ($p) { Write-Host ("{0,-10} :{1}  đang chạy ({2}, PID {3})" -f $s.Name, $s.Port, $p.ProcessName, $p.Id) -ForegroundColor Green }
        else    { Write-Host ("{0,-10} :{1}  không chạy" -f $s.Name, $s.Port) -ForegroundColor DarkGray }
    }
}

function Stop-All {
    foreach ($s in $Services) {
        $p = Get-PortOwner $s.Port
        if (-not $p) { continue }
        if ($p.ProcessName -notmatch "^python") {
            Write-Host "Cổng $($s.Port) do $($p.ProcessName) giữ (không phải venv) — bỏ qua. Docker: .\run-docker.ps1 down" -ForegroundColor Yellow
            continue
        }
        # python.exe của venv là trình khởi chạy -> dừng cả tiến trình cha (launcher) lẫn tiến trình giữ cổng
        $parent = (Get-CimInstance Win32_Process -Filter "ProcessId = $($p.Id)").ParentProcessId
        Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
        $pp = Get-Process -Id $parent -ErrorAction SilentlyContinue
        if ($pp -and $pp.ProcessName -match "^python") { Stop-Process -Id $parent -Force -ErrorAction SilentlyContinue }
        Write-Host "Đã dừng $($s.Name) (:$($s.Port))"
    }
}

switch ($Action) {
    "status" { Show-Status; exit 0 }
    "down"   { Stop-All; exit 0 }
    "logs" {
        foreach ($s in $Services) {
            Write-Host "===== $($s.Name) =====" -ForegroundColor Cyan
            foreach ($f in "$($s.Name).out.log", "$($s.Name).err.log") {
                $path = Join-Path $LogDir $f
                if (Test-Path $path) { Get-Content $path -Tail 40 -Encoding UTF8 }
            }
        }
        exit 0
    }
}

# 1. Có file .env
if (-not (Test-Path ".env")) {
    Write-Host "Thiếu file cấu hình .env ở thư mục gốc (Copy-Item .env.example .env rồi điền key)." -ForegroundColor Red
    exit 1
}

# 2. Cổng trống? (đang chạy bản venv cũ / Docker)
$busy = foreach ($s in $Services) { $p = Get-PortOwner $s.Port; if ($p) { "$($s.Port) ($($p.ProcessName), PID $($p.Id))" } }
if ($busy) {
    Write-Host "Cổng đang bị chiếm: $($busy -join '; ')." -ForegroundColor Yellow
    Write-Host "Bản venv: .\run-venv.ps1 down  |  Docker: .\run-docker.ps1 down" -ForegroundColor Yellow
    exit 1
}

# 3. Khởi động nền từng service (log: logs\venv\<tên>.out.log / .err.log)
New-Item -ItemType Directory -Force $LogDir | Out-Null
foreach ($s in $Services) {
    $dir = Join-Path $PSScriptRoot $s.Dir
    $python = @(".venv-local", ".venv") | ForEach-Object { Join-Path $dir "$_\Scripts\python.exe" } |
        Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $python) {
        Write-Host "Không thấy venv trong $($s.Dir)\ (.venv-local hoặc .venv) — cài theo README mục 2b." -ForegroundColor Red
        Stop-All; exit 1
    }
    $env:PYTHONPATH = if ($s.Name -eq "extractor") { "." } else { $null }
    $env:PYTHONIOENCODING = "utf-8"
    Start-Process -FilePath $python -ArgumentList $s.Args -WorkingDirectory $dir -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $LogDir "$($s.Name).out.log") `
        -RedirectStandardError (Join-Path $LogDir "$($s.Name).err.log") | Out-Null
    Write-Host "Đã khởi động $($s.Name) (:$($s.Port))"
}
$env:PYTHONPATH = $null

# 4. Chờ cả 3 sẵn sàng
Write-Host "Đang chờ các service sẵn sàng..."
$deadline = (Get-Date).AddMinutes(2)
$pending = @($Services)
while ($pending.Count -gt 0 -and (Get-Date) -lt $deadline) {
    $pending = @($pending | Where-Object {
        try { Invoke-RestMethod -Uri $_.Health -TimeoutSec 3 | Out-Null; $false } catch { $true }
    })
    if ($pending.Count -gt 0) { Start-Sleep -Seconds 2 }
}
if ($pending.Count -eq 0) {
    Write-Host "Sẵn sàng: http://localhost:8080   (dừng: .\run-venv.ps1 down)" -ForegroundColor Green
    exit 0
}
Write-Host "Quá 2 phút chưa sẵn sàng: $(($pending | ForEach-Object { $_.Name }) -join ', ') — xem: .\run-venv.ps1 logs" -ForegroundColor Red
exit 1
