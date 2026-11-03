# Chạy toàn bộ hệ thống bằng Docker Compose (tools + extractor + planner web).
#
#   .\run-docker.ps1            # build (nếu cần) + khởi động + chờ sẵn sàng
#   .\run-docker.ps1 down       # dừng và xóa container
#   .\run-docker.ps1 logs       # xem log (Ctrl+C để thoát)
#   .\run-docker.ps1 status     # trạng thái container
#
# Cấu hình / API key: đọc từ file .env chung ở gốc repo lúc chạy (không nằm trong image).
param([ValidateSet("up", "down", "logs", "status")] [string]$Action = "up")

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

switch ($Action) {
    "down"   { docker compose down; exit $LASTEXITCODE }
    "logs"   { docker compose logs -f --tail 100; exit $LASTEXITCODE }
    "status" { docker compose ps; exit $LASTEXITCODE }
}

# 1. Có file .env
if (-not (Test-Path ".env")) {
    Write-Host "Thiếu file cấu hình .env ở thư mục gốc (Copy-Item .env.example .env rồi điền key)." -ForegroundColor Red
    exit 1
}

# 2. Cổng đang bị chiếm bởi tiến trình KHÔNG phải Docker (vd bản venv đang chạy)?
$busy = foreach ($port in 8000, 8001, 8080) {
    $conn = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($conn) {
        $name = (Get-Process -Id $conn.OwningProcess -ErrorAction SilentlyContinue).ProcessName
        if ($name -notmatch "docker|com\.docker|wslrelay|vpnkit") { "$port ($name, PID $($conn.OwningProcess))" }
    }
}
if ($busy) {
    Write-Host "Cổng đang bị chiếm: $($busy -join '; ')." -ForegroundColor Yellow
    Write-Host "Dừng bản venv trước, vd: Stop-Process -Id <PID>" -ForegroundColor Yellow
    exit 1
}

# 3. Build + chạy
docker compose up -d --build
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# 4. Chờ web sẵn sàng (web chỉ khởi động sau khi tools + extractor healthy)
Write-Host "Đang chờ các service sẵn sàng..."
$deadline = (Get-Date).AddMinutes(3)
while ((Get-Date) -lt $deadline) {
    try {
        Invoke-RestMethod -Uri "http://localhost:8080/health" -TimeoutSec 3 | Out-Null
        Write-Host "Sẵn sàng: http://localhost:8080" -ForegroundColor Green
        docker compose ps
        exit 0
    } catch { Start-Sleep -Seconds 3 }
}
Write-Host "Quá 3 phút chưa sẵn sàng — xem log: .\run-docker.ps1 logs" -ForegroundColor Red
docker compose ps
exit 1
