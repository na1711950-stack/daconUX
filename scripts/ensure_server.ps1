param(
    [switch]$StatusOnly
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$LogDir = Join-Path $Root 'logs'
if (-not (Test-Path $LogDir)) {
    New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
}

function Test-Port8000 {
    try {
        $client = New-Object System.Net.Sockets.TcpClient
        $iar = $client.BeginConnect('127.0.0.1', 8000, $null, $null)
        $ok = $iar.AsyncWaitHandle.WaitOne(400, $false)
        if ($ok -and $client.Connected) {
            $client.EndConnect($iar)
            $client.Close()
            return $true
        }
        $client.Close()
    } catch {}
    return $false
}

$uvLog = Join-Path $LogDir 'uvicorn.log'
$uvErr = Join-Path $LogDir 'uvicorn.err.log'
$cfLog = Join-Path $LogDir 'cloudflared.log'
$urlFile = Join-Path $LogDir 'tunnel_url.txt'

if (-not $StatusOnly) {
    if (-not (Test-Port8000)) {
        Start-Process -FilePath 'python' `
            -ArgumentList '-m', 'uvicorn', 'app:app', '--host', '0.0.0.0', '--port', '8000' `
            -WorkingDirectory $Root `
            -WindowStyle Hidden `
            -RedirectStandardOutput $uvLog `
            -RedirectStandardError $uvErr | Out-Null
        for ($i = 0; $i -lt 30; $i++) {
            if (Test-Port8000) { break }
            Start-Sleep -Milliseconds 300
        }
    }

    $cfExe = Join-Path $env:LOCALAPPDATA 'cloudflared\cloudflared.exe'
    $cfRunning = Get-Process -Name 'cloudflared' -ErrorAction SilentlyContinue
    if ((Test-Path $cfExe) -and (-not $cfRunning)) {
        if (Test-Path $cfLog) { Remove-Item $cfLog -Force -ErrorAction SilentlyContinue }
        Start-Process -FilePath $cfExe `
            -ArgumentList 'tunnel', '--url', 'http://127.0.0.1:8000', '--no-autoupdate', '--logfile', $cfLog `
            -WorkingDirectory $Root `
            -WindowStyle Hidden | Out-Null
        for ($i = 0; $i -lt 30; $i++) {
            if (Test-Path $cfLog) {
                $raw = Get-Content $cfLog -Raw -ErrorAction SilentlyContinue
                if ($raw -match 'https://[a-z0-9-]+\.trycloudflare\.com') {
                    Set-Content -Path $urlFile -Value $Matches[0] -Encoding UTF8
                    break
                }
            }
            Start-Sleep -Milliseconds 400
        }
    } elseif ($cfRunning -and (Test-Path $cfLog)) {
        $raw = Get-Content $cfLog -Raw -ErrorAction SilentlyContinue
        if ($raw -match 'https://[a-z0-9-]+\.trycloudflare\.com') {
            Set-Content -Path $urlFile -Value $Matches[0] -Encoding UTF8
        }
    }
}

$serverUp = Test-Port8000
$tunnelUrl = if (Test-Path $urlFile) { (Get-Content $urlFile -Raw).Trim() } else { '' }
Write-Output ("SERVER=" + ($(if ($serverUp) { 'UP' } else { 'DOWN' })))
Write-Output 'LOCAL_URL=http://127.0.0.1:8000/?mode=host&tab=triage&comp=dacon:236771&qid=418545'
if ($tunnelUrl) {
    Write-Output ("TUNNEL_URL=" + $tunnelUrl + "/?mode=host&tab=triage&comp=dacon:236771&qid=418545")
}
