# Rebuild the poster PDF: figures from runs/, then print poster.html to PDF with headless Chrome (or Edge).
# Run from anywhere in PowerShell:
#   powershell -ExecutionPolicy Bypass -File poster\build.ps1
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    # Python: use the first install that has numpy, pandas and matplotlib
    # (this PC has several; not all of them have the packages)
    $pyExe = $null; $pyArgs = @()
    $candidates = @(@('python'), @('python3.8'), @('python3'), @('python3.13'), @('py', '-3'))
    foreach ($c in $candidates) {
        $cmd = Get-Command $c[0] -ErrorAction SilentlyContinue
        if (-not $cmd) { continue }
        $extra = @($c | Select-Object -Skip 1)
        $ErrorActionPreference = 'Continue'   # a failed probe writes to stderr; don't treat that as fatal
        & $cmd.Source @extra -c "import numpy, pandas, matplotlib" 2>&1 | Out-Null
        $ok = ($LASTEXITCODE -eq 0)
        $ErrorActionPreference = 'Stop'
        if ($ok) { $pyExe = $cmd.Source; $pyArgs = $extra; break }
    }
    if (-not $pyExe) { throw 'No Python with numpy, pandas and matplotlib found (pip install numpy pandas matplotlib).' }
    Write-Host "Using Python: $pyExe $pyArgs"
    & $pyExe @pyArgs src/make_poster_figures.py --runs_dir runs --out poster/figs | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'make_poster_figures.py failed (see output above).' }
    if (Test-Path poster/figs/_tables) { Remove-Item -Recurse -Force poster/figs/_tables }

    $browser = @(
        "$env:ProgramFiles\Google\Chrome\Application\chrome.exe",
        "${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe",
        "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe",
        "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe",
        "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe"
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $browser) { throw 'Chrome or Edge not found.' }

    $pdf = Join-Path $root 'poster\poster.pdf'
    $html = ([System.Uri](Join-Path $root 'poster\poster.html')).AbsoluteUri
    $before = if (Test-Path $pdf) { (Get-Item $pdf).LastWriteTime } else { [datetime]::MinValue }
    Start-Process -FilePath $browser -Wait -NoNewWindow -ArgumentList @(
        '--headless=new', '--disable-gpu', '--no-pdf-header-footer', '--allow-file-access-from-files',
        "--print-to-pdf=`"$pdf`"", $html)
    if (-not (Test-Path $pdf) -or (Get-Item $pdf).LastWriteTime -le $before) { throw 'PDF was not written.' }
    Write-Host "Wrote $pdf"
}
finally { Pop-Location }
