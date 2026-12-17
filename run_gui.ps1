<#
Start the wumai-phyai window on Windows. Double-click run_gui.cmd (it calls this script).

First run:  finds Python 3.9 or newer (if there is none, offers to install Python 3.12
            with winget, or tells you where to get it), asks for a virtual environment
            name, creates it under %USERPROFILE%\venvs\, installs this folder with the
            [gui,video] extras (needs internet), then opens the window.
Later runs: Enter keeps the last name; reinstalls only when the files here changed.

  run_gui.cmd                  ask for the environment name (Enter = last one)
  run_gui.cmd -Venv NAME       use %USERPROFILE%\venvs\NAME without asking
  run_gui.cmd -Web             open in the browser instead of a desktop window
  run_gui.cmd -Reinstall       reinstall even if nothing changed
  run_gui.cmd -SetupOnly       install, print the version, do not open the window
#>
param([string]$Venv = "", [switch]$Web, [switch]$Reinstall, [switch]$SetupOnly)

# pip writes notices to stderr; with "Stop" PowerShell 5.1 would treat them as errors,
# so check exit codes by hand instead
$ErrorActionPreference = "Continue"
$Src = $PSScriptRoot
$CfgDir = Join-Path $env:LOCALAPPDATA "wumai-phyai"
$CfgFile = Join-Path $CfgDir "venv_name.txt"

function Fail([string]$msg) {
    Write-Host "ERROR: $msg" -ForegroundColor Red
    exit 1
}

function Find-Python {
    # py launcher first, then python on PATH; the Microsoft Store stub "python" fails the test
    foreach ($c in @(@("py", "-3.12"), @("py", "-3"), @("python"))) {
        if (-not (Get-Command $c[0] -ErrorAction SilentlyContinue)) { continue }
        $rest = @($c | Select-Object -Skip 1)
        $v = & $c[0] @rest -c "import sys; print('%d.%d' % sys.version_info[:2]); sys.exit(sys.version_info < (3, 9))" 2>$null
        if ($LASTEXITCODE -eq 0 -and $v) { return , $c }
    }
    return $null
}

function Update-PathFromRegistry {
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" +
                [Environment]::GetEnvironmentVariable("Path", "User")
}

if (-not (Test-Path (Join-Path $Src "pyproject.toml"))) {
    Fail "pyproject.toml not found next to this script ($Src). Run it from the unpacked wumai-phyai folder."
}

# 1. Python
$py = Find-Python
if (-not $py) {
    Write-Host "Python 3.9 or newer was not found on this computer."
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        Write-Host "This accepts the Python licence and the winget source agreements on your behalf."
        $ans = Read-Host "Install Python 3.12 now with winget (for this user only)? [Y/n]"
        if ($ans -eq "" -or $ans -match "^[Yy]") {
            winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
            Update-PathFromRegistry
            $py = Find-Python
        }
    }
    if (-not $py) {
        Write-Host "Install Python 3.12 from https://www.python.org/downloads/windows/"
        Write-Host "(tick 'Add python.exe to PATH'), then run run_gui.cmd again."
        exit 1
    }
}
$pyExe = $py[0]; $pyArgs = @($py | Select-Object -Skip 1)
Write-Host ("Python: " + ($py -join " "))

# 2. Virtual environment name
if (-not $Venv) {
    $last = "wumai-phyai"
    if (Test-Path $CfgFile) { $saved = (Get-Content $CfgFile -TotalCount 1); if ($saved) { $last = $saved.Trim() } }
    $Venv = Read-Host "Virtual environment name [$last]"
    if (-not $Venv) { $Venv = $last }
}
$Venv = $Venv.Trim()
if ($Venv -notmatch "^[A-Za-z0-9._-]+$") { Fail "use only letters, digits, '.', '_' and '-' in the name: '$Venv'" }
New-Item -ItemType Directory -Force -Path $CfgDir | Out-Null
Set-Content -Path $CfgFile -Value $Venv

$VenvDir = Join-Path (Join-Path $env:USERPROFILE "venvs") $Venv
$VPy = Join-Path $VenvDir "Scripts\python.exe"
$Tool = Join-Path $VenvDir "Scripts\wumai-phyai.exe"
if (-not (Test-Path $VPy)) {
    Write-Host "Creating the virtual environment $VenvDir ..."
    & $pyExe @pyArgs -m venv $VenvDir
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $VPy)) { Fail "could not create $VenvDir" }
}

# 3. Install when missing or when the files here changed (stamp = folder + newest file time)
$newest = (Get-ChildItem -Path (Join-Path $Src "*") -Include "*.py", "pyproject.toml" -File |
           Measure-Object -Property LastWriteTimeUtc -Maximum).Maximum
$stamp = "$Src|" + $newest.Ticks
$StampFile = Join-Path $VenvDir "wumai_phyai_source.txt"
$old = ""
if (Test-Path $StampFile) { $old = (Get-Content $StampFile -TotalCount 1) }
if ($Reinstall -or -not (Test-Path $Tool) -or $old -ne $stamp) {
    Write-Host "Installing wumai-phyai from $Src (needs internet the first time) ..."
    & $VPy -m pip install --disable-pip-version-check -q ($Src + "[gui,video]")
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $Tool)) { Fail "pip install failed (see the messages above)" }
    Set-Content -Path $StampFile -Value $stamp
} else {
    Write-Host "wumai-phyai is up to date in $VenvDir"
}

# 4. Run
if ($SetupOnly) {
    & $VPy -c "import wumai_phyai, webview, av; print('wumai-phyai', wumai_phyai.__version__, 'ready')"
    exit $LASTEXITCODE
}
$guiArgs = @("gui")
if ($Web) { $guiArgs += "--web" }
Write-Host "Starting: $Tool $($guiArgs -join ' ')   (close the window to quit)"
& $Tool @guiArgs
exit $LASTEXITCODE
