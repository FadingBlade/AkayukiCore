$ErrorActionPreference = "Stop"
$pythonVersion = "3.13.17"
$installRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $installRoot "python313\python.exe"

function Find-Python313 {
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($launcher) {
        $executable = & $launcher.Source -3.13 -c "import sys; assert sys.maxsize > 2**32; print(sys.executable)" 2>$null
        if ($LASTEXITCODE -eq 0) {
            return $executable.Trim()
        }
    }
    if (Test-Path $python) {
        return $python
    }
    return $null
}

try {
    if (-not [Environment]::Is64BitOperatingSystem) {
        throw "AKAYUKI requires 64-bit Windows."
    }
    if (-not (Find-Python313)) {
        $installer = Join-Path $env:TEMP "akayuki-python-$pythonVersion.exe"
        $url = "https://www.python.org/ftp/python/$pythonVersion/python-$pythonVersion-amd64.exe"
        Write-Host "Downloading Python $pythonVersion..."
        try {
            Invoke-WebRequest -Uri $url -OutFile $installer -UseBasicParsing
        } catch {
            $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
            if (-not $curl) {
                throw "Python download failed and curl.exe is unavailable: $($_.Exception.Message)"
            }
            & $curl.Source --fail --location --silent --show-error --output $installer $url
            if ($LASTEXITCODE -ne 0) {
                throw "Python download failed (curl exit $LASTEXITCODE). Check your internet connection and try again."
            }
        }

        $signature = Get-AuthenticodeSignature -FilePath $installer
        if ($signature.Status -ne "Valid" -or $signature.SignerCertificate.Subject -notmatch "Python Software Foundation") {
            throw "The downloaded Python installer did not pass its publisher-signature check."
        }
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $python) | Out-Null
        $target = Split-Path -Parent $python
        $result = Start-Process -FilePath $installer -ArgumentList @(
            "/quiet", "InstallAllUsers=0", "Include_launcher=0", "Include_pip=1",
            "Include_tcltk=0", "Include_test=0", "PrependPath=0", "TargetDir=`"$target`""
        ) -Wait -PassThru
        Remove-Item -LiteralPath $installer -Force -ErrorAction SilentlyContinue
        if ($result.ExitCode -ne 0 -or -not (Test-Path $python)) {
            throw "Python setup failed (installer exit $($result.ExitCode)). Run the installer again or install Python 3.13 manually."
        }
    }

    $python = Find-Python313
    if (-not $python) {
        $python = Join-Path $installRoot "python313\python.exe"
    }
    $env:AKAYUKI_PY313 = $python
    $env:AKAYUKI_NO_PAUSE = "1"
    Push-Location $installRoot
    try {
        & $env:ComSpec /d /c "`"$PSScriptRoot\setup_envs.bat`""
        if ($LASTEXITCODE -ne 0) {
            throw "Dependency setup failed (exit $LASTEXITCODE). Run setup\setup_envs.bat again after fixing the reported issue."
        }
    } finally {
        Pop-Location
    }

    $launcher = Join-Path $installRoot ".venv-live\Scripts\pythonw.exe"
    if (-not (Test-Path $launcher)) {
        throw "The launcher runtime was not created. Run setup\setup_envs.bat again."
    }
    Start-Process -FilePath $launcher -ArgumentList "akayuki.py" -WorkingDirectory $installRoot
} catch {
    Write-Host "Installation failed: $($_.Exception.Message)" -ForegroundColor Red
    Read-Host "Press Enter to close"
    exit 1
}
