#Requires -Version 5.1
[CmdletBinding()]
param(
    [string]$Version,
    [string]$OutputPath,
    [switch]$SkipTests,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$gitCommand = Get-Command git.exe -ErrorAction SilentlyContinue
if (-not $gitCommand) {
    throw "Git for Windows is required. Install Git with Git LFS, then run this script from the repository."
}
$git = $gitCommand.Source

function Invoke-NativeCapture {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [Parameter(Mandatory = $true)][string[]]$ArgumentList
    )
    $previousPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = "SilentlyContinue"
        $output = & $FilePath @ArgumentList 2>&1
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previousPreference
    }
    $outputLines = @($output | Where-Object { $null -ne $_ })
    return [pscustomobject]@{ ExitCode = $exitCode; Output = $outputLines }
}

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [Parameter(Mandatory = $true)][string[]]$ArgumentList,
        [Parameter(Mandatory = $true)][string]$Name
    )
    Write-Host "$Name..."
    $result = Invoke-NativeCapture -FilePath $FilePath -ArgumentList $ArgumentList
    foreach ($line in $result.Output) {
        if ($line -is [System.Management.Automation.ErrorRecord]) {
            Write-Host $line.ToString()
        } else {
            Write-Output $line
        }
    }
    if ($result.ExitCode -ne 0) {
        $details = ($result.Output | ForEach-Object { $_.ToString() }) -join [Environment]::NewLine
        throw "$Name failed with exit code $($result.ExitCode).`n$details"
    }
}

$rootResult = Invoke-NativeCapture -FilePath $git -ArgumentList @("-C", $repoRoot, "rev-parse", "--show-toplevel")
if ($rootResult.ExitCode -ne 0 -or -not $rootResult.Output) {
    throw "This script must run from a Git checkout."
}
$repoRoot = (Resolve-Path ($rootResult.Output | Select-Object -Last 1).ToString().Trim()).Path
$commitResult = Invoke-NativeCapture -FilePath $git -ArgumentList @("-C", $repoRoot, "rev-parse", "--short", "HEAD")
if ($commitResult.ExitCode -ne 0 -or -not $commitResult.Output) {
    throw "Couldn't determine the checked-out commit."
}
$commit = ($commitResult.Output | Select-Object -Last 1).ToString().Trim()
$lfsResult = Invoke-NativeCapture -FilePath $git -ArgumentList @("-C", $repoRoot, "lfs", "version")
if ($lfsResult.ExitCode -ne 0) {
    throw "Git LFS is required. Install Git LFS from https://git-lfs.com, then rerun this script."
}

if (-not $Version) {
    $tagResult = Invoke-NativeCapture -FilePath $git -ArgumentList @("-C", $repoRoot, "tag", "--points-at", "HEAD")
    if ($tagResult.ExitCode -ne 0) {
        throw "Couldn't inspect tags on the checked-out commit."
    }
    $versionTags = @()
    foreach ($tagName in $tagResult.Output) {
        $tagName = $tagName.ToString().Trim()
        if ($tagName -match '^v[0-9]') {
            $versionTags += $tagName
        }
    }
    if ($versionTags.Count -gt 1) {
        throw "Multiple version tags point at this commit; pass -Version to choose one."
    } elseif ($versionTags.Count -eq 1) {
        $Version = $versionTags[0] -replace '^v', ''
    } else {
        $Version = "1.0.0-dev"
    }
}
$Version = $Version.Trim() -replace '^v', ''
if (-not $Version) {
    throw "Version cannot be empty."
}

if (-not $OutputPath) {
    $OutputPath = Join-Path $repoRoot "dist\AKAYUKI-Setup.exe"
} elseif (-not [IO.Path]::IsPathRooted($OutputPath)) {
    $OutputPath = Join-Path $repoRoot $OutputPath
}
$OutputPath = [IO.Path]::GetFullPath($OutputPath)
if (Test-Path -LiteralPath $OutputPath) {
    if ((Get-Item -LiteralPath $OutputPath).PSIsContainer) {
        throw "OutputPath must be a file path, not a directory: $OutputPath"
    }
    if (-not $Force) {
        throw "Output already exists: $OutputPath. Use -Force to replace it."
    }
}

function Find-Iscc {
    $command = Get-Command ISCC.exe -ErrorAction SilentlyContinue
    if ($command) {
        return $command.Source
    }
    $programFilesX86 = [Environment]::GetEnvironmentVariable("ProgramFiles(x86)")
    $candidates = @()
    if ($programFilesX86) {
        $candidates += Join-Path $programFilesX86 "Inno Setup 6\ISCC.exe"
    }
    if ($env:ProgramFiles) {
        $candidates += Join-Path $env:ProgramFiles "Inno Setup 6\ISCC.exe"
    }
    if ($env:LOCALAPPDATA) {
        $candidates += Join-Path $env:LOCALAPPDATA "Programs\Inno Setup 6\ISCC.exe"
    }
    foreach ($candidate in $candidates) {
        if ($candidate -and (Test-Path -LiteralPath $candidate)) {
            return $candidate
        }
    }
    return $null
}

function Find-Python313 {
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($launcher) {
        $probe = Invoke-NativeCapture -FilePath $launcher.Source -ArgumentList @(
            "-3.13", "-c", "import sys; assert sys.maxsize > 2**32; print(sys.executable)"
        )
        if ($probe.ExitCode -eq 0 -and $probe.Output) {
            return ($probe.Output | Select-Object -Last 1).ToString().Trim()
        }
    }

    $candidates = @(
        (Join-Path $repoRoot "python313\python.exe"),
        (Join-Path $repoRoot ".venv-live\Scripts\python.exe")
    )
    if ($env:LOCALAPPDATA) {
        $candidates += Join-Path $env:LOCALAPPDATA "Programs\Python\Python313\python.exe"
    }
    if ($env:ProgramFiles) {
        $candidates += Join-Path $env:ProgramFiles "Python313\python.exe"
    }
    $pathPython = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($pathPython -and $pathPython.Source -notmatch "\\WindowsApps\\") {
        $candidates += $pathPython.Source
    }
    foreach ($candidate in $candidates) {
        if (-not (Test-Path -LiteralPath $candidate)) {
            continue
        }
        $probe = Invoke-NativeCapture -FilePath $candidate -ArgumentList @(
            "-c", "import sys; assert sys.version_info[:2] == (3, 13) and sys.maxsize > 2**32; print(sys.executable)"
        )
        if ($probe.ExitCode -eq 0 -and $probe.Output) {
            return ($probe.Output | Select-Object -Last 1).ToString().Trim()
        }
    }
    return $null
}

$iscc = Find-Iscc
if (-not $iscc) {
    $winget = Get-Command winget.exe -ErrorAction SilentlyContinue
    if (-not $winget) {
        throw "Inno Setup 6 is missing. Install it from https://jrsoftware.org/isinfo.php, then rerun this script."
    }
    Write-Host "Installing Inno Setup 6 with winget..."
    try {
        Invoke-Checked -FilePath $winget.Source -ArgumentList @(
            "install", "--id", "JRSoftware.InnoSetup", "--exact",
            "--accept-source-agreements", "--accept-package-agreements"
        ) -Name "winget Inno Setup install"
    } catch {
        $manualInstall = "Automatic Inno Setup installation failed. Install Inno Setup 6 manually from " +
            "https://jrsoftware.org/isinfo.php and rerun."
        throw "$manualInstall Details: $($_.Exception.Message)"
    }
    $iscc = Find-Iscc
    if (-not $iscc) {
        throw "Inno Setup installed, but ISCC.exe could not be found. Open a new terminal and rerun this script."
    }
}

$runTests = -not $SkipTests
if ($runTests) {
    $pythonExe = Find-Python313
    if (-not $pythonExe) {
        Write-Warning "Python 3.13 (64-bit) was not found; skipping checks and continuing with the installer build."
        $runTests = $false
    }
}

$buildRoot = Join-Path $env:TEMP ("akayuki-installer-" + [guid]::NewGuid().ToString("N"))
$testRoot = Join-Path $env:TEMP ("akayuki-installer-tests-" + [guid]::NewGuid().ToString("N"))
$worktreeAdded = $false
$oldSkipSmudge = $env:GIT_LFS_SKIP_SMUDGE
$oldQtPlatform = $env:QT_QPA_PLATFORM

try {
    Write-Host "Building committed revision $commit (uncommitted source changes are not included)."
    $env:GIT_LFS_SKIP_SMUDGE = "1"
    Invoke-Checked -FilePath $git -ArgumentList @(
        "-C", $repoRoot, "worktree", "add", "--quiet", "--detach", $buildRoot, "HEAD"
    ) -Name "Create isolated build worktree"
    $worktreeAdded = $true
    $env:GIT_LFS_SKIP_SMUDGE = $oldSkipSmudge

    Invoke-Checked -FilePath $git -ArgumentList @("-C", $buildRoot, "lfs", "install", "--local") `
        -Name "Configure Git LFS"
    Invoke-Checked -FilePath $git -ArgumentList @(
        "-C", $buildRoot, "lfs", "pull",
        "--include=assets/**,models/**",
        "--exclude=models/anticip_v0_synth*/**,models/depth_anything/**"
    ) -Name "Download installer models and assets"
    Invoke-Checked -FilePath $git -ArgumentList @("-C", $buildRoot, "lfs", "checkout") `
        -Name "Check out installer models and assets"

    $requiredFiles = @(
        "models/blade_net.pt",
        "models/duel.pt",
        "models/model.pt",
        "models/range_net.pt",
        "models/laptop/bladenet.onnx",
        "assets/templates/hud/feed_words.npz"
    )
    foreach ($relativePath in $requiredFiles) {
        $path = Join-Path $buildRoot $relativePath
        if (-not (Test-Path -LiteralPath $path) -or (Get-Item -LiteralPath $path).Length -lt 300) {
            throw "Required model or template is missing or still an LFS pointer: $relativePath"
        }
    }

    if ($runTests) {
        New-Item -ItemType Directory -Path $testRoot | Out-Null
        Invoke-Checked -FilePath $pythonExe -ArgumentList @(
            "-m", "venv", $testRoot
        ) -Name "Create temporary test environment"
        $testPython = Join-Path $testRoot "Scripts\python.exe"
        Invoke-Checked -FilePath $testPython -ArgumentList @(
            "-m", "pip", "install", "--disable-pip-version-check",
            "numpy==2.5.5", "PySide6_Essentials==6.12.1"
        ) -Name "Install temporary test dependencies"

        $env:QT_QPA_PLATFORM = "offscreen"
        Push-Location $buildRoot
        try {
            Invoke-Checked -FilePath $testPython -ArgumentList @(
                "-m", "py_compile", "akayuki_qt.py",
                "tests/verify/t55_resolution_scaling.py",
                "tests/verify/t56_launcher_settings.py",
                "tests/verify/t57_launcher_geometry.py"
            ) -Name "Compile launcher checks"
            foreach ($test in @(
                "tests/verify/t56_launcher_settings.py",
                "tests/verify/t55_resolution_scaling.py",
                "tests/verify/t57_launcher_geometry.py",
                "tests/verify/t30_model_packs.py"
            )) {
                Invoke-Checked -FilePath $testPython -ArgumentList @($test) -Name $test
            }
        } finally {
            Pop-Location
        }
    }

    Push-Location $buildRoot
    try {
        Invoke-Checked -FilePath $iscc -ArgumentList @(
            "/DAppVersion=$Version", "setup\installer.iss"
        ) -Name "Compile AKAYUKI installer"
    } finally {
        Pop-Location
    }

    $builtInstaller = Join-Path $buildRoot "dist\AKAYUKI-Setup.exe"
    if (-not (Test-Path -LiteralPath $builtInstaller) -or
        (Get-Item -LiteralPath $builtInstaller).Length -lt 1MB) {
        throw "Inno Setup did not produce a valid installer at $builtInstaller."
    }
    $outputDirectory = Split-Path -Parent $OutputPath
    New-Item -ItemType Directory -Force -Path $outputDirectory | Out-Null
    Copy-Item -LiteralPath $builtInstaller -Destination $OutputPath -Force:$Force
    $hash = (Get-FileHash -LiteralPath $OutputPath -Algorithm SHA256).Hash
    Write-Host "Installer created: $OutputPath"
    Write-Host "Version: $Version"
    Write-Host "SHA-256: $hash"
} finally {
    if ($null -eq $oldSkipSmudge) {
        Remove-Item Env:GIT_LFS_SKIP_SMUDGE -ErrorAction SilentlyContinue
    } else {
        $env:GIT_LFS_SKIP_SMUDGE = $oldSkipSmudge
    }
    if ($null -eq $oldQtPlatform) {
        Remove-Item Env:QT_QPA_PLATFORM -ErrorAction SilentlyContinue
    } else {
        $env:QT_QPA_PLATFORM = $oldQtPlatform
    }
    if (Test-Path -LiteralPath $testRoot) {
        try {
            Remove-Item -LiteralPath $testRoot -Recurse -Force
        } catch {
            Write-Warning "Could not remove temporary test environment: $testRoot"
        }
    }
    if ($worktreeAdded) {
        $removeResult = Invoke-NativeCapture -FilePath $git -ArgumentList @(
            "-C", $repoRoot, "worktree", "remove", "--force", $buildRoot
        )
        if ($removeResult.ExitCode -ne 0) {
            Write-Warning "Build worktree cleanup failed; remove the temporary worktree at $buildRoot manually."
        }
    }
}
