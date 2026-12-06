$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$repoRoot = Split-Path $PSScriptRoot -Parent
. (Join-Path $repoRoot "install.ps1")

function Assert-True {
    param([bool]$Condition, [string]$Message)
    if (-not $Condition) { throw $Message }
}

function Invoke-Native {
    param([string]$FilePath, [string[]]$ArgumentList)
    $script:calls++
    Assert-True ($FilePath -eq "uv") "Expected uv"
    if ($script:expectVersionHelper) {
        Assert-True (($ArgumentList[0..5] -join " ") -eq "run --isolated --no-project --no-config --python 3.12") "Expected isolated version helper"
        Assert-True ($ArgumentList[6] -eq "python" -and $ArgumentList[7] -eq $script:VersionHelper) "Expected shared helper"
        Assert-True ($ArgumentList[8] -eq $script:expectedAction) "Incorrect helper action"
        $joined = $ArgumentList -join " "
        Assert-True ($joined -match "--cli-mode version" -and $joined -match "--cli-value 0.3.0") "CLI version missing"
        Assert-True ($joined -match "--framework-mode pin" -and $joined -match "--framework-value 0.5.2") "Framework pin missing"
        return 0
    }
    Assert-True (($ArgumentList[0..3] -join " ") -eq "tool install --python 3.12") "Expected Python 3.12"
    $remaining = @($ArgumentList | Select-Object -Skip 4)
    if ($script:calls -eq 2) {
        # Retry path: --no-cache --no-sources --force --reinstall.
        Assert-True (($remaining[0..3] -join " ") -eq "--no-cache --no-sources --force --reinstall") "Expected --no-cache --no-sources --force --reinstall on retry"
        $remaining = @($remaining | Select-Object -Skip 4)
    }
    else {
        Assert-True ($remaining[0] -eq "--no-sources") "Expected --no-sources"
        $remaining = @($remaining | Select-Object -Skip 1)
    }
    Assert-True ($remaining[0] -eq $script:expectedRequirement) "Incorrect CLI source or missing prompt extra"
    $expectedCount = if ($Source -eq "pypi") { 1 } else { 17 }
    Assert-True ($remaining.Count -eq $expectedCount) "Incorrect framework requirements"
    for ($i = 1; $i -lt $remaining.Count; $i += 2) {
        Assert-True ($remaining[$i] -eq "--with" -and $remaining[$i + 1] -like "* @ *") "Invalid framework requirement"
    }
    if ($script:retry -and $script:calls -eq 1) { return 1 }
    return 0
}

$LisaRepo = $repoRoot
$CliRepo = $repoRoot
$env:UV_PYTHON = "3.15"
$script:expectVersionHelper = $false
foreach ($Source in @("pypi", "git", "local")) {
    $script:expectedRequirement = if ($Source -eq "pypi") {
        "lisa-cli[prompt]"
    }
    elseif ($Source -eq "git") {
        "lisa-cli[prompt] @ git+https://github.com/Lisa-Harness/lisa-cli.git#subdirectory=hosts/cli"
    }
    else {
        "lisa-cli[prompt] @ $(Join-Path $CliRepo 'hosts\cli')"
    }
    foreach ($script:retry in @($false, $true)) {
        $script:calls = 0
        Install-LisaTool
        $expectedCalls = if ($script:retry) { 2 } else { 1 }
        Assert-True ($script:calls -eq $expectedCalls) "Unexpected install call count"
    }
}
$Source = "pypi"
$script:CliMode = "version"
$script:CliValue = "0.3.0"
$script:FrameworkMode = "pin"
$script:FrameworkValue = "0.5.2"
$script:VersionHelper = Join-Path $repoRoot "hosts\cli\src\hosts\cli\update.py"
$script:expectVersionHelper = $true
$script:expectedAction = "validate"
$script:calls = 0
Invoke-LisaVersionHelper -Action validate
$script:expectedAction = "install"
Install-LisaTool
Assert-True ($script:calls -eq 2) "Expected validation and install helper calls"
$script:expectVersionHelper = $false
$script:CliMode = "keep"
$script:FrameworkMode = "keep"
$Version = "0.3.0"
$Pin = "0.3.1"
$rejected = $false
try { Set-LisaVersionSelections } catch { $rejected = $true }
Assert-True $rejected "Conflicting CLI selections must fail"
$Version = ""
$Pin = ""

# .env template copy, substitution, merge, and download-failure behavior.
$envSandbox = Join-Path ([System.IO.Path]::GetTempPath()) ("lisa-env-test-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path (Join-Path $envSandbox "repo") | Out-Null
$templateSandbox = Join-Path $envSandbox "repo"
Set-Content -LiteralPath (Join-Path $templateSandbox ".env.example") -Value @(
    "# Lisa template",
    "# LISA_OPENAI_API_KEY=",
    "# LISA_OPENAI_BASE_URL=https://api.openai.com/v1/",
    "MAX_TOOL_ITERATIONS=300",
    "# LISA_COMMENTED_KEY="
) -Encoding UTF8
$script:InstallerDir = $templateSandbox
$script:LisaHome = Join-Path $envSandbox ".lisa"
[Environment]::SetEnvironmentVariable("LISA_OPENAI_API_KEY", "test-secret")
New-LisaEnvFile
$firstEnv = Get-Content -LiteralPath (Join-Path $script:LisaHome ".env")
Assert-True ($firstEnv -contains "LISA_OPENAI_API_KEY=test-secret") "First-run template substitution was not applied"
Assert-True ($firstEnv -contains "MAX_TOOL_ITERATIONS=300") "First-run template defaults were not copied"
Assert-True ($firstEnv -contains "# LISA_COMMENTED_KEY=") "Commented template placeholder was not preserved"

Set-Content -LiteralPath (Join-Path $script:LisaHome ".env") -Value @(
    "CUSTOM_SETTING=keep",
    "# LISA_OPENAI_API_KEY="
) -Encoding UTF8
[Environment]::SetEnvironmentVariable("LISA_OPENAI_API_KEY", $null)
New-LisaEnvFile
$mergedEnv = Get-Content -LiteralPath (Join-Path $script:LisaHome ".env")
Assert-True ($mergedEnv -contains "CUSTOM_SETTING=keep") "Existing custom setting was overwritten"
Assert-True ($mergedEnv -contains "MAX_TOOL_ITERATIONS=300") "Missing template key was not merged"
$commentedKeyCount = @($mergedEnv | Where-Object { $_ -eq "# LISA_OPENAI_API_KEY=" }).Count
Assert-True ($commentedKeyCount -eq 1) "Existing commented key was duplicated"

$script:InstallerDir = Join-Path $envSandbox "missing"
Set-Content -LiteralPath (Join-Path $script:LisaHome ".env") -Value "CUSTOM_SETTING=keep" -Encoding UTF8
function global:Invoke-WebRequest {
    param([string]$Uri, [string]$OutFile)
    throw "simulated download failure"
}
New-LisaEnvFile
$preservedEnv = Get-Content -LiteralPath (Join-Path $script:LisaHome ".env")
Assert-True ($preservedEnv -contains "CUSTOM_SETTING=keep") "Existing env file changed after template download failure"
Remove-Item -LiteralPath ("Function:\Invoke-WebRequest") -ErrorAction SilentlyContinue
[Environment]::SetEnvironmentVariable("LISA_OPENAI_API_KEY", $null)
Remove-Item -LiteralPath $envSandbox -Recurse -Force -ErrorAction SilentlyContinue

# Canonical starter session is copied exactly and existing files survive.
$script:InstallerDir = $repoRoot
$script:LisaHome = Join-Path ([System.IO.Path]::GetTempPath()) ("lisa-session-test-" + [guid]::NewGuid().ToString("N"))
New-LisaSessionContext
$expectedSession = [System.IO.File]::ReadAllText((Join-Path $repoRoot "config\session_context.md"))
$actualSession = [System.IO.File]::ReadAllText((Join-Path $script:LisaHome "config\session_context.md"))
Assert-True ($expectedSession -eq $actualSession) "PowerShell did not copy the canonical starter session"
Assert-True ($actualSession.Contains("execution:")) "Canonical session lost execution budgets"
[System.IO.File]::WriteAllText((Join-Path $script:LisaHome "config\session_context.md"), "custom user context`n")
New-LisaSessionContext
$preservedSession = [System.IO.File]::ReadAllText((Join-Path $script:LisaHome "config\session_context.md"))
Assert-True ($preservedSession -eq "custom user context`n") "Existing session context was overwritten"
Remove-Item -LiteralPath $script:LisaHome -Recurse -Force -ErrorAction SilentlyContinue

# Model discovery/apply failures are transactional.
$script:LisaHome = Join-Path ([System.IO.Path]::GetTempPath()) ("lisa-model-test-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path (Join-Path $script:LisaHome "state") | Out-Null
function global:lisa { $global:LASTEXITCODE = 1; return 1 }
$discoveryFailed = $false
try { Update-LisaModelManifest } catch { $discoveryFailed = $true }
Assert-True $discoveryFailed "Model discovery failure must fail installation"
Remove-Item -LiteralPath ("Function:\lisa") -ErrorAction SilentlyContinue
function global:lisa {
    $global:LASTEXITCODE = if ($args[1] -eq "apply") { 1 } else { 0 }
    return $global:LASTEXITCODE
}
Set-Content -LiteralPath (Join-Path $script:LisaHome "state\models.proposed.yaml") -Value "proposal"
$applyFailed = $false
try { Update-LisaModelManifest } catch { $applyFailed = $true }
Assert-True $applyFailed "Model apply failure must fail installation"
Remove-Item -LiteralPath ("Function:\lisa") -ErrorAction SilentlyContinue
function global:lisa { $global:LASTEXITCODE = 0; return 0 }
$missingActiveFailed = $false
try { Update-LisaModelManifest } catch { $missingActiveFailed = $true }
Assert-True $missingActiveFailed "Apply without an active manifest must fail installation"
Remove-Item -LiteralPath ("Function:\lisa") -ErrorAction SilentlyContinue
Remove-Item -LiteralPath $script:LisaHome -Recurse -Force -ErrorAction SilentlyContinue

# Top-level orchestration: failed verification prevents the success banner,
# while skipped diagnostics still require model discovery to succeed.
function global:Install-UvIfMissing {}
function global:Install-LisaTool {}
function global:New-LisaEnvFile {}
function global:New-LisaSessionContext {}
function global:Write-PostInstallGuidance { Write-Host "UNEXPECTED SUCCESS" }
function global:uv { $global:LASTEXITCODE = 0; return "uv 0.0.0" }
function global:lisa {
    if ($args[0] -eq "--version") {
        $global:LASTEXITCODE = 0
        Write-Output "lisa-cli v0.5.0"
        Write-Output "lisa v0.7.0"
        return
    }
    if ($args[0] -eq "verify") { $global:LASTEXITCODE = 1; return 1 }
    $global:LASTEXITCODE = 0
    return 0
}
function global:Invoke-Native {
    param([string]$FilePath, [string[]]$ArgumentList)
    if ($ArgumentList[1] -eq "discover") {
        New-Item -ItemType Directory -Force -Path (Join-Path $script:LisaHome "state") | Out-Null
        Set-Content -LiteralPath (Join-Path $script:LisaHome "state\models.proposed.yaml") -Value "proposal"
        return 0
    }
    if ($ArgumentList[1] -eq "apply") {
        New-Item -ItemType Directory -Force -Path (Join-Path $script:LisaHome "config") | Out-Null
        Set-Content -LiteralPath (Join-Path $script:LisaHome "config\models.yaml") -Value "model_id: test"
        return 0
    }
    if ($ArgumentList[0] -eq "verify") { return 1 }
    return 0
}
$script:LisaHome = Join-Path ([System.IO.Path]::GetTempPath()) ("lisa-main-test-" + [guid]::NewGuid().ToString("N"))
$SkipDiagnostics = $false
$verifyFailed = $false
try { Install-LisaHarness } catch { $verifyFailed = $true }
Assert-True $verifyFailed "Final verification failure must fail installation"
$SkipDiagnostics = $true
function global:Update-LisaModelManifest { throw "simulated model bootstrap failure" }
$bootstrapFailed = $false
try { Install-LisaHarness } catch { $bootstrapFailed = $true }
Assert-True $bootstrapFailed "SkipDiagnostics must not suppress model bootstrap failure"
Remove-Item -LiteralPath $script:LisaHome -Recurse -Force -ErrorAction SilentlyContinue

# Version relay: both component lines print, and a bare single lisa line
# (older CLI releases) is relabeled lisa-cli.
function global:lisa {
    if ($args[0] -eq "--version") {
        $global:LASTEXITCODE = 0
        Write-Output "lisa-cli v0.5.0"
        Write-Output "lisa v0.7.0"
        return
    }
    $global:LASTEXITCODE = 0
    return 0
}
function global:Invoke-Native { param([string]$FilePath, [string[]]$ArgumentList) return 0 }
function global:Update-LisaModelManifest { $global:LASTEXITCODE = 0; return 0 }
$script:LisaHome = Join-Path ([System.IO.Path]::GetTempPath()) ("lisa-version-test-" + [guid]::NewGuid().ToString("N"))
$relayOutput = Install-LisaHarness 6>&1
$relayText = ($relayOutput | Out-String)
Assert-True ($relayText -match "OK: lisa-cli v0\.5\.0") "CLI version line must be printed"
Assert-True ($relayText -match "OK: lisa v0\.7\.0") "Framework version line must be printed"
Remove-Item -LiteralPath $script:LisaHome -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath ("Function:\lisa") -ErrorAction SilentlyContinue

# A bare single lisa version line is relabeled as the CLI release.
function global:lisa {
    if ($args[0] -eq "--version") {
        $global:LASTEXITCODE = 0
        Write-Output "lisa v0.5.0"
        return
    }
    $global:LASTEXITCODE = 0
    return 0
}
$script:LisaHome = Join-Path ([System.IO.Path]::GetTempPath()) ("lisa-version-legacy-test-" + [guid]::NewGuid().ToString("N"))
$legacyOutput = Install-LisaHarness 6>&1
$legacyText = ($legacyOutput | Out-String)
Assert-True ($legacyText -match "OK: lisa-cli v0\.5\.0") "Legacy bare version line must be relabeled as the CLI"
Assert-True (-not ($legacyText -match "OK: lisa v0\.5\.0")) "Legacy bare version line must be relabeled, not echoed"
Remove-Item -LiteralPath $script:LisaHome -Recurse -Force -ErrorAction SilentlyContinue
Remove-Item -LiteralPath ("Function:\lisa") -ErrorAction SilentlyContinue

Write-Output "PowerShell installer tests passed"

# -Clean / -Reset: run against a throwaway data dir with uv stubbed so no real
# install or uninstall is ever touched.
$sandbox = Join-Path ([System.IO.Path]::GetTempPath()) ("lisa-installer-test-" + [guid]::NewGuid().ToString("N"))
$savedDataDir = [Environment]::GetEnvironmentVariable("LISA_DATA_DIR")
$savedPacksVenv = [Environment]::GetEnvironmentVariable("LISA_PACKS_VENV")
try {
    $dataDir = Join-Path $sandbox ".lisa"
    [Environment]::SetEnvironmentVariable("LISA_DATA_DIR", $dataDir)
    [Environment]::SetEnvironmentVariable("LISA_PACKS_VENV", $null)
    $script:LisaHome = Get-LisaHome

    foreach ($dir in @("venv", "state", "config")) {
        New-Item -ItemType Directory -Force -Path (Join-Path $dataDir $dir) | Out-Null
    }
    foreach ($seeded in @(
            "venv\pyvenv.cfg",
            ".packs-venv.lock",
            "state\installed-packs.json",
            "state\installed-packs.json.lock",
            "state\models.proposed.yaml",
            "config\models.yaml",
            "config\session_context.md"
        )) {
        Set-Content -LiteralPath (Join-Path $dataDir $seeded) -Value ""
    }

    # uv is stubbed by replacing the function the installer resolves at call time.
    function global:uv { $script:uvCall = ($args -join " "); return 0 }

    Assert-True ((Get-PacksVenvPath) -eq (Join-Path $dataDir "venv")) "Expected the data dir's venv"

    Clear-LisaInstallState
    Assert-True ($script:uvCall -eq "tool uninstall lisa-cli") "Expected uv tool uninstall"
    Assert-True (-not (Test-Path -LiteralPath (Join-Path $dataDir "venv"))) "Packs venv survived -Clean"
    Assert-True (-not (Test-Path -LiteralPath (Join-Path $dataDir ".packs-venv.lock"))) "Packs venv lock survived -Clean"
    Assert-True (-not (Test-Path -LiteralPath (Join-Path $dataDir "state\installed-packs.json"))) "Pack lock survived -Clean"
    Assert-True (-not (Test-Path -LiteralPath (Join-Path $dataDir "state\installed-packs.json.lock"))) "Pack lock sidecar survived -Clean"
    Assert-True (Test-Path -LiteralPath (Join-Path $dataDir "config\models.yaml")) "-Clean must not touch the model manifest"

    Reset-LisaSeededState
    Assert-True (-not (Test-Path -LiteralPath (Join-Path $dataDir "config\models.yaml"))) "Model manifest survived -Reset"
    Assert-True (-not (Test-Path -LiteralPath (Join-Path $dataDir "state\models.proposed.yaml"))) "Model proposal survived -Reset"
    Assert-True (-not (Test-Path -LiteralPath (Join-Path $dataDir "config\session_context.md"))) "Session context survived -Reset"

    # A uv failure other than "not installed" (exit 2) must not abort -Clean.
    New-Item -ItemType Directory -Force -Path (Join-Path $dataDir "venv"), (Join-Path $dataDir "state") | Out-Null
    Set-Content -LiteralPath (Join-Path $dataDir "state\installed-packs.json") -Value "{}"
    function global:uv { $script:uvCall = ($args -join " "); $global:LASTEXITCODE = 1; return 1 }
    Clear-LisaInstallState
    Assert-True (-not (Test-Path -LiteralPath (Join-Path $dataDir "state\installed-packs.json"))) "Pack lock survived a failed uninstall"

    function global:uv { $script:uvCall = ($args -join " "); $global:LASTEXITCODE = 0; return 0 }

    # LISA_PACKS_VENV is an explicit override and must win over the data dir.
    [Environment]::SetEnvironmentVariable("LISA_PACKS_VENV", (Join-Path $sandbox "custom-venv"))
    Assert-True ((Get-PacksVenvPath) -eq (Join-Path $sandbox "custom-venv")) "LISA_PACKS_VENV override ignored"
    [Environment]::SetEnvironmentVariable("LISA_PACKS_VENV", $null)

    # A profile shares the base data dir's packs venv.
    $script:LisaHome = Join-Path (Join-Path $dataDir "profiles") "work"
    Assert-True (
        (Get-PacksVenvPath) -eq (Join-Path $dataDir "venv")
    ) "Profile must share the base packs venv"

    # A profile under a relocated profiles root (LISA_PROFILES_DIR) still
    # shares the base data dir's packs venv.
    $relocatedRoot = Join-Path (Join-Path $sandbox "OneDrive") "Lisa.Profiles"
    $script:LisaHome = Join-Path $relocatedRoot "work"
    [Environment]::SetEnvironmentVariable("LISA_PROFILES_DIR", $relocatedRoot)
    Assert-True (
        (Get-PacksVenvPath) -eq (Join-Path $dataDir "venv")
    ) "Relocated profile must share the base packs venv"
    [Environment]::SetEnvironmentVariable("LISA_PROFILES_DIR", $null)

    Write-Output "PowerShell clean/reset tests passed"
}

finally {
    [Environment]::SetEnvironmentVariable("LISA_DATA_DIR", $savedDataDir)
    [Environment]::SetEnvironmentVariable("LISA_PACKS_VENV", $savedPacksVenv)
    [Environment]::SetEnvironmentVariable("LISA_PROFILES_DIR", $null)
    Remove-Item -LiteralPath $sandbox -Recurse -Force -ErrorAction SilentlyContinue
}

# CI's pwsh wrapper propagates $LASTEXITCODE: close explicitly so a native
# command's nonzero exit inside a passing test (e.g. uninstalling a tool
# that is already gone) cannot fail the run.
exit 0
