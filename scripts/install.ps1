# Installs the native `potpie` and `potpie-daemon` on Windows.
#
#   irm https://github.com/potpie-ai/potpie/releases/latest/download/install.ps1 | iex
#
# POTPIE_VERSION      a release such as 3.0.0. Default: the newest one.
# POTPIE_INSTALL_DIR  Default: %LOCALAPPDATA%\Programs\potpie
# POTPIE_ARCHIVE      an archive on this machine, instead of a download.
#
# An older `potpie` from uv or pip stays where it is, because `potpie setup`
# can need it to read an old graph.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$machine = switch ([Runtime.InteropServices.RuntimeInformation]::OSArchitecture) {
    'X64' { 'x86_64' }
    'Arm64' { 'aarch64' }
    default { throw "there is no release for $_" }
}
$name = "potpie-windows-$machine.zip"
$root = $env:POTPIE_INSTALL_DIR
if (-not $root) { $root = Join-Path $env:LOCALAPPDATA 'Programs\potpie' }
New-Item -ItemType Directory -Force $root | Out-Null
$work = Join-Path $root ".install.$PID"
New-Item -ItemType Directory -Force $work | Out-Null
try {
    $archive = Join-Path $work $name
    if ($env:POTPIE_ARCHIVE) {
        Copy-Item $env:POTPIE_ARCHIVE $archive
    } else {
        $releases = 'https://github.com/potpie-ai/potpie/releases'
        $from = "$releases/latest/download"
        if ($env:POTPIE_VERSION) { $from = "$releases/download/potpie-v$env:POTPIE_VERSION" }
        Write-Host "downloading $from/$name"
        Invoke-WebRequest -UseBasicParsing "$from/$name" -OutFile $archive
        $sums = Join-Path $work 'SHA256SUMS'
        Invoke-WebRequest -UseBasicParsing "$from/SHA256SUMS" -OutFile $sums
        $wanted = Get-Content $sums | ForEach-Object { , ($_ -split '\s+') } |
            Where-Object { $_[1] -eq $name } | ForEach-Object { $_[0] }
        $found = (Get-FileHash -Algorithm SHA256 $archive).Hash
        if (-not $wanted -or $wanted -ne $found) {
            throw "$name does not have the SHA-256 of its release"
        }
    }
    $new = Join-Path $work 'new'
    Expand-Archive $archive $new
    $version = (& (Join-Path $new 'potpie.exe') --version).Split(' ')[-1]
    if ($LASTEXITCODE -ne 0) { throw 'the programs do not run on this machine' }

    # Windows does not replace a program that runs, so stop the daemon first.
    $target = Join-Path $root 'bin'
    if (Test-Path $target) {
        & (Join-Path $target 'potpie.exe') daemon stop 2>&1 | Out-Null
        $old = Join-Path $work 'old'
        for ($try = 1; ; $try++) {
            try { Move-Item $target $old; break }
            catch { if ($try -eq 20) { throw }; Start-Sleep -Milliseconds 250 }
        }
    }
    Move-Item $new $target
    Write-Host "installed potpie $version in $target"

    $path = [Environment]::GetEnvironmentVariable('Path', 'User')
    if (($path -split ';') -notcontains $target -and -not $env:POTPIE_KEEP_PATH) {
        [Environment]::SetEnvironmentVariable('Path', "$target;$path", 'User')
        $env:Path = "$target;$env:Path"
        Write-Host "put $target first on PATH. Terminals that are open need a restart"
    }
} finally {
    Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
}
