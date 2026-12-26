# Installs the native `potpie` and `potpie-daemon` on Windows.
#
#   irm https://github.com/potpie-ai/potpie/releases/latest/download/install.ps1 | iex
#
# POTPIE_VERSION      a release such as 2.2.0. Default: the newest one.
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
# PATH needs a folder that is right from everywhere.
$root = [IO.Path]::GetFullPath([IO.Path]::Combine((Get-Location).ProviderPath, $root))
New-Item -ItemType Directory -Force $root | Out-Null

# The version of the programs in a folder, if both work.
function Get-Installed($folder) {
    $versions = foreach ($program in 'potpie.exe', 'potpie-daemon.exe') {
        $path = Join-Path $folder $program
        if (-not (Test-Path $path)) { throw "$program is missing" }
        $said = & $path --version
        if ($LASTEXITCODE -ne 0 -or -not $said) { throw "$program does not run on this machine" }
        "$said".Split(' ')[-1]
    }
    if ($versions[0] -ne $versions[1]) { throw 'potpie and potpie-daemon differ' }
    if (-not (Test-Path (Join-Path $folder 'ui/index.html'))) {
        throw 'the pages of the graph explorer are missing'
    }
    $versions[0]
}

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
    $version = Get-Installed $new

    # Windows does not replace a program that runs, so stop the daemon first.
    $target = Join-Path $root 'bin'
    # Not in $work, which goes away also after a failure.
    $old = Join-Path $root ".old.$PID"
    if (Test-Path $target) {
        & (Join-Path $target 'potpie.exe') daemon stop 2>&1 | Out-Null
        for ($try = 1; ; $try++) {
            try { Move-Item $target $old; break }
            catch { if ($try -eq 20) { throw }; Start-Sleep -Milliseconds 250 }
        }
    }
    try {
        Move-Item $new $target
        if ((Get-Installed $target) -ne $version) { throw "the programs in $target do not run" }
    } catch {
        if (Test-Path $old) {
            try {
                if (Test-Path $target) { Remove-Item -Recurse -Force $target }
                Move-Item $old $target
            } catch {
                Write-Host "the release from before is in $old. Move it to $target"
            }
        }
        throw
    }
    Get-ChildItem -Force $root -Filter '.old.*' |
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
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
