# Tests install.ps1 on Linux or macOS, with shell scripts in place of the
# programs. It needs no network and changes nothing outside of a temporary folder.
$ErrorActionPreference = 'Stop'

$installer = Join-Path $PSScriptRoot 'install.ps1'
$work = Join-Path ([IO.Path]::GetTempPath()) ([Guid]::NewGuid())
New-Item -ItemType Directory $work | Out-Null
$start = Get-Location
Set-Location $work
$env:POTPIE_KEEP_PATH = '1'
$env:LOCALAPPDATA = Join-Path $work 'local'

# An archive. `$inBin` is what the program does once it is in its last place.
function New-Archive($name, $version, $programs, $inBin = ':') {
    New-Item -ItemType Directory "$name/ui" | Out-Null
    Set-Content "$name/ui/index.html" 'page'
    Set-Content "$name/mark" $name
    foreach ($program in $programs) {
        $path = "$name/$program.exe"
        Set-Content $path "#!/bin/sh`ncase `$0 in */bin/*) $inBin ;; esac`necho $program $version"
        chmod 755 $path
    }
    Push-Location $name
    zip -qr "../$name.zip" .
    Pop-Location
}
# The one of PowerShell drops the modes, which only Windows can do without.
function Expand-Archive($archive, $folder) { unzip -q $archive -d $folder }
function Install($name) {
    $env:POTPIE_ARCHIVE = Join-Path $work "$name.zip"
    & $installer *> said
}
function Assert-Installed($root, $name) {
    $mark = Get-Content (Join-Path $root 'bin/mark')
    if ($mark -ne $name) { throw "failed: $root has $mark, and not $name" }
    & (Join-Path $root 'bin/potpie-daemon.exe') --version | Out-Null
    $left = Get-ChildItem -Force $root | Where-Object Name -ne 'bin'
    if ($left) { throw "failed: $root still has $left" }
}

try {
    $both = 'potpie', 'potpie-daemon'
    New-Archive first 1.0.0 $both
    New-Archive again 1.0.0 $both
    New-Archive alone 1.1.0 'potpie'
    New-Archive broken 1.1.0 $both 'exit 1'
    $root = Join-Path $env:LOCALAPPDATA 'Programs/potpie'

    Install first
    Assert-Installed $root first
    foreach ($wrong in 'alone', 'broken') {
        $failed = $false
        try { Install $wrong } catch { $failed = $true }
        if (-not $failed) { throw "failed: $wrong was installed" }
        Assert-Installed $root first
    }
    Install again
    Assert-Installed $root again

    $env:POTPIE_INSTALL_DIR = 'custom'
    Install first
    Assert-Installed (Join-Path $work 'custom') first
    if (-not (Select-String -SimpleMatch (Join-Path $work 'custom') said)) {
        throw 'failed: PATH would get a relative folder'
    }
    'ok'
} finally {
    Set-Location $start
    Remove-Item -Recurse -Force $work
}
