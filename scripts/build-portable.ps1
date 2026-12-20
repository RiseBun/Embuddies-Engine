# Build on an x64 MSVC host. Do not overwrite an existing distribution.
param(
    [string]$Output = 'dist/Embuddies.exe',
    [switch]$Cuda
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$dest = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Output)
if (Test-Path -LiteralPath $dest) { throw "Already exists: $dest" }
$flags = $env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS
$device = $env:EMB_CUDA_BUILD
Push-Location $root
try {
    $env:EMB_CUDA_BUILD = if ($Cuda) { '1' } else { '0' }
    $env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS = '-C target-feature=+crt-static'
    $artifacts = cargo build -r --locked -p emb-cli --target x86_64-pc-windows-msvc --message-format=json-render-diagnostics
    if ($LASTEXITCODE) { throw 'Native build failed' }
    $binary = $artifacts | ForEach-Object { ConvertFrom-Json $_ } |
        Where-Object { $_.reason -eq 'compiler-artifact' -and $_.target.name -eq 'emb' -and $_.executable } |
        Select-Object -ExpandProperty executable -First 1
    if (-not $binary) { throw 'No executable reported by Cargo' }
    [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($dest))
    [IO.File]::Copy($binary, $dest, $false)
    Get-FileHash -LiteralPath $dest -Algorithm SHA256
} finally {
    Pop-Location
    $env:CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_RUSTFLAGS = $flags
    $env:EMB_CUDA_BUILD = $device
}
