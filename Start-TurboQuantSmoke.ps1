[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$version = 'tqp-v0.4.0'
$asset = "turboquant-plus-$version-windows-x64-cuda12.4.zip"
$url = "https://github.com/TheTom/llama-cpp-turboquant/releases/download/$version/$asset"
$sha256 = '033c0a2ce4d876bd1f4c840f1c6eef9a3a55f6af54e20f61bde59e7b2181e6d7'
$workspace = Split-Path -Parent $PSScriptRoot
$installRoot = Join-Path $workspace 'tools\turboquant-plus'
$releaseDir = Join-Path $installRoot $version
$marker = Join-Path $releaseDir 'archive-sha256.txt'
$archive = Join-Path $installRoot $asset
$model = Join-Path $workspace 'models\Llama-3.2-3B-Instruct-Q4_K_M.gguf'
if (-not (Test-Path -LiteralPath $model -PathType Leaf)) {
    throw "The local benchmark model was not found at $model."
}

if (-not (Test-Path -LiteralPath $releaseDir)) {
    New-Item -ItemType Directory -Path $installRoot -Force | Out-Null
    if (-not (Test-Path -LiteralPath $archive)) {
        $download = "$archive.$PID.partial"
        Write-Host "Downloading the 798 MB pinned TurboQuant+ release to $download"
        $previousProgress = $ProgressPreference
        try {
            $ProgressPreference = 'SilentlyContinue'
            Invoke-WebRequest -Uri $url -OutFile $download -UseBasicParsing
        } finally {
            $ProgressPreference = $previousProgress
        }
        if ((Get-FileHash -LiteralPath $download -Algorithm SHA256).Hash -ne $sha256) {
            throw "Release checksum mismatch. The unverified file is at $download."
        }
        Move-Item -LiteralPath $download -Destination $archive
    }
    if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $sha256) {
        throw "Release checksum mismatch. The unverified file is at $archive."
    }
    $stage = Join-Path $installRoot "$version.$PID.extracting"
    New-Item -ItemType Directory -Path $stage | Out-Null
    Write-Host "Extracting the verified release to $stage"
    Expand-Archive -LiteralPath $archive -DestinationPath $stage
    $stagedBench = @(Get-ChildItem -LiteralPath $stage -Recurse -File -Filter 'llama-bench.exe')
    if ($stagedBench.Count -ne 1) { throw "Expected exactly one llama-bench.exe in $stage." }
    Set-Content -LiteralPath (Join-Path $stage 'archive-sha256.txt') -Value $sha256 -Encoding Ascii
    if (Test-Path -LiteralPath $releaseDir) { throw "Release directory already exists at $releaseDir." }
    Move-Item -LiteralPath $stage -Destination $releaseDir
} elseif (-not (Test-Path -LiteralPath $marker -PathType Leaf) -or
          (Get-Content -LiteralPath $marker -Raw).Trim() -ne $sha256) {
    throw "Existing release directory has no matching setup marker: $releaseDir."
}

$bench = @(Get-ChildItem -LiteralPath $releaseDir -Recurse -File -Filter 'llama-bench.exe')
if ($bench.Count -ne 1) { throw "Expected exactly one llama-bench.exe in $releaseDir." }
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'Start-QuietCapacity.ps1') -CheckOnly
if ($LASTEXITCODE -ne 0) { throw 'The RTX startup check did not pass. Rerun this command once the GPU is quiet.' }

$env:CUDA_DISABLE_GPU_MEMORY_FALLBACK = '1'
Write-Host 'Checking q4_0 and Turbo3 at 8,192 tokens in the same release.'
& (Join-Path $PSScriptRoot 'Run-Benchmark.ps1') -Bench $bench[0].FullName -Model $model `
    -CudaDllDirectory $bench[0].DirectoryName -Context 8192 -Cache q4_0,turbo3 `
    -Generate 32 -Repetitions 1 -CaseTimeoutSeconds 90
