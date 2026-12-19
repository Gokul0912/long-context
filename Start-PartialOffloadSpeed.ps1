[CmdletBinding()]
param([switch]$FiveCpu)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$unsloth = Join-Path $env:USERPROFILE '.unsloth'
$settings = @{
    Bench = Join-Path $unsloth 'llama.cpp\build\bin\Release\llama-bench.exe'
    CudaDllDirectory = Join-Path $unsloth 'studio\unsloth_studio\Lib\site-packages\torch\lib'
    Model = Join-Path $root 'models\Llama-3.2-3B-Instruct-Q4_K_M.gguf'
    Context = 32768
    Cache = 'q4_0'
    Generate = 64
    Repetitions = 1
    DecodeOnly = $true
    CaseTimeoutSeconds = 180
}

& powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'Start-QuietCapacity.ps1') -CheckOnly -MaxIdleUsedMiB 1200
if ($LASTEXITCODE -ne 0) { throw 'RTX startup check failed. Rerun when the GPU is quiet.' }

$runner = Join-Path $PSScriptRoot 'Run-Benchmark.ps1'
if ($FiveCpu) {
    $results = Join-Path $PSScriptRoot 'results'
    $out = Join-Path $results ('five-cpu-speed-32k-' + (Get-Date -Format 'yyyyMMdd-HHmmssfff'))
    $runs = @(
        @{ Label = 'Full GPU'; Folder = (Join-Path $results '20261218T074806544Z'); Layers = 999 },
        @{ Label = 'Five CPU'; Folder = $out; Layers = 24 },
        @{ Label = 'Seven CPU'; Folder = (Join-Path $results '20261218T074832856Z'); Layers = 22 }
    )
    foreach ($saved in @($runs[0], $runs[2])) {
        if (-not (Test-Path -LiteralPath (Join-Path $saved.Folder 'summary.csv') -PathType Leaf)) {
            throw "Saved comparison is missing: $($saved.Folder)"
        }
    }
    Write-Host 'Five attention layers on CPU (24/29 layers on CUDA)'
    & $runner @settings -GpuLayers 24 -OutputDirectory $out

    $comparison = foreach ($run in $runs) {
        $raw = Get-Content -LiteralPath (Join-Path $run.Folder 'decode-32768-q4_0.json') -Raw | ConvertFrom-Json
        $row = Import-Csv -LiteralPath (Join-Path $run.Folder 'summary.csv')
        $hash = (Get-Content -LiteralPath (Join-Path $run.Folder 'model-sha256.json') -Raw | ConvertFrom-Json).Hash
        if ($raw.n_depth -ne 32768 -or $raw.n_gen -ne 64 -or $raw.n_gpu_layers -ne $run.Layers -or
            $raw.type_k -ne 'q4_0' -or $raw.type_v -ne 'q4_0' -or $raw.build_commit -ne 'd967bd480' -or
            $raw.flash_attn -ne 1 -or -not $hash -or @($row).Count -ne 1) {
            throw "Incompatible comparison run: $($run.Folder)"
        }
        [pscustomobject]@{
            placement = $run.Label
            tokens_per_second = $row.tokens_per_second
            mean_ms_per_token = $row.mean_decode_block_ms_per_token
            cuda_kv_mib = $row.cuda_kv_buffer_mib
            model_sha256 = $hash
        }
    }
    if (@($comparison.model_sha256 | Select-Object -Unique).Count -ne 1) {
        throw 'Model hashes differ across runs.'
    }
    $columns = @('placement', 'tokens_per_second', 'mean_ms_per_token', 'cuda_kv_mib')
    $comparison | Select-Object $columns | Export-Csv -LiteralPath (Join-Path $out 'comparison.csv') -NoTypeInformation
    $comparison | Format-Table -Property $columns -AutoSize
    Write-Host "Comparison: $out\comparison.csv"
    exit 0
}

Write-Host 'Full GPU (29/29 layers on CUDA)'
& $runner @settings -GpuLayers 999
Write-Host 'Seven attention layers on CPU (22/29 layers on CUDA)'
& $runner @settings -GpuLayers 22
