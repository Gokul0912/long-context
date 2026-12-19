[CmdletBinding()]
param(
    [switch]$CheckOnly,
    [ValidateRange(1, 6141)]
    [int]$MaxIdleUsedMiB = 450,
    [ValidateRange(1, 1440)]
    [int]$TimeoutMinutes = 30
)

$ErrorActionPreference = 'Stop'
$nvidiaSmi = (Get-Command nvidia-smi.exe -CommandType Application).Source
$format = '--format=csv,noheader,nounits'
$query = '--query-gpu=index,name,uuid,memory.used,memory.free,memory.total'
$peakIdle = 0

for ($sample = 0; $sample -lt 3; $sample++) {
    $rows = & $nvidiaSmi -i 0 $query $format
    if ($LASTEXITCODE -ne 0 -or @($rows).Count -ne 1) {
        throw 'Could not read memory usage for NVIDIA GPU 0.'
    }
    $gpu = $rows | ConvertFrom-Csv -Header Index,Name,Uuid,UsedMiB,FreeMiB,TotalMiB
    if ($gpu.Name -notmatch 'GeForce RTX 4050 Laptop' -or $gpu.Uuid.Trim() -notmatch '^GPU-[a-f0-9-]+$') {
        throw "Expected the RTX 4050 Laptop GPU at NVIDIA index 0. Found $($gpu.Name)."
    }
    $peakIdle = [Math]::Max($peakIdle, [int]$gpu.UsedMiB)
    Write-Host ("{0}: {1} MiB used, {2} MiB free" -f $gpu.Name.Trim(), $gpu.UsedMiB.Trim(), $gpu.FreeMiB.Trim())
    if ($sample -lt 2) { Start-Sleep -Milliseconds 750 }
}

Write-Host 'NVIDIA compute processes (per-process memory can be unavailable under WDDM):'
$processes = & $nvidiaSmi -i 0 '--query-compute-apps=pid,process_name,used_gpu_memory' $format
if ($LASTEXITCODE -ne 0) {
    Write-Host 'Compute process list unavailable.'
} elseif ($processes) {
    $processes | ForEach-Object { Write-Host $_ }
} else {
    Write-Host 'No listed CUDA compute processes.'
}

if ($peakIdle -gt $MaxIdleUsedMiB) {
    Write-Warning "Probe skipped. Peak startup usage was $peakIdle MiB, above the $MaxIdleUsedMiB MiB quiet-GPU threshold."
    exit 2
}
Write-Host "Quiet-GPU check passed (peak $peakIdle MiB, threshold $MaxIdleUsedMiB MiB)."
if ($CheckOnly) { exit 0 }

$python = Join-Path (Split-Path -Parent $PSScriptRoot) 'kvpress-env\Scripts\python.exe'
$probe = Join-Path $PSScriptRoot 'kv_capacity.py'
$runName = 'lowbit-3bit-g64-capacity-quiet-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
$resultPath = Join-Path (Join-Path $PSScriptRoot 'results') $runName
$previousCudaDevices = [Environment]::GetEnvironmentVariable('CUDA_VISIBLE_DEVICES', 'Process')
try {
    $env:CUDA_VISIBLE_DEVICES = $gpu.Uuid.Trim()
    & $python -B $probe --timeout-minutes $TimeoutMinutes --out $resultPath
    $probeExitCode = $LASTEXITCODE
} finally {
    [Environment]::SetEnvironmentVariable('CUDA_VISIBLE_DEVICES', $previousCudaDevices, 'Process')
}
exit $probeExitCode
