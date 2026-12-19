[CmdletBinding()]
param(
    [string]$Bench,
    [string]$Model = "$PSScriptRoot/assets/qwen2.5-1.5b-instruct-q4_k_m.gguf",
    [string]$CudaDllDirectory,
    [ValidateRange(1, 100)][int]$Repetitions = 3,
    [ValidateRange(1, 512)][int]$Generate = 64,
    [ValidateRange(1, 131072)][int[]]$Context = @(2048, 4096, 8192, 16384),
    [ValidateSet('f16', 'q8_0', 'q4_0', 'turbo3')][string[]]$Cache = @('f16', 'q8_0'),
    [ValidateRange(0, 3600)][int]$CaseTimeoutSeconds = 0,
    [ValidateRange(1, 999)][int]$GpuLayers = 999,
    [switch]$DecodeOnly,
    [string]$OutputDirectory
)
$ErrorActionPreference = 'Stop'
if ($CudaDllDirectory) {
    $env:Path = (Resolve-Path -LiteralPath $CudaDllDirectory).Path + ';' + $env:Path
}
if (-not $Bench) {
    if (-not (Test-Path "$PSScriptRoot/assets")) {
        throw 'Pass -Bench with the path to CUDA-enabled llama-bench.exe.'
    }
    $Bench = Get-ChildItem "$PSScriptRoot/assets" -Recurse -Filter llama-bench.exe |
        Select-Object -First 1 -ExpandProperty FullName
}
if (-not $Bench) { throw 'Pass -Bench with the path to CUDA-enabled llama-bench.exe.' }
$Bench = (Resolve-Path -LiteralPath $Bench).Path
$Model = (Resolve-Path -LiteralPath $Model).Path
# Windows PowerShell 5.1 turns native stderr into errors, which 'Stop' would make fatal.
$ErrorActionPreference = 'Continue'
$devices = & $Bench --list-devices 2>&1 | ForEach-Object { "$_" } | Out-String
$probeExit = $LASTEXITCODE
$helpText = & $Bench --help 2>&1 | ForEach-Object { "$_" } | Out-String
$ErrorActionPreference = 'Stop'
if ($probeExit -or $devices -notmatch '(?m)^\s*CUDA0:.*RTX 4050') {
    throw "Expected CUDA0 to be the RTX 4050. Device probe: $devices"
}
$flashFlag = if ($helpText -match '(?m)--flash-attn[^\r\n]*<0\|1>') { '1' } else { 'on' }
$out = if ($OutputDirectory) { $OutputDirectory } else {
    Join-Path $PSScriptRoot ("results/" + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ'))
}
New-Item -ItemType Directory -Path $out | Out-Null
$query = '--query-gpu=timestamp,name,driver_version,memory.total,memory.used,temperature.gpu,power.draw'
$devices | Set-Content "$out/devices.txt"
nvidia-smi $query '--format=csv' | Set-Content "$out/gpu-before.csv"
Get-FileHash -LiteralPath $Model | ConvertTo-Json | Set-Content "$out/model-sha256.json"
$failed = @()
$phases = if ($DecodeOnly) { @('decode') } else { @('prefill', 'decode') }
foreach ($depth in $Context) {
    foreach ($type in $Cache) {
        foreach ($phase in $phases) {
            $stem = "$out/$phase-$depth-$type"
            $shape = if ($phase -eq 'prefill') { @('-p', "$depth", '-n', '0') } else { @('-p', '0', '-n', "$Generate", '-d', "$depth") }
            $arguments = @('-m', $Model, '-dev', 'CUDA0', '-ngl', "$GpuLayers", '-fa', $flashFlag,
                '-ctk', $type, '-ctv', $type, '-b', '512', '-ub', '512', '-r', "$Repetitions",
                '-o', 'json', '-v') + $shape
            ConvertTo-Json -InputObject $arguments | Set-Content "$stem.args.json"
            Write-Host "$phase at $depth tokens with $type KV"
            # Start-Process redirects natively, so stderr stays plain text in every PowerShell version.
            $quoted = $arguments | ForEach-Object { if ("$_" -match '\s') { '"' + $_ + '"' } else { "$_" } }
            $run = Start-Process -FilePath $Bench -ArgumentList $quoted -NoNewWindow -PassThru `
                -RedirectStandardOutput "$stem.json" -RedirectStandardError "$stem.log"
            if ($CaseTimeoutSeconds -eq 0) {
                $run.WaitForExit()
            } elseif (-not $run.WaitForExit($CaseTimeoutSeconds * 1000)) {
                if (-not $run.HasExited) {
                    Stop-Process -Id $run.Id -ErrorAction SilentlyContinue
                    $run.WaitForExit()
                    throw "Timed out: $phase at $depth tokens with $type KV. See $stem.log."
                }
            }
            if ($run.ExitCode) {
                $failed += "$phase-$depth-$type"
                continue
            }
            $row = @(Get-Content -Raw "$stem.json" | ConvertFrom-Json)[0]
            $log = Get-Content -Raw "$stem.log"
            $placement = [regex]::Match($log, 'offloaded (\d+)/(\d+) layers to GPU')
            if ($row.backends -notmatch 'CUDA' -or $row.avg_ts -le 0 -or
                $row.type_k -ne $type -or $row.type_v -ne $type -or
                -not $placement.Success -or
                [int]$placement.Groups[1].Value -ne [Math]::Min($GpuLayers, [int]$placement.Groups[2].Value) -or
                ($phase -eq 'decode' -and ($row.n_depth -ne $depth -or $row.n_gen -ne $Generate))) {
                $failed += "$phase-$depth-$type"
                continue
            }
            if ($log -match 'converting K and V to f16|no FlashAttention vector kernel compiled') {
                Write-Warning "Attention conversion or fallback reported for $phase with $type KV. See $stem.log."
            }
            $kvBuffer = [regex]::Match($log, 'CUDA0\s+KV buffer size\s+=\s+([\d.]+) MiB')
            [pscustomobject]@{
                phase = $phase
                context_tokens = $depth
                kv = $type
                tokens_per_second = [math]::Round($row.avg_ts, 2)
                stddev_tokens_per_second = [math]::Round($row.stddev_ts, 2)
                cuda_kv_buffer_mib = $(if ($kvBuffer.Success) { $kvBuffer.Groups[1].Value })
                mean_decode_block_ms_per_token = $(if ($phase -eq 'decode') {
                    [math]::Round($row.avg_ns / 1e6 / $Generate, 3)
                })
            } | Export-Csv -Path "$out/summary.csv" -Append -NoTypeInformation
        }
    }
}
nvidia-smi $query '--format=csv' | Set-Content "$out/gpu-after.csv"
$summary = Join-Path $out 'summary.csv'
if (Test-Path -LiteralPath $summary) {
    Import-Csv -LiteralPath $summary | Format-Table phase, context_tokens, kv, tokens_per_second, cuda_kv_buffer_mib -AutoSize
}
Write-Host "Results: $out"
if ($failed.Count) { throw "Failed cases: $($failed -join ', '). See the logs in $out." }
