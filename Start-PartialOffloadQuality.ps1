[CmdletBinding()]
param([string]$ResumeFolder)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$unsloth = Join-Path $env:USERPROFILE '.unsloth'
$studio = Join-Path $unsloth 'studio\unsloth_studio'
$python = Join-Path $studio 'Scripts\python.exe'
$cuda = Join-Path $studio 'Lib\site-packages\torch\lib'
$server = Join-Path $unsloth 'llama.cpp\build\bin\Release\llama-server.exe'
$model = Join-Path $root 'models\Llama-3.2-3B-Instruct-Q4_K_M.gguf'
$dataset = Join-Path $PSScriptRoot 'assets\squad-dev-v1.1.json'
$reference = Join-Path $PSScriptRoot 'results\llama-retrieval-32k-b\retrieval.csv'
$results = Join-Path $PSScriptRoot 'results'
if ($ResumeFolder) {
    $out = (Resolve-Path -LiteralPath $ResumeFolder).Path
    if ((Split-Path -Parent $out) -ne $results -or (Split-Path -Leaf $out) -notlike 'partial-offload-paired-32k-*') {
        throw 'ResumeFolder must be a paired-offload results directory.'
    }
    if (Test-Path -LiteralPath (Join-Path $out 'paired.csv')) {
        throw "This run already has a paired report in $out."
    }
} else {
    $out = Join-Path $results ('partial-offload-paired-32k-' + (Get-Date -Format 'yyyyMMdd-HHmmssfff'))
}

# The 32K retrieval run has more VRAM headroom than the 112K capacity probe.
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'Start-QuietCapacity.ps1') -CheckOnly -MaxIdleUsedMiB 1200
if ($LASTEXITCODE -ne 0) { throw 'RTX startup check failed. Rerun when the GPU is quiet.' }
if (-not $ResumeFolder) { New-Item -ItemType Directory -Path $out | Out-Null }
Write-Host "Results: $out"

function Run-Placement($label, $layers, $expected) {
    $folder = Join-Path $out $label
    $arguments = @(
        '-B', (Join-Path $PSScriptRoot 'context_study.py'),
        '--server', $server, '--cuda', $cuda, '--model', $model, '--dataset', $dataset,
        '--out', $folder, '--stage', 'retrieval', '--template', 'llama3',
        '--context-limit', '131072', '--retrieval-lengths', '32768', '--retrieval-timeout', '180',
        '--retrieval-cases', '48', '--retrieval-reference', $reference, '--kv-types', 'q4_0',
        '--gpu-layers', [string]$layers, '--allow-missing-process-telemetry',
        '--retrieval-case-ids', '1', '2', '3'
    )
    if (Test-Path -LiteralPath (Join-Path $folder 'retrieval.csv')) {
        Write-Host "Reusing completed $label results from $folder"
    } else {
        Write-Host "Running $label ($expected/29 layers on CUDA)"
        & $python @arguments | Out-Host
        if ($LASTEXITCODE -ne 0) { throw "$label failed. See $folder." }
    }
    $log = Get-Content -LiteralPath (Join-Path $folder 'retrieval-q4_0-32768.log') -Raw
    if ($log -notmatch "offloaded $expected/29 layers to GPU") {
        throw "Unexpected layer placement in $label. See $folder."
    }
    $buffers = @{}
    foreach ($match in [regex]::Matches($log, 'llama_kv_cache:\s+(\S+)\s+KV buffer size\s*=\s+([\d.]+) MiB')) {
        $buffers[$match.Groups[1].Value] = [double]::Parse($match.Groups[2].Value, [Globalization.CultureInfo]::InvariantCulture)
    }
    if (-not $buffers.ContainsKey('CUDA0')) { throw "CUDA KV allocation was not logged for $label." }
    $hostMiB = ($buffers.Keys | Where-Object { $_ -ne 'CUDA0' } | ForEach-Object { $buffers[$_] } |
        Measure-Object -Sum).Sum
    if ($expected -lt 29 -and $hostMiB -le 0) { throw "Host KV allocation was not confirmed for $label." }

    $events = Get-Content -LiteralPath (Join-Path $folder 'events.jsonl') | ForEach-Object { $_ | ConvertFrom-Json }
    $peak = $events | Where-Object phase -eq 'retrieval_peak' | Select-Object -Last 1
    [pscustomobject]@{
        label = $label
        rows = @($events | Where-Object phase -eq 'retrieval' | Sort-Object case)
        cuda_kv_mib = $buffers['CUDA0']
        host_kv_mib = [double]$hostMiB
        peak_device_mib = $peak.peak_device_mib
        peak_shared_mib = $peak.peak_process_shared_mib
    }
}

$full = Run-Placement 'full-gpu' 999 29
# The reported 29 layers include the output layer. Leaving seven repeating layers
# on CPU means 21 attention layers plus the output layer stay on CUDA.
$split = Run-Placement 'seven-cpu' 22 22
if ($full.rows.Count -ne 3 -or $split.rows.Count -ne 3) { throw 'Expected three complete pairs.' }

$pairs = for ($i = 0; $i -lt 3; $i++) {
    $a = $full.rows[$i]
    $b = $split.rows[$i]
    if ($a.case -ne $b.case -or $a.prompt_sha256 -cne $b.prompt_sha256) {
        throw "Prompt mismatch for case $($a.case)."
    }
    [pscustomobject]@{
        case = $a.case
        prompt_sha256 = $a.prompt_sha256
        full_answer = $a.answer
        split_answer = $b.answer
        full_contains = $a.contains
        split_contains = $b.contains
        full_exact = $a.exact
        split_exact = $b.exact
        full_prefill_seconds = [math]::Round($a.prefill_seconds, 2)
        split_prefill_seconds = [math]::Round($b.prefill_seconds, 2)
        full_decode_tokens = $a.timings.predicted_n
        split_decode_tokens = $b.timings.predicted_n
        full_decode_tok_s = [math]::Round($a.timings.predicted_per_second, 2)
        split_decode_tok_s = [math]::Round($b.timings.predicted_per_second, 2)
    }
}
$pairs | Export-Csv -LiteralPath (Join-Path $out 'paired.csv') -NoTypeInformation
@($full, $split) | Select-Object label,cuda_kv_mib,host_kv_mib,peak_device_mib,peak_shared_mib |
    Export-Csv -LiteralPath (Join-Path $out 'memory.csv') -NoTypeInformation
@($full, $split) | Format-Table label,cuda_kv_mib,host_kv_mib,peak_device_mib,peak_shared_mib -AutoSize
$pairs | Format-Table case,full_contains,split_contains,full_prefill_seconds,split_prefill_seconds,full_decode_tok_s,split_decode_tok_s -AutoSize
Write-Host "Verified 3 paired prompt hashes. Results: $out"
