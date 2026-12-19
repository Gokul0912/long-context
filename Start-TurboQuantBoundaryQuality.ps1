[CmdletBinding()]
param([switch]$FreshPairs)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$release = Join-Path $root 'tools\turboquant-plus\tqp-v0.4.0'
$server = Join-Path $release 'llama-server.exe'
if (-not (Test-Path -LiteralPath $server -PathType Leaf)) { throw "Missing pinned fork: $server" }
$python = Join-Path $env:USERPROFILE '.unsloth\studio\unsloth_studio\Scripts\python.exe'
$results = Join-Path $PSScriptRoot 'results'
$out = Join-Path $results ('turboquant-boundary-32k-' + (Get-Date -Format 'yyyyMMdd-HHmmssfff'))
$reference = Join-Path $results 'llama-retrieval-32k-b\retrieval.csv'
$baseline = @{}
if ($FreshPairs) {
    $caseIds = @('4', '8', '9', '11')
    $mixedOut = Join-Path $out 'mixed'
    $baselineOut = Join-Path $out 'q4_0'
} else {
    $caseIds = @('1', '2')
    $mixedOut = $out
    foreach ($name in 'turboquant-paired-32k-20261218-014300800', 'turboquant-paired-32k-20261218-014505510') {
        $saved = Import-Csv -LiteralPath (Join-Path (Join-Path $results $name) 'retrieval.csv')
        foreach ($row in $saved) {
            if ($row.kv -eq 'q4_0' -and $row.context -eq '32768' -and $row.case -in $caseIds) {
                $baseline[$row.case] = $row
            }
        }
    }
    if ($baseline.Count -ne $caseIds.Count) { throw 'Expected two saved same-fork q4_0 answers.' }
}

# The full q4_0 32K reference added about 3,230 MiB above its Desktop baseline.
# A 1,800 MiB startup ceiling still leaves about 1,100 MiB beyond that reference peak.
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'Start-QuietCapacity.ps1') -CheckOnly -MaxIdleUsedMiB 1800
if ($LASTEXITCODE -ne 0) { throw 'RTX startup check failed. Rerun when the GPU is quiet.' }

$arguments = @(
    '-B', (Join-Path $PSScriptRoot 'context_study.py'),
    '--server', $server, '--cuda', $release,
    '--model', (Join-Path $root 'models\Llama-3.2-3B-Instruct-Q4_K_M.gguf'),
    '--dataset', (Join-Path $PSScriptRoot 'assets\squad-dev-v1.1.json'),
    '--stage', 'retrieval', '--template', 'llama3',
    '--context-limit', '131072', '--retrieval-lengths', '32768', '--retrieval-cases', '48',
    '--retrieval-timeout', '120', '--retrieval-reference', $reference,
    '--allow-missing-process-telemetry', '--retrieval-case-ids'
) + $caseIds
$previous = [Environment]::GetEnvironmentVariable('TURBO_LAYER_ADAPTIVE', 'Process')
try {
    if ($FreshPairs) {
        $env:TURBO_LAYER_ADAPTIVE = '0'
        Write-Host "Running same-fork q4_0 on cases $($caseIds -join ', '). Results: $baselineOut"
        & $python @arguments --out $baselineOut --kv-types q4_0 | Out-Host
        if ($LASTEXITCODE -ne 0) { throw "Baseline failed. See $baselineOut." }
        $baselineLog = Get-Content -LiteralPath (Join-Path $baselineOut 'retrieval-q4_0-32768.log') -Raw
        if ($baselineLog -notmatch 'offloaded 29/29 layers to GPU' -or
            $baselineLog -notmatch 'CUDA0\s+KV buffer size' -or
            $baselineLog -notmatch 'K \(q4_0\)' -or $baselineLog -notmatch 'V \(q4_0\)' -or
            $baselineLog -match 'converting K and V to f16|no FlashAttention vector kernel compiled') {
            throw "The baseline log did not confirm q4_0 K/V on CUDA. See $baselineOut."
        }
        foreach ($row in (Import-Csv -LiteralPath (Join-Path $baselineOut 'retrieval.csv'))) {
            if ($row.case -notin $caseIds -or $baseline.ContainsKey($row.case) -or
                $row.kv -ne 'q4_0' -or $row.context -ne '32768') {
                throw "Unexpected baseline row for case $($row.case)."
            }
            $baseline[$row.case] = $row
        }
        if ($baseline.Count -ne $caseIds.Count) { throw 'Missing baseline cases.' }
    }
    $env:TURBO_LAYER_ADAPTIVE = '5'
    Write-Host "Running mixed cache on cases $($caseIds -join ', '). Results: $mixedOut"
    & $python @arguments --out $mixedOut --kv-types turbo2 --retrieval-key-cache turbo4 | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "Retrieval test failed. See $out." }
} finally {
    [Environment]::SetEnvironmentVariable('TURBO_LAYER_ADAPTIVE', $previous, 'Process')
}

$log = Get-Content -LiteralPath (Join-Path $mixedOut 'retrieval-turbo2-32768.log') -Raw
if ($log -notmatch 'offloaded 29/29 layers to GPU' -or
    $log -notmatch 'Boundary V mode 5: first2\+last2 V=turbo4, rest V=turbo2' -or
    $log -notmatch 'K \(turbo4\)' -or $log -notmatch 'V \(turbo2\)') {
    throw "The log did not confirm the requested placement and cache layout. See $out."
}
$allocation = [regex]::Match($log, 'CUDA0\s+KV buffer size\s*=\s*([\d.]+) MiB')
if (-not $allocation.Success -or $log -match 'converting K and V to f16|no FlashAttention vector kernel compiled') {
    throw "CUDA KV allocation missing or attention fallback reported. See $out."
}
$rows = @(Import-Csv -LiteralPath (Join-Path $mixedOut 'retrieval.csv'))
if ($rows.Count -ne $caseIds.Count -or @($rows.case | Select-Object -Unique).Count -ne $caseIds.Count) {
    throw "Expected $($caseIds.Count) distinct retrieval cases."
}
$paired = foreach ($row in $rows) {
    $ref = $baseline[$row.case]
    if (-not $ref -or $row.kv -ne 'turbo2' -or $row.context -ne '32768' -or
        $ref.prompt_sha256 -cne $row.prompt_sha256 -or $ref.squad_id -cne $row.squad_id) {
        throw "Same-fork baseline prompt mismatch for case $($row.case)."
    }
    [pscustomobject]@{
        case = $row.case
        prompt_sha256 = $row.prompt_sha256
        q4_0_answer = $ref.answer
        mixed_answer = $row.answer
        q4_0_contains = $ref.contains
        mixed_contains = $row.contains
        q4_0_exact = $ref.exact
        mixed_exact = $row.exact
    }
}
$paired | Export-Csv -LiteralPath (Join-Path $out 'paired.csv') -NoTypeInformation
$paired | Format-Table case,q4_0_answer,mixed_answer,q4_0_contains,mixed_contains -AutoSize
Write-Host "Verified mode 5, full CUDA offload and $($caseIds.Count) paired prompt hashes. CUDA KV: $($allocation.Groups[1].Value) MiB."
Write-Host "Results: $out"
