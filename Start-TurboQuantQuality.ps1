[CmdletBinding()]
param(
    [ValidateRange(0, 47)]
    [int[]]$CaseIds = @(1, 2, 3)
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$release = Join-Path $root 'tools\turboquant-plus\tqp-v0.4.0'
$server = Join-Path $release 'llama-server.exe'
if (-not (Test-Path -LiteralPath $server -PathType Leaf)) {
    throw 'The pinned TurboQuant+ server is missing. Run Start-TurboQuantSmoke.ps1 first.'
}
$python = Join-Path $env:USERPROFILE '.unsloth\studio\unsloth_studio\Scripts\python.exe'
$model = Join-Path $root 'models\Llama-3.2-3B-Instruct-Q4_K_M.gguf'
$dataset = Join-Path $PSScriptRoot 'assets\squad-dev-v1.1.json'
$reference = Join-Path $PSScriptRoot 'results\llama-retrieval-32k-b\retrieval.csv'
$name = 'turboquant-paired-32k-' + (Get-Date -Format 'yyyyMMdd-HHmmssfff')
$out = Join-Path (Join-Path $PSScriptRoot 'results') $name
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'Start-QuietCapacity.ps1') -CheckOnly
if ($LASTEXITCODE -ne 0) { throw 'The RTX startup check did not pass. Rerun when the GPU is quiet.' }

$arguments = @(
    '-B', (Join-Path $PSScriptRoot 'context_study.py'),
    '--server', $server, '--cuda', $release, '--model', $model,
    '--dataset', $dataset, '--out', $out, '--stage', 'retrieval',
    '--template', 'llama3', '--context-limit', '131072',
    '--retrieval-lengths', '32768', '--retrieval-cases', '48',
    '--retrieval-reference', $reference, '--kv-types', 'q4_0', 'turbo3',
    '--allow-missing-process-telemetry', '--retrieval-case-ids'
) + @($CaseIds | ForEach-Object { [string]$_ })
Write-Host "Results: $out"
& $python @arguments
exit $LASTEXITCODE
