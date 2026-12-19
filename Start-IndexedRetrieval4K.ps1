[CmdletBinding()]
param(
    [ValidateSet(32768, 112640)][int]$SourceTokens = 32768,
    [switch]$OnTopic,
    [ValidateSet('keyword', 'bm25')][string]$Ranker = 'keyword',
    [ValidateSet(1, 4, 8, 11)][int]$Case,
    [switch]$HeldOut,
    [switch]$PrecisionCheck,
    [switch]$PromptPair,
    [switch]$MissCheck,
    [switch]$EvidenceOnly,
    [switch]$RankFirst,
    [switch]$SemanticTop,
    [switch]$CacheCompare,
    [switch]$CrossEncoder
)

$ErrorActionPreference = 'Stop'
if ($OnTopic -and $SourceTokens -ne 112640) { throw '-OnTopic requires -SourceTokens 112640.' }
$root = Split-Path -Parent $PSScriptRoot
$studio = Join-Path $env:USERPROFILE '.unsloth\studio\unsloth_studio'
$python = Join-Path $studio 'Scripts\python.exe'
$server = Join-Path $env:USERPROFILE '.unsloth\llama.cpp\build\bin\Release\llama-server.exe'
$results = Join-Path $PSScriptRoot 'results'
$prefix = if ($OnTopic) { 'indexed-retrieval-112640-4k-ontopic-' }
    elseif ($SourceTokens -eq 32768) { 'indexed-retrieval-4k-' }
    else { 'indexed-retrieval-112640-4k-' }
if ($Ranker -ne 'keyword') { $prefix += "$Ranker-" }
if ($HeldOut) { $prefix += 'heldout-' }
if ($PrecisionCheck) { $prefix += 'precision-check-' }
if ($PromptPair) { $prefix += 'prompt-pair-' }
if ($MissCheck) { $prefix += 'miss-check-' }
if ($EvidenceOnly) { $prefix += 'evidence-only-' }
if ($RankFirst) { $prefix += 'rank-first-' }
if ($SemanticTop) { $prefix += 'semantic-top-' }
if ($CacheCompare) { $prefix += 'cache-compare-' }
if ($CrossEncoder) {
    $prefix += 'minilm-'
    $python = Join-Path $root 'kvpress-env\Scripts\python.exe'
}
$out = Join-Path $results ($prefix + (Get-Date -Format 'yyyyMMdd-HHmmssfff'))

& powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'Start-QuietCapacity.ps1') -CheckOnly -MaxIdleUsedMiB 1800
if ($LASTEXITCODE -ne 0) { throw 'RTX startup check failed. Rerun when the GPU is quiet.' }

$arguments = @(
    '-B', (Join-Path $PSScriptRoot 'retrieve_4k.py'), '--server', $server,
    '--cuda', (Join-Path $studio 'Lib\site-packages\torch\lib'),
    '--model', (Join-Path $root 'models\Llama-3.2-3B-Instruct-Q4_K_M.gguf'),
    '--dataset', (Join-Path $PSScriptRoot 'assets\squad-dev-v1.1.json'),
    '--reference', (Join-Path $results 'llama-retrieval-32k-b\retrieval.csv'),
    '--source-tokens', $SourceTokens, '--ranker', $Ranker, '--out', $out
)
if ($OnTopic) { $arguments += '--on-topic' }
if ($HeldOut) { $arguments += '--held-out' }
if ($PrecisionCheck) { $arguments += '--precision-check' }
if ($PromptPair) { $arguments += '--prompt-pair' }
if ($MissCheck) { $arguments += '--miss-check' }
if ($EvidenceOnly) { $arguments += '--evidence-only' }
if ($RankFirst) { $arguments += '--rank-first' }
if ($SemanticTop) { $arguments += '--semantic-top' }
if ($CacheCompare) { $arguments += '--cache-compare' }
if ($CrossEncoder) { $arguments += '--cross-encoder' }
if ($PSBoundParameters.ContainsKey('Case')) { $arguments += @('--case', $Case) }
& $python @arguments
if ($LASTEXITCODE -ne 0) { throw "4K retrieval failed. See $out." }

$rows = Import-Csv -LiteralPath (Join-Path $out 'comparison.csv')
if ($CacheCompare) {
    $rows | Format-Table case,cache_state,contains,exact,index_build_seconds,index_search_seconds,total_seconds
} else {
    $rows | Format-Table case,ranker,prompt_variant,contains,exact,input_tokens,generation_seconds,total_seconds
}
