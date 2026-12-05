# Full v6 re-analysis. Safe to stop and rerun: embeddings and finished training runs are skipped.
# Usage: powershell -ExecutionPolicy Bypass -File run_all.ps1
$conda = "$env:USERPROFILE\miniconda3"
$base  = "$conda\python.exe"                    # rdkit, anndata (CPU steps)
$embed = "$conda\envs\bulkformer\python.exe"    # CUDA and transformers 5
$train = "$conda\envs\crunch\python.exe"        # CUDA, no OpenMP conflict
$data  = Join-Path $PSScriptRoot "..\..\data\v6"
$env:PYTHONIOENCODING = "utf-8"
Set-Location $PSScriptRoot

function Invoke-Step([string]$name, [string]$python, [string[]]$arguments) {
    Write-Host "=== $name  $(Get-Date -Format 'HH:mm')"
    & $python -W ignore @arguments
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $name"; exit 1 }
}

if (-not (Test-Path "$data\mutation_columns.csv"))  { Invoke-Step "prepare data" $base @("01_prepare_data.py") }
if (-not (Test-Path "$data\drug_molformer.npy"))    { Invoke-Step "compound embeddings" $embed @("02_embed.py", "drugs") }
Invoke-Step "tests" $base @("-m", "pytest", "-q", "test_v6.py", "-p", "no:cacheprovider")
Invoke-Step "positive controls" $base @("00_positive_controls.py")
if (-not (Test-Path "$data\cell_snp_lm_fixed.npy")) { Invoke-Step "SNP embeddings" $embed @("02_embed.py", "snps") }
Invoke-Step "baselines" $base @("03_baselines.py")
Invoke-Step "neural training" $train @("04_train.py")
Invoke-Step "report" $base @("05_report.py")
Write-Host "Done: see results\v6\report.md. 06_attribution.py runs only if a neural arm passed the gate."
