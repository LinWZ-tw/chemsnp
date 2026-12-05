# GDSC replication. Safe to stop and rerun: finished embeddings and folds are kept.
# Usage: powershell -ExecutionPolicy Bypass -File run_gdsc.ps1
$conda = "$env:USERPROFILE\miniconda3"
$base  = "$conda\python.exe"                    # CPU steps
$embed = "$conda\envs\bulkformer\python.exe"    # CUDA and transformers 5
$env:V6_DATA = "data/v6_gdsc"
$env:V6_OUT  = "results/v6_gdsc"
$env:PYTHONIOENCODING = "utf-8"
Set-Location $PSScriptRoot
$data = Join-Path $PSScriptRoot "..\..\data\v6_gdsc"

function Invoke-Step([string]$name, [string]$python, [string[]]$arguments) {
    Write-Host "=== $name  $(Get-Date -Format 'HH:mm')"
    & $python -W ignore @arguments
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $name"; exit 1 }
}

try {
    if (-not (Test-Path "$data\cells.csv"))             { Invoke-Step "prepare GDSC data" $base @("07_gdsc.py", "prep") }
    Invoke-Step "smoke test on scrambled data" $base @("07_gdsc.py", "smoke")
    if (-not (Test-Path "$data\cell_snp_lm_fixed.npy")) { Invoke-Step "SNP embeddings of the new lines" $embed @("02_embed.py", "snps") }
    Invoke-Step "GDSC replication" $base @("07_gdsc.py", "run")
    Write-Host "Done: see results\v6_gdsc\new\report.md (primary) and all\report.md (secondary)."
} finally {
    Remove-Item Env:V6_DATA, Env:V6_OUT            # so a later run_all.ps1 in this window uses the PRISM folders
}
