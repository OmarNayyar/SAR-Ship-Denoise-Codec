param(
    [string]$Python = "python",
    [string]$Device = "cpu"
)

$ErrorActionPreference = "Stop"

& $Python scripts/train_baseline.py --device $Device
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $Python scripts/train_noise2noise.py --device $Device
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $Python scripts/train_merlin_masked.py --device $Device
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "All training scripts completed."
