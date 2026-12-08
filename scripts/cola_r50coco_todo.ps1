# All data/HUD comparisons repeated with the final encoder (ResNet-50 COCO + aug), 3 seeds (2026-11-28).
# The ResNet-18 comparisons are kept as they are; this only adds the same rows for ResNet-50 COCO.
#   Order (most important first): C10 completo sin HUD -> C10 base -> C10 completo sin ruido.
#   C10 completo con HUD already exists (resnet50_coco_aug, _s1, _s2): it is only evaluated.
# ~27 h on the laptop GPU (~3 h 10 min per run on C10 completo, ~2 h 35 min on C10 base).
# Stopping is safe: finished runs are kept and an interrupted training resumes from its last saved epoch.
# Then: every model on the 4 validation sets, and the test (C10 base 372 + the 44 new frames of each version).
# Run from the repo root:
#     powershell -ExecutionPolicy Bypass -File scripts\cola_r50coco_todo.ps1
#     powershell -ExecutionPolicy Bypass -File scripts\cola_r50coco_todo.ps1 -SinTest   (only validation)
param([switch]$SinTest)
$ErrorActionPreference = "Continue"
$Py = ".venv\Scripts\python.exe"
Start-Transcript -Path "..\logs_cola_r50coco_todo.txt" -Append | Out-Null
try { powercfg /change standby-timeout-ac 0 } catch { Write-Host "No se pudo cambiar la suspension." }

function Step($name, $args_) {
    for ($try = 1; $try -le 2; $try++) {
        Write-Host "=== $name (intento $try)  $(Get-Date)"
        & $Py @args_
        if ($LASTEXITCODE -eq 0) { Write-Host "OK: $name"; return $true }
        Write-Host "FALLO: $name exit=$LASTEXITCODE"; Start-Sleep -Seconds 20
    }
    return $false
}

$Base = @("--encoder", "resnet50_coco", "--epochs", "150", "--device", "cuda", "--lr", "0.0003", "--heatmap-loss", "focal",
    "--image-size", "576", "1024", "--lr-schedule", "cosine", "--rel-coords", "--augment", "--batch-size", "8")
# condition (dataset name) and short tag, in training order
$Conds = @(@("nuevo_lau_sinhud", "sinhud"), @("nuevo_sin_lau", "base"), @("nuevo_lau_sinruido", "sinruido"), @("nuevo_lau_hud", "hud"))

# 1. Training (skips anything already at epoch 150)
foreach ($c in $Conds) {
    foreach ($seed in @(0, 1, 2)) {
        $Ck = if ($seed -eq 0) { "..\checkpoints_$($c[0])\resnet50_coco_aug" } else { "..\checkpoints_$($c[0])\resnet50_coco_aug_s$seed" }
        if (Test-Path "$Ck\epoch_150.pt") { Write-Host "Ya entrenado: $Ck"; continue }
        $null = Step "Entrenar R50 COCO $($c[1]) semilla $seed" (@("scripts\train_gt_variant.py", "--seed", "$seed",
            "--data", "..\datos_$($c[0])", "--masks", "..\sam_$($c[0])_semantic_train",
            "--instances", "..\sam_$($c[0])_instances_train", "--out", $Ck) + $Base)
    }
}

# 2. Checkpoint list
$CkArgs = @()
foreach ($c in $Conds) {
    foreach ($seed in @(0, 1, 2)) {
        $Ck = if ($seed -eq 0) { "..\checkpoints_$($c[0])\resnet50_coco_aug" } else { "..\checkpoints_$($c[0])\resnet50_coco_aug_s$seed" }
        if (Test-Path "$Ck\epoch_150.pt") { $CkArgs += @("--checkpoint", "r50coco_$($c[1])@s$seed=$Ck\epoch_150.pt") } else { Write-Host "Falta: $Ck" }
    }
}
$Res = "..\resultados_r50coco_todo"

# 3. Validation: all models on the 4 validation sets
foreach ($v in @("nuevo_sin_lau", "nuevo_lau_hud", "nuevo_lau_sinhud", "nuevo_lau_sinruido")) {
    $null = Step "Eval val de $v" (@("scripts\eval_detection.py", "--data", "..\datos_$v", "--split", "val",
        "--device", "cuda", "--bootstrap", "1000", "--out", "$Res\val_$v") + $CkArgs)
}

# 4. Test (once): C10 base 372 and the 44 new frames in each version
if (-not $SinTest) {
    $null = Step "Test C10 base 372" (@("scripts\eval_detection.py", "--data", "..\datos_nuevo_lau_hud", "--split", "test",
        "--label-source", "datos_v2,etiquetas", "--device", "cuda", "--bootstrap", "1000", "--out", "$Res\test_c10_base_372") + $CkArgs)
    foreach ($v in @(@("nuevo_lau_hud", "lau_con_hud"), @("nuevo_lau_sinhud", "lau_sin_hud"), @("nuevo_lau_sinruido", "lau_sin_ruido"))) {
        $null = Step "Test 44 nuevos $($v[1])" (@("scripts\eval_detection.py", "--data", "..\datos_$($v[0])", "--split", "test",
            "--label-source", $v[1], "--device", "cuda", "--bootstrap", "1000", "--out", "$Res\test_$($v[1])") + $CkArgs)
    }
}

Write-Host "`n=== TABLA (media +- desviacion entre semillas) ==="
& $Py scripts\summarize_seeds.py $Res | Tee-Object -FilePath "$Res\tabla.txt"
Write-Host "=== FIN  $(Get-Date)"
Stop-Transcript | Out-Null
