# Chained queue (2026-11-16): experiments on the team's shared manifest (FLIR_Split_Unico_Equipo_20261116).
#   Datasets (build_from_shared_manifest.py; quarantine excluded, 6 classes, Lau with Manuela's labels):
#     nuevo_sin_lau     panoptic identities only (814 / 221 / 372)
#     nuevo_lau_hud     + LAURA_ONLY frames, original images with HUD
#     nuevo_lau_sinhud  + LAURA_ONLY frames, HUD-removed images (same ids and splits)
#   Same configuration as the S1-0 baseline: focal, 576x1024, cosine, rel coords, 150 epochs, encoder lr x0.1.
#   -Augment adds data augmentation to all three (run name focal576_cos_rc_aug).
#   Every model (epoch 150) is evaluated on the VALIDATION of the three datasets, so all three are compared
#   on the same frames. The test stays closed until the team approves the manifest.
# Waits for cola_finetuning_noche.ps1 to finish (its log ends with "=== FIN") before using the GPU.
# Run from the repo root (it can be launched now in a second PowerShell window):
#     powershell -ExecutionPolicy Bypass -File scripts\cola_split_nuevo.ps1
param([switch]$NoWait, [switch]$Augment)

$ErrorActionPreference = "Continue"
$Py = ".venv\Scripts\python.exe"
$M = "..\FLIR_Split_Unico_Equipo_20261116"
Start-Transcript -Path "..\logs_cola_split_nuevo.txt" -Append | Out-Null
try { powercfg /change standby-timeout-ac 0 } catch { Write-Host "No se pudo cambiar la suspension." }

function Step($name, $args_) {
    for ($try = 1; $try -le 2; $try++) {
        Write-Host "=== $name (intento $try)  $(Get-Date)"
        & $Py @args_
        if ($LASTEXITCODE -eq 0) { Write-Host "OK: $name"; return $true }
        Write-Host "FALLO: $name exit=$LASTEXITCODE"
        Start-Sleep -Seconds 20
    }
    return $false
}

# ---------- 1. Datasets (CPU only, can run while the other queue trains) ----------
$Builds = @(
    @{ Name = "nuevo_sin_lau"; Lau = @() },
    @{ Name = "nuevo_lau_hud"; Lau = @("--lau-csv", "$M\APLICAR_LAURA_HUD_Y_SIN_HUD.csv", "--lau-images", "..\dataset_original\images",
            "--lau-labels", "..\lau_6clases\con_hud\labels", "--lau-tag", "lau_con_hud") },
    @{ Name = "nuevo_lau_sinhud"; Lau = @("--lau-csv", "$M\APLICAR_LAURA_HUD_Y_SIN_HUD.csv", "--lau-images", "..\dataset_sin_hud\dataset_sin_hud\images",
            "--lau-labels", "..\lau_6clases\sin_hud\labels", "--lau-tag", "lau_sin_hud") }
)
foreach ($b in $Builds) {
    $D = "..\datos_$($b.Name)"
    if (Test-Path "$D\dataset.yaml") { Write-Host "Dataset ya existe: $D"; continue }
    if (Test-Path $D) { Remove-Item -Recurse -Force $D }   # partial build
    $ok = Step "Construir $($b.Name)" (@("scripts\build_from_shared_manifest.py", "--manuela-csv", "$M\APLICAR_MANUELA_PANOPTICO.csv",
        "--source-dataset", "..\datos_hist_s1_0", "--out", $D) + $b.Lau)
    if (-not $ok) { Write-Host "No se pudo construir $D; se detiene la cola."; Stop-Transcript | Out-Null; exit 1 }
}

# ---------- 2. Wait for the other queue ----------
if (-not $NoWait) {
    $Log = "..\logs_cola_finetuning_noche.txt"
    while ((Test-Path $Log) -and -not (Select-String -Path $Log -Pattern "=== FIN" -Quiet)) {
        Write-Host "Esperando a que termine cola_finetuning_noche...  $(Get-Date)"
        Start-Sleep -Seconds 300
    }
    Start-Sleep -Seconds 60
}

# ---------- 3. SAM + training ----------
$Common = @("--encoder", "resnet18", "--epochs", "150", "--batch-size", "8", "--seed", "0", "--device", "cuda",
    "--lr", "0.0003", "--heatmap-loss", "focal", "--image-size", "576", "1024", "--lr-schedule", "cosine", "--rel-coords")
$Run = "focal576_cos_rc"
if ($Augment) { $Common += "--augment"; $Run = "focal576_cos_rc_aug" }
foreach ($b in $Builds) {
    $N = $b.Name; $D = "..\datos_$N"; $SamSem = "..\sam_$($N)_semantic_train"; $SamInst = "..\sam_$($N)_instances_train"
    $Ck = "..\checkpoints_$N\$Run"
    if (-not (Test-Path $SamInst)) {
        $ok = Step "SAM $N" @("scripts\sam_from_boxes.py", "--images", "$D\train\images", "--labels", "train=$D\train\labels",
            "--out", "..\sam_$($N)_panels", "--save-masks", $SamSem, "--save-instances", $SamInst, "--no-panels", "--model", "sam_b.pt", "--device", "0")
        if (-not $ok) { continue }
    } else { Write-Host "SAM ya existe: $N" }
    if (-not (Test-Path "$Ck\epoch_150.pt")) {
        $null = Step "Entrenar $N" (@("scripts\train_gt_variant.py", "--data", $D, "--out", $Ck, "--masks", $SamSem, "--instances", $SamInst) + $Common)
    } else { Write-Host "Ya entrenado: $Ck" }
}

# ---------- 4. Validation: every model on the three validation sets ----------
$Res = "..\resultados_split_nuevo"
foreach ($v in $Builds) {
    $CkArgs = @()
    foreach ($b in $Builds) {
        $P = "..\checkpoints_$($b.Name)\$Run\epoch_150.pt"
        if (Test-Path $P) { $CkArgs += @("--checkpoint", "$($b.Name)=$P") }
    }
    if ($CkArgs.Count -eq 0) { continue }
    $null = Step "Eval val de $($v.Name) (largest_cc)" (@("scripts\eval_detection.py", "--data", "..\datos_$($v.Name)", "--split", "val",
        "--device", "cuda", "--bootstrap", "1000", "--out", "$Res\val_$($v.Name)_$Run") + $CkArgs)
    $null = Step "Eval val de $($v.Name) (box-mode full)" (@("scripts\eval_detection.py", "--data", "..\datos_$($v.Name)", "--split", "val",
        "--device", "cuda", "--box-mode", "full", "--bootstrap", "1000", "--out", "$Res\val_$($v.Name)_$($Run)_full") + $CkArgs)
}

Write-Host "`n=== TABLA PARA PEGAR EN EL CHAT ==="
& $Py scripts\summarize_detection.py $Res | Tee-Object -FilePath "$Res\tabla.txt"
Write-Host "=== FIN  $(Get-Date)"
Stop-Transcript | Out-Null
