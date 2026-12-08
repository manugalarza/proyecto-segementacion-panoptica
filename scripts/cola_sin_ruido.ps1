# Denoised condition (2026-11-22): Fernanda's denoised Lau frames (FLIR_Sin_Ruido_Splits/03_Sin_Ruido,
# applied on top of the HUD-removed frames) as a third version of the SAME 363 LAURA_ONLY frames.
#   - Split assignment: the team's shared manifest (Jorge), exactly as nuevo_lau_hud / nuevo_lau_sinhud.
#     Fernanda's own candidate split (777/172/167) is NOT used: different assignment, internal test.
#   - Labels: Manuela's corrected 6-class Lau labels (lau_6clases/sin_hud); Fernanda's labels are
#     byte-identical to Lau's originals (class 4 = machinery+SDZI, uncorrected).
#   - Two runs, matching the existing con/sin HUD rows: ResNet-18 base and ResNet-18 + augmentation.
#   - Evaluation: the new models on the 4 validation sets, and every older model on the new one.
# PART 2, seeds (after part 1): seeds 1 and 2 (seed 0 already exists) for
#   (a) ResNet-50 COCO + aug and ResNet-50 ImageNet + aug on nuevo_lau_hud (choice of the final model),
#   (b) ResNet-18 + aug in the four data conditions (sin Lau, Lau con HUD, Lau sin HUD, Lau sin ruido).
#   Every seed run is evaluated on the four validation sets; summarize_seeds.py prints mean +- sd.
# Stopping is safe: finished runs are kept and an interrupted training resumes from its last saved epoch.
# Run from the repo root:
#     powershell -ExecutionPolicy Bypass -File scripts\cola_sin_ruido.ps1
$ErrorActionPreference = "Continue"
$Py = ".venv\Scripts\python.exe"
$M = "..\FLIR_Split_Unico_Equipo_20261116"
Start-Transcript -Path "..\logs_cola_sin_ruido.txt" -Append | Out-Null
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

$N = "nuevo_lau_sinruido"; $D = "..\datos_$N"
if (-not (Test-Path "$D\dataset.yaml")) {
    if (Test-Path $D) { Remove-Item -Recurse -Force $D }
    $ok = Step "Construir $N" @("scripts\build_from_shared_manifest.py", "--manuela-csv", "$M\APLICAR_MANUELA_PANOPTICO.csv",
        "--source-dataset", "..\datos_hist_s1_0", "--lau-csv", "$M\APLICAR_LAURA_HUD_Y_SIN_HUD.csv",
        "--lau-images", "..\FLIR_Sin_Ruido_Splits\03_Sin_Ruido\images", "--lau-labels", "..\lau_6clases\sin_hud\labels",
        "--lau-tag", "lau_sin_ruido", "--out", $D)
    if (-not $ok) { Stop-Transcript | Out-Null; exit 1 }
} else { Write-Host "Dataset ya existe: $D" }

$SamSem = "..\sam_$($N)_semantic_train"; $SamInst = "..\sam_$($N)_instances_train"
if (-not (Test-Path $SamInst)) {
    $ok = Step "SAM $N" @("scripts\sam_from_boxes.py", "--images", "$D\train\images", "--labels", "train=$D\train\labels",
        "--out", "..\sam_$($N)_panels", "--save-masks", $SamSem, "--save-instances", $SamInst, "--no-panels", "--model", "sam_b.pt", "--device", "0")
    if (-not $ok) { Stop-Transcript | Out-Null; exit 1 }
}

$Common = @("--encoder", "resnet18", "--epochs", "150", "--batch-size", "8", "--seed", "0", "--device", "cuda",
    "--lr", "0.0003", "--heatmap-loss", "focal", "--image-size", "576", "1024", "--lr-schedule", "cosine", "--rel-coords",
    "--data", $D, "--masks", $SamSem, "--instances", $SamInst)
foreach ($v in @(@{Run = "focal576_cos_rc"; X = @()}, @{Run = "focal576_cos_rc_aug"; X = @("--augment")})) {
    $Ck = "..\checkpoints_$N\$($v.Run)"
    if (-not (Test-Path "$Ck\epoch_150.pt")) {
        $null = Step "Entrenar $N $($v.Run)" (@("scripts\train_gt_variant.py", "--out", $Ck) + $Common + $v.X)
    } else { Write-Host "Ya entrenado: $Ck" }
}

# Evaluation: per configuration (base / aug), all four training conditions on all four validation sets.
$Res = "..\resultados_sin_ruido"
foreach ($Run in @("focal576_cos_rc", "focal576_cos_rc_aug")) {
    $CkArgs = @()
    foreach ($t in @("nuevo_sin_lau", "nuevo_lau_hud", "nuevo_lau_sinhud", "nuevo_lau_sinruido")) {
        $P = "..\checkpoints_$t\$Run\epoch_150.pt"
        if (Test-Path $P) { $CkArgs += @("--checkpoint", "$t=$P") } else { Write-Host "Falta: $P" }
    }
    foreach ($v in @("nuevo_sin_lau", "nuevo_lau_hud", "nuevo_lau_sinhud", "nuevo_lau_sinruido")) {
        $null = Step "Eval val de $v ($Run)" (@("scripts\eval_detection.py", "--data", "..\datos_$v", "--split", "val",
            "--device", "cuda", "--bootstrap", "1000", "--out", "$Res\val_$($v)_$Run") + $CkArgs)
    }
}
Write-Host "`n=== TABLA PARA PEGAR EN EL CHAT ==="
& $Py scripts\summarize_detection.py $Res | Tee-Object -FilePath "$Res\tabla.txt"
# ================= PART 2: seeds =================
$Vals = @("nuevo_sin_lau", "nuevo_lau_hud", "nuevo_lau_sinhud", "nuevo_lau_sinruido")
$Base = @("--epochs", "150", "--device", "cuda", "--lr", "0.0003", "--heatmap-loss", "focal",
    "--image-size", "576", "1024", "--lr-schedule", "cosine", "--rel-coords", "--augment", "--batch-size", "8")
$Plan = @()   # each entry: config name, training condition, encoder, checkpoint folder per seed
foreach ($enc in @("resnet50_coco", "resnet50_imagenet")) {
    $tag = if ($enc -eq "resnet50_coco") { "r50coco_aug_hud" } else { "r50in_aug_hud" }
    $Plan += @{ Cfg = $tag; Cond = "nuevo_lau_hud"; Enc = $enc; Dir = "$($enc)_aug" }
}
foreach ($c in @(@("nuevo_sin_lau", "sinlau"), @("nuevo_lau_hud", "hud"), @("nuevo_lau_sinhud", "sinhud"), @("nuevo_lau_sinruido", "sinruido"))) {
    $Plan += @{ Cfg = "r18aug_$($c[1])"; Cond = $c[0]; Enc = "resnet18"; Dir = "focal576_cos_rc_aug" }
}
foreach ($p in $Plan) {
    foreach ($seed in @(1, 2)) {
        $Ck = "..\checkpoints_$($p.Cond)\$($p.Dir)_s$seed"
        if (Test-Path "$Ck\epoch_150.pt") { Write-Host "Ya entrenado: $Ck"; continue }
        $null = Step "Entrenar $($p.Cfg) semilla $seed" (@("scripts\train_gt_variant.py", "--encoder", $p.Enc, "--seed", "$seed",
            "--data", "..\datos_$($p.Cond)", "--masks", "..\sam_$($p.Cond)_semantic_train",
            "--instances", "..\sam_$($p.Cond)_instances_train", "--out", $Ck) + $Base)
    }
}
$CkArgs = @()
foreach ($p in $Plan) {
    foreach ($seed in @(0, 1, 2)) {
        $Ck = if ($seed -eq 0) { "..\checkpoints_$($p.Cond)\$($p.Dir)" } else { "..\checkpoints_$($p.Cond)\$($p.Dir)_s$seed" }
        if (Test-Path "$Ck\epoch_150.pt") { $CkArgs += @("--checkpoint", "$($p.Cfg)@s$seed=$Ck\epoch_150.pt") } else { Write-Host "Falta: $Ck" }
    }
}
$ResS = "..\resultados_semillas"
foreach ($v in $Vals) {
    $null = Step "Eval semillas en val de $v" (@("scripts\eval_detection.py", "--data", "..\datos_$v", "--split", "val",
        "--device", "cuda", "--bootstrap", "1000", "--out", "$ResS\val_$v") + $CkArgs)
}
Write-Host "`n=== TABLA DE SEMILLAS (media +- desviacion) ==="
& $Py scripts\summarize_seeds.py $ResS | Tee-Object -FilePath "$ResS\tabla_semillas.txt"
Write-Host "=== FIN  $(Get-Date)"
Stop-Transcript | Out-Null
