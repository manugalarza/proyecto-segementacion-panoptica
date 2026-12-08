# Overnight queue (2026-11-16): same final configuration for every condition.
#   1. Jorge's split S1-0, scenario A, WITH data augmentation (fine-tuning variant).
#      Reuses datos_hist_s1_0 and its SAM masks; only training + validation eval.
#   2. Same as 1 without augmentation, encoder at the full learning rate (--encoder-lr-mult 1.0
#      instead of the default 0.1): full fine-tuning of the ImageNet backbone.
#   3. Own split of datos_v2 (no Jorge split), final configuration (focal, 576x1024,
#      cosine LR, relative coords, 150 epochs). SAM masks + training + eval on val and test.
# Steps whose output exists are skipped; training resumes from the last saved epoch.
# Run from the repo root:
#     powershell -ExecutionPolicy Bypass -File scripts\cola_finetuning_noche.ps1

$ErrorActionPreference = "Continue"
$Py = ".venv\Scripts\python.exe"
Start-Transcript -Path "..\logs_cola_finetuning_noche.txt" -Append | Out-Null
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

$Common = @("--encoder", "resnet18", "--epochs", "150", "--batch-size", "8", "--seed", "0", "--device", "cuda",
    "--lr", "0.0003", "--heatmap-loss", "focal", "--image-size", "576", "1024", "--lr-schedule", "cosine", "--rel-coords")

function EvalRun($Data, $Ck, $Run, $Res, $Splits) {
    if (-not (Test-Path "$Ck\epoch_150.pt")) { Write-Host "Sin epoch_150 en $Ck; no se evalua."; return }
    $CkArgs = @()
    foreach ($e in @(130, 140, 150)) { if (Test-Path "$Ck\epoch_$e.pt") { $CkArgs += @("--checkpoint", "$($Run)_e$e=$Ck\epoch_$e.pt") } }
    foreach ($s in $Splits) {
        $A = if ($s -eq "val") { $CkArgs } else { @("--checkpoint", "$($Run)_e150=$Ck\epoch_150.pt") }
        $null = Step "Eval $s $Run (largest_cc)" (@("scripts\eval_detection.py", "--data", $Data, "--split", $s, "--device", "cuda",
            "--bootstrap", "1000", "--out", "$Res\$($s)_$Run") + $A)
        $null = Step "Eval $s $Run (box-mode full)" (@("scripts\eval_detection.py", "--data", $Data, "--split", $s, "--device", "cuda",
            "--box-mode", "full", "--bootstrap", "1000", "--out", "$Res\$($s)_$($Run)_full") + $A)
    }
}

# ---------- 1. S1-0 scenario A + augmentation ----------
$Data = "..\datos_hist_s1_0"; $Run = "focal576_cos_rc_aug"
$Ck = "..\checkpoints_hist_s1_0\$Run"; $Res = "..\resultados_hist_s1_0"
if (-not (Test-Path "$Ck\epoch_150.pt")) {
    $null = Step "Entrenar S1-0 A + aumento" (@("scripts\train_gt_variant.py", "--data", $Data, "--out", $Ck,
        "--masks", "..\sam_hist_s1_0_semantic_train", "--instances", "..\sam_hist_s1_0_instances_train", "--augment") + $Common)
} else { Write-Host "Ya entrenado: $Ck" }
EvalRun $Data $Ck $Run $Res @("val")   # S1-0 test stays closed until the protocol is agreed with Jorge

# ---------- 2. S1-0 scenario A, encoder at full learning rate ----------
$Run = "focal576_cos_rc_enc1"; $Ck = "..\checkpoints_hist_s1_0\$Run"
if (-not (Test-Path "$Ck\epoch_150.pt")) {
    $null = Step "Entrenar S1-0 A + encoder lr x1" (@("scripts\train_gt_variant.py", "--data", $Data, "--out", $Ck,
        "--masks", "..\sam_hist_s1_0_semantic_train", "--instances", "..\sam_hist_s1_0_instances_train",
        "--encoder-lr-mult", "1.0") + $Common)
} else { Write-Host "Ya entrenado: $Ck" }
EvalRun $Data $Ck $Run $Res @("val")

# ---------- 3. datos_v2 own split, final configuration ----------
$Data = "..\datos_v2"; $Run = "focal576_cos_rc"
$SamSem = "..\sam_v2_final_semantic_train"; $SamInst = "..\sam_v2_final_instances_train"
$Ck = "..\checkpoints_v2_final\$Run"; $Res = "..\resultados_v2_final"
if (-not (Test-Path $SamInst)) {
    $ok = Step "SAM train datos_v2" @("scripts\sam_from_boxes.py", "--images", "$Data\train\images", "--labels", "train=$Data\train\labels",
        "--out", "..\sam_v2_final_panels", "--save-masks", $SamSem, "--save-instances", $SamInst,
        "--no-panels", "--model", "sam_b.pt", "--device", "0")
} else { $ok = $true; Write-Host "SAM datos_v2 ya existe." }
if ($ok) {
    if (-not (Test-Path "$Ck\epoch_150.pt")) {
        $null = Step "Entrenar datos_v2 config final" (@("scripts\train_gt_variant.py", "--data", $Data, "--out", $Ck,
            "--masks", $SamSem, "--instances", $SamInst) + $Common)
    } else { Write-Host "Ya entrenado: $Ck" }
    EvalRun $Data $Ck $Run $Res @("val", "test")   # own split: its test is not Jorge's, it can be evaluated
}

Write-Host "`n=== TABLAS PARA PEGAR EN EL CHAT ==="
Write-Host "--- S1-0 (split de Jorge), validacion ---"
& $Py scripts\summarize_detection.py ..\resultados_hist_s1_0 | Tee-Object -FilePath "..\resultados_hist_s1_0\tabla.txt"
Write-Host "--- datos_v2 (sin split de Jorge), validacion y test ---"
& $Py scripts\summarize_detection.py ..\resultados_v2_final | Tee-Object -FilePath "..\resultados_v2_final\tabla.txt"
Write-Host "=== FIN  $(Get-Date)"
Stop-Transcript | Out-Null
