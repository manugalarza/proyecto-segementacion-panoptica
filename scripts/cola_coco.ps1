# COCO-pretrained encoder (2026-11-17). Same data and configuration as the ResNet-18 runs on the
# shared manifest (datos_nuevo_lau_hud), only the encoder changes:
#   resnet50_coco      ResNet-50 + FPN from torchvision Mask R-CNN trained on COCO (detection + masks)
#   resnet50_imagenet  same architecture, ImageNet body and random FPN: the control that separates
#                      "COCO pretraining" from "bigger backbone"
# Batch 8 is tried first; if it fails (out of GPU memory) the run is retried with batch 4.
# Every model (and the ResNet-18 baseline on the same data) is evaluated on the three validation sets.
# Waits for the second run of cola_split_nuevo.ps1 (-Augment) to finish before using the GPU.
# Run from the repo root (it can be launched now in another PowerShell window):
#     powershell -ExecutionPolicy Bypass -File scripts\cola_coco.ps1 [-Augment] [-NoWait]
param([switch]$NoWait, [switch]$Augment)

$ErrorActionPreference = "Continue"
$Py = ".venv\Scripts\python.exe"
Start-Transcript -Path "..\logs_cola_coco.txt" -Append | Out-Null
try { powercfg /change standby-timeout-ac 0 } catch { Write-Host "No se pudo cambiar la suspension." }

function Run($name, $args_) {
    Write-Host "=== $name  $(Get-Date)"
    & $Py @args_
    if ($LASTEXITCODE -eq 0) { Write-Host "OK: $name"; return $true }
    Write-Host "FALLO: $name exit=$LASTEXITCODE"; return $false
}

# 0. Download the pretrained weights now (CPU), so a network problem shows up before waiting.
$null = Run "Descargar pesos COCO e ImageNet (ResNet-50)" @("-c",
    "import sys; sys.path.insert(0, 'src'); from panoptic_mining.models.panoptic_fcn import build_encoder; build_encoder('resnet50_coco'); build_encoder('resnet50_imagenet'); print('pesos listos')")

# 1. Wait for cola_split_nuevo -Augment (its log gets a second '=== FIN').
if (-not $NoWait) {
    $Log = "..\logs_cola_split_nuevo.txt"
    while ((Test-Path $Log) -and ((Select-String -Path $Log -Pattern "=== FIN").Count -lt 2)) {
        Write-Host "Esperando a que termine cola_split_nuevo -Augment...  $(Get-Date)"
        Start-Sleep -Seconds 300
    }
    Start-Sleep -Seconds 60
}

# 2. Training
$D = "..\datos_nuevo_lau_hud"; $SamSem = "..\sam_nuevo_lau_hud_semantic_train"; $SamInst = "..\sam_nuevo_lau_hud_instances_train"
$Common = @("--epochs", "150", "--seed", "0", "--device", "cuda", "--lr", "0.0003", "--heatmap-loss", "focal",
    "--image-size", "576", "1024", "--lr-schedule", "cosine", "--rel-coords", "--data", $D, "--masks", $SamSem, "--instances", $SamInst)
$Suffix = ""
if ($Augment) { $Common += "--augment"; $Suffix = "_aug" }
foreach ($enc in @("resnet50_coco", "resnet50_imagenet")) {
    $Ck = "..\checkpoints_nuevo_lau_hud\$($enc)$Suffix"
    if (Test-Path "$Ck\epoch_150.pt") { Write-Host "Ya entrenado: $Ck"; continue }
    $ok = Run "Entrenar $enc$Suffix (batch 8)" (@("scripts\train_gt_variant.py", "--encoder", $enc, "--out", $Ck, "--batch-size", "8") + $Common)
    if (-not $ok) {
        # out of memory at batch 8: start again with batch 4 (a partial batch-8 run would be resumed otherwise)
        if (Test-Path $Ck) { Rename-Item $Ck "$($Ck)_fallido_b8_$(Get-Date -Format yyyyMMddHHmm)" }
        $null = Run "Entrenar $enc$Suffix (batch 4)" (@("scripts\train_gt_variant.py", "--encoder", $enc, "--out", $Ck, "--batch-size", "4") + $Common)
    }
}

# 3. Validation: COCO, ImageNet-R50 and the ResNet-18 baseline on the same three validation sets
$Res = "..\resultados_coco"
$Models = @(
    @{ N = "r18_imagenet$Suffix"; P = "..\checkpoints_nuevo_lau_hud\focal576_cos_rc$Suffix\epoch_150.pt" },
    @{ N = "r50_imagenet$Suffix"; P = "..\checkpoints_nuevo_lau_hud\resnet50_imagenet$Suffix\epoch_150.pt" },
    @{ N = "r50_coco$Suffix"; P = "..\checkpoints_nuevo_lau_hud\resnet50_coco$Suffix\epoch_150.pt" }
)
$CkArgs = @()
foreach ($m in $Models) { if (Test-Path $m.P) { $CkArgs += @("--checkpoint", "$($m.N)=$($m.P)") } else { Write-Host "Falta: $($m.P)" } }
foreach ($v in @("nuevo_sin_lau", "nuevo_lau_hud", "nuevo_lau_sinhud")) {
    if ($CkArgs.Count -eq 0) { break }
    $null = Run "Eval val de $v (largest_cc)" (@("scripts\eval_detection.py", "--data", "..\datos_$v", "--split", "val",
        "--device", "cuda", "--bootstrap", "1000", "--out", "$Res\val_$($v)$Suffix") + $CkArgs)
}

Write-Host "`n=== TABLA PARA PEGAR EN EL CHAT ==="
& $Py scripts\summarize_detection.py $Res | Tee-Object -FilePath "$Res\tabla$Suffix.txt"
Write-Host "=== FIN  $(Get-Date)"
Stop-Transcript | Out-Null
