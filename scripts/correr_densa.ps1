# Dense (pixel / panoptic) evaluation on the hand-made masks of the test subset.
#   powershell -ExecutionPolicy Bypass -File scripts\correr_densa.ps1            -> thesis run (+ curiosity)
#   powershell -ExecutionPolicy Bypass -File scripts\correr_densa.ps1 -SoloCuriosidad
# Run from the repo root. Uses only the frames that already have a mask, so it can be rerun
# as more frames are annotated.
param([switch]$SoloCuriosidad)
$ErrorActionPreference = "Continue"
$Py = ".venv\Scripts\python.exe"
$D = "..\checkpoints_nuevo_lau_hud"
$Y = "..\jorge yolo\Manuela_YOLO11m_6clases_3semillas\runs"

if (-not $SoloCuriosidad) {
    Write-Host "=== TESIS: Panoptic FCN (R50 COCO y R18, 3 semillas) + calidad de SAM sobre cajas reales"
    & $Py scripts\eval_dense.py --dense ..\anotacion_densa_test_s1_0 `
        --checkpoint "r50coco@s0=$D\resnet50_coco_aug\epoch_150.pt" `
        --checkpoint "r50coco@s1=$D\resnet50_coco_aug_s1\epoch_150.pt" `
        --checkpoint "r50coco@s2=$D\resnet50_coco_aug_s2\epoch_150.pt" `
        --checkpoint "r18@s0=$D\focal576_cos_rc_aug\epoch_150.pt" `
        --checkpoint "r18@s1=$D\focal576_cos_rc_aug_s1\epoch_150.pt" `
        --checkpoint "r18@s2=$D\focal576_cos_rc_aug_s2\epoch_150.pt" `
        --sam-gt-boxes ..\datos_nuevo_lau_hud\test\labels `
        --out ..\resultados_densa --device cuda | Tee-Object -FilePath ..\resultados_densa_log.txt
}

Write-Host "=== CURIOSIDAD (no va en la tesis): YOLO+SAM, YOLO cajas e hibrido"
& $Py scripts\eval_dense.py --dense ..\anotacion_densa_test_s1_0 `
    --checkpoint "r50coco@s0=$D\resnet50_coco_aug\epoch_150.pt" `
    --yolo "yolo6@s0=$Y\seed_0\predictions\labels" `
    --yolo "yolo6@s1=$Y\seed_1\predictions\labels" `
    --yolo "yolo6@s2=$Y\seed_2\predictions\labels" `
    --hybrid "r50coco@s0" `
    --out "..\Claude outputs\curiosidad_yolo_sam\resultado_pq" --device cuda | Tee-Object -FilePath "..\Claude outputs\curiosidad_yolo_sam\resultado_pq_log.txt"
Write-Host "=== FIN"
