# TEST, una sola vez (2026-11-25). Modelos ya elegidos en validacion; aqui no se ajusta nada.
#   1) Test comun (372 fotogramas protegidos del manifiesto, label_source datos_v2 + etiquetas):
#      las 18 corridas de semillas (r50coco/r50in + aug; r18 + aug en 4 condiciones; semillas 0,1,2)
#      + las 6 corridas YOLO de Jorge (historica/aleatoria/c10 x AUG_ON/OFF), con el MISMO script y
#      las MISMAS etiquetas (las de Manuela). YOLO clase 4 = SDZI original (Jorge, 2026-11-25): se descarta;
#      la comparacion con YOLO es solo vehiculo + edificio (columna veh+bld).
#   1b) El mismo test 372 con las etiquetas ORIGINALES de 5 clases con las que Jorge entreno y evaluo
#      (..\datos_test372_etiquetas_jorge, recuperadas por label_sha256): vehiculo y edificio.
#   2) Test de Lau (44 fotogramas LAURA_ONLY) en sus tres versiones (HUD, sin HUD, sin ruido): solo
#      Panoptic FCN (YOLO no tiene predicciones ahi).
# Correr desde la raiz del repo:
#     powershell -ExecutionPolicy Bypass -File scripts\cola_test372.ps1
$ErrorActionPreference = "Continue"
$Py = ".venv\Scripts\python.exe"
Start-Transcript -Path "..\logs_cola_test372.txt" -Append | Out-Null
function Step($name, $args_) {
    for ($try = 1; $try -le 2; $try++) {
        Write-Host "=== $name (intento $try)  $(Get-Date)"
        & $Py @args_
        if ($LASTEXITCODE -eq 0) { Write-Host "OK: $name"; return $true }
        Write-Host "FALLO: $name exit=$LASTEXITCODE"; Start-Sleep -Seconds 20
    }
    return $false
}
$Plan = @()
foreach ($enc in @("resnet50_coco", "resnet50_imagenet")) {
    $tag = if ($enc -eq "resnet50_coco") { "r50coco_aug_hud" } else { "r50in_aug_hud" }
    $Plan += @{ Cfg = $tag; Cond = "nuevo_lau_hud"; Dir = "$($enc)_aug" }
}
foreach ($c in @(@("nuevo_sin_lau", "sinlau"), @("nuevo_lau_hud", "hud"), @("nuevo_lau_sinhud", "sinhud"), @("nuevo_lau_sinruido", "sinruido"))) {
    $Plan += @{ Cfg = "r18aug_$($c[1])"; Cond = $c[0]; Dir = "focal576_cos_rc_aug" }
}
$CkArgs = @()
foreach ($p in $Plan) {
    foreach ($seed in @(0, 1, 2)) {
        $Ck = if ($seed -eq 0) { "..\checkpoints_$($p.Cond)\$($p.Dir)" } else { "..\checkpoints_$($p.Cond)\$($p.Dir)_s$seed" }
        if (Test-Path "$Ck\epoch_150.pt") { $CkArgs += @("--checkpoint", "$($p.Cfg)@s$seed=$Ck\epoch_150.pt") } else { Write-Host "Falta: $Ck" }
    }
}
$Yolo = @()
foreach ($t in @("AUG_ON", "AUG_OFF")) { foreach ($pol in @("historica", "aleatoria", "c10")) {
    $Yolo += @("--predictions", "yolo_$($pol)_$t=..\resultados_test372\yolo_txt\$($pol)_$t") } }
$Res = "..\resultados_test372"
$null = Step "Test comun 372" (@("scripts\eval_detection.py", "--data", "..\datos_nuevo_lau_hud", "--split", "test",
    "--label-source", "datos_v2,etiquetas", "--pred-class-map", "4:-1", "--device", "cuda", "--bootstrap", "1000",
    "--out", "$Res\test_comun_372") + $CkArgs + $Yolo)
$null = Step "Test 372 etiquetas originales (Jorge)" (@("scripts\eval_detection.py", "--data", "..\datos_test372_etiquetas_jorge",
    "--split", "test", "--classes", "vehicle", "building", "--device", "cuda", "--bootstrap", "1000",
    "--out", "$Res\test_372_etiquetas_jorge") + $CkArgs + $Yolo)
foreach ($v in @(@("nuevo_lau_hud", "lau_con_hud"), @("nuevo_lau_sinhud", "lau_sin_hud"), @("nuevo_lau_sinruido", "lau_sin_ruido"))) {
    $null = Step "Test Lau $($v[1])" (@("scripts\eval_detection.py", "--data", "..\datos_$($v[0])", "--split", "test",
        "--label-source", $v[1], "--device", "cuda", "--bootstrap", "1000", "--out", "$Res\test_$($v[1])") + $CkArgs)
}
Write-Host "`n=== TABLA TEST (media +- desviacion entre semillas; YOLO = 1 corrida) ==="
& $Py scripts\summarize_seeds.py $Res | Tee-Object -FilePath "$Res\tabla_test.txt"
Write-Host "=== FIN  $(Get-Date)"
Stop-Transcript | Out-Null
