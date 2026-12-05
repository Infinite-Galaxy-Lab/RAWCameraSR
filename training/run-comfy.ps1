$comfyPython = $env:RAWCAMERA_COMFY_PYTHON
$localConfig = Join-Path $PSScriptRoot '.comfy-python'
if (-not $comfyPython -and (Test-Path -LiteralPath $localConfig -PathType Leaf)) {
    $comfyPython = (Get-Content -LiteralPath $localConfig -Raw).Trim()
}
if (-not $comfyPython -or -not (Test-Path -LiteralPath $comfyPython -PathType Leaf)) {
    throw 'Set RAWCAMERA_COMFY_PYTHON to the path of the ComfyUI Python executable.'
}
& $comfyPython -I -S -B (Join-Path $PSScriptRoot 'comfy_entry.py') @args
exit $LASTEXITCODE
