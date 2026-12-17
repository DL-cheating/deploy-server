# One-time setup for both Windows webcam tests.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$venv = Join-Path $PSScriptRoot '.venv'
$python = Join-Path $venv 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    if (-not $launcher) {
        throw 'Install Python 3.13 with the Windows Python launcher, then rerun setup.ps1.'
    }
    & $launcher.Source -3.13 -m venv $venv
    if ($LASTEXITCODE -ne 0) {
        throw 'Could not create the virtual environment. Check that Python 3.13 is installed.'
    }
}

Write-Host 'Installing webcam packages...'
& $python -m pip install opencv-python==4.12.0.88 onnxruntime==1.32.0 scipy==1.18.1 scikit-learn==1.10.0 Pillow
if ($LASTEXITCODE -ne 0) {
    throw 'Webcam package installation failed.'
}
& $python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
if ($LASTEXITCODE -ne 0) {
    throw 'PyTorch and TorchVision installation failed.'
}
& $python -m pip check
if ($LASTEXITCODE -ne 0) {
    throw 'The virtual environment has incompatible packages.'
}

Add-Type -AssemblyName System.IO.Compression.FileSystem
$modelDirectory = Join-Path $env:LOCALAPPDATA 'sy-DL\research-models'
New-Item -ItemType Directory -Force -Path $modelDirectory | Out-Null

# Hashes identify the official detector weights used by the webcam evaluation.
$models = @(
    @{
        Package = 'buffalo_l.zip'
        Entry = 'det_10g.onnx'
        File = 'scrfd_10g.onnx'
        Hash = '5838F7FE053675B1C7A08B633DF49E7AF5495CEE0493C7DCF6697200B85B5B91'
    },
    @{
        Package = 'buffalo_m.zip'
        Entry = 'det_2.5g.onnx'
        File = 'scrfd_2.5g.onnx'
        Hash = '041F73F47371333D1D17A6FEE6C8AB4E6AECABEFE398FF32CCA4E2D5EAEE0AF9'
    }
)

foreach ($model in $models) {
    $destination = Join-Path $modelDirectory $model.File
    if ((Test-Path -LiteralPath $destination -PathType Leaf) -and
        (Get-FileHash -LiteralPath $destination -Algorithm SHA256).Hash -eq $model.Hash) {
        Write-Host "Using installed $($model.File)."
        continue
    }

    $downloadId = [guid]::NewGuid().ToString('N')
    $archivePath = Join-Path $modelDirectory ".setup-$downloadId.zip"
    $detectorPath = Join-Path $modelDirectory ".setup-$downloadId.onnx"
    try {
        Write-Host "Downloading $($model.File) from InsightFace ($($model.Package))..."
        $url = "https://github.com/deepinsight/insightface/releases/download/v0.7/$($model.Package)"
        Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $archivePath

        $archive = [System.IO.Compression.ZipFile]::OpenRead($archivePath)
        try {
            $entries = @($archive.Entries | Where-Object { $_.Name -eq $model.Entry })
            if ($entries.Count -ne 1) {
                throw "Expected one $($model.Entry) in $($model.Package)."
            }
            [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entries[0], $detectorPath)
        }
        finally {
            $archive.Dispose()
        }

        if ((Get-FileHash -LiteralPath $detectorPath -Algorithm SHA256).Hash -ne $model.Hash) {
            throw "The downloaded $($model.File) failed SHA256 verification."
        }
        Move-Item -LiteralPath $detectorPath -Destination $destination -Force
    }
    finally {
        foreach ($tempFile in @($archivePath, $detectorPath)) {
            if (Test-Path -LiteralPath $tempFile -PathType Leaf) {
                Remove-Item -LiteralPath $tempFile
            }
        }
    }
}

Write-Host 'Setup complete. Run either command from the project folder.'
Write-Host '.\.venv\Scripts\python.exe -X utf8 .\webcam\test.py'
Write-Host '.\.venv\Scripts\python.exe -X utf8 .\webcam\test_writing_efficientnet.py'
