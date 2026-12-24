[CmdletBinding()]
param([switch]$CheckOnly)

$ErrorActionPreference = 'Stop'
$AppRoot = $PSScriptRoot
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$LocalTemp = Join-Path $AppRoot '.temp'

function Test-Python {
    param([string]$Executable, [string[]]$PrefixArgs = @(), [switch]$Dependencies)
    $SavedPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $Code = 'import sys; sys.exit(0 if sys.version_info[:2] in ((3,12),(3,13)) and sys.maxsize > 2**32 else 1)'
        if ($Dependencies) {
            $Code = @'
import os, sys
from PySide6 import QtWidgets
import numpy, PIL, cv2, onnxruntime
supported = sys.version_info[:2] in ((3,12),(3,13)) and sys.maxsize > 2**32
yunet = hasattr(cv2, 'FaceDetectorYN_create') and os.path.isfile(os.path.join(sys.argv[1], 'models', 'face_detector.onnx'))
haar = hasattr(cv2, 'CascadeClassifier') and hasattr(cv2, 'data') and os.path.isfile(os.path.join(getattr(getattr(cv2, 'data', None), 'haarcascades', ''), 'haarcascade_frontalface_default.xml'))
sys.exit(0 if supported and (yunet or haar) else 1)
'@
        }
        & $Executable @PrefixArgs -c $Code $AppRoot 2>$null | Out-Null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    } finally {
        $ErrorActionPreference = $SavedPreference
    }
}

try {
    Set-Location -LiteralPath $AppRoot
    if (-not (Test-Path -LiteralPath (Join-Path $AppRoot 'portraitlab\app.py'))) {
        throw 'Application files are missing. Extract the complete PortraitLab folder and try again.'
    }

    $AppPython = $null
    $VenvPython = Join-Path $AppRoot '.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $VenvPython -PathType Leaf) {
        if (Test-Python -Executable $VenvPython -Dependencies) {
            $AppPython = $VenvPython
        }
    }
    $RuntimeFile = Join-Path $AppRoot '.runtime.json'
    if (-not $AppPython -and (Test-Path -LiteralPath $RuntimeFile)) {
        try {
            $RuntimeConfig = Get-Content -LiteralPath $RuntimeFile -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($RuntimeConfig.python -and (Test-Path -LiteralPath $RuntimeConfig.python -PathType Leaf)) {
                if (Test-Python -Executable $RuntimeConfig.python -Dependencies) {
                    $AppPython = [string]$RuntimeConfig.python
                }
            }
        } catch {
            Write-Host 'The saved local runtime is unavailable; checking the app environment.'
        }
    }

    if ($CheckOnly) {
        if (-not $AppPython) {
            throw 'No ready app runtime. Run start.bat to create the local environment.'
        }
        Write-Host ('Runtime OK: ' + $AppPython)
        exit 0
    }

    New-Item -ItemType Directory -Path $LocalTemp -Force | Out-Null
    $env:TEMP = $LocalTemp
    $env:TMP = $LocalTemp

    if (-not $AppPython) {
        if (-not (Test-Path -LiteralPath $VenvPython -PathType Leaf)) {
            $Candidates = @()
            $BundledPython = Join-Path $env:USERPROFILE '.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe'
            if (Test-Path -LiteralPath $BundledPython -PathType Leaf) {
                $Candidates += [pscustomobject]@{ Exe = $BundledPython; PrefixArgs = @() }
            }
            $PythonLauncher = Get-Command py.exe -ErrorAction SilentlyContinue
            if ($PythonLauncher) {
                $Candidates += [pscustomobject]@{ Exe = $PythonLauncher.Source; PrefixArgs = @('-3.12') }
                $Candidates += [pscustomobject]@{ Exe = $PythonLauncher.Source; PrefixArgs = @('-3.13') }
            }
            foreach ($Name in @('python.exe', 'python3.exe')) {
                $Command = Get-Command $Name -ErrorAction SilentlyContinue
                if ($Command) {
                    $Candidates += [pscustomobject]@{ Exe = $Command.Source; PrefixArgs = @() }
                }
            }
            $SeedPython = $null
            foreach ($Candidate in $Candidates) {
                if (Test-Python -Executable $Candidate.Exe -PrefixArgs $Candidate.PrefixArgs) {
                    $SeedPython = $Candidate
                    break
                }
            }
            if (-not $SeedPython) {
                throw '64-bit Python 3.12 or 3.13 was not found. Install Python 3.12 from https://www.python.org/downloads/windows/ and run start.bat again.'
            }
            Write-Host 'Preparing a private Python environment inside PortraitLab...'
            $SeedArgs = @($SeedPython.PrefixArgs)
            & $SeedPython.Exe @SeedArgs -m venv (Join-Path $AppRoot '.venv')
            if ($LASTEXITCODE -ne 0) { throw 'Could not create .venv. Check that the app folder is writable.' }
        }
        if (-not (Test-Python -Executable $VenvPython)) {
            throw 'The .venv environment is incompatible. Rename .venv to .venv-old, then run start.bat again.'
        }
        Write-Host 'Installing the app packages locally. The first setup requires internet access...'
        & $VenvPython -m pip install --disable-pip-version-check -r (Join-Path $AppRoot 'requirements.txt')
        if ($LASTEXITCODE -ne 0) {
            throw 'Package installation failed. Check your internet connection and the message above, then run start.bat again.'
        }
        if (-not (Test-Python -Executable $VenvPython -Dependencies)) {
            & $VenvPython -c 'from PySide6 import QtWidgets; import numpy, PIL, cv2, onnxruntime; print(cv2.__version__)'
            throw 'Some app packages could not load. Read the package error above or contact the person who set up PortraitLab.'
        }
        $AppPython = $VenvPython
    }

    $RequiredModels = @('retouch_generator.onnx', 'skin_retouch_mask.onnx', 'face_detector.onnx', 'hair_face_parser.onnx', 'hair_matte_modnet.onnx', 'hair_inpaint_lama.onnx', 'hair_matte_birefnet_portrait.onnx', 'hair_matte_vitmatte.onnx')
    $MissingModels = @($RequiredModels | Where-Object {
        -not (Test-Path -LiteralPath (Join-Path $AppRoot ('models\' + $_)) -PathType Leaf)
    })
    if ($MissingModels.Count -gt 0) {
        $DownloadScript = Join-Path $AppRoot 'download_models.py'
        $ModelReady = $false
        $DownloadLog = $null
        if (Test-Path -LiteralPath $DownloadScript -PathType Leaf) {
            Write-Host ('Missing AI models: ' + ($MissingModels -join ', '))
            Write-Host 'Preparing the local AI models. This download requires internet access...'
            $DownloadLog = Join-Path $LocalTemp 'model-download-error.log'
            $SavedPreference = $ErrorActionPreference
            $ErrorActionPreference = 'Continue'
            try {
                & $AppPython $DownloadScript 2> $DownloadLog
                $DownloadExitCode = $LASTEXITCODE
                $MissingModels = @($RequiredModels | Where-Object {
                    -not (Test-Path -LiteralPath (Join-Path $AppRoot ('models\' + $_)) -PathType Leaf)
                })
                $ModelReady = ($DownloadExitCode -eq 0) -and ($MissingModels.Count -eq 0)
            } catch {
                $ModelReady = $false
            } finally {
                $ErrorActionPreference = $SavedPreference
            }
        }
        if (-not $ModelReady) {
            Write-Host 'Some AI models are unavailable. Opening with the available tools and fallback processing.' -ForegroundColor Yellow
            Write-Host 'Check your internet connection and run start.bat again to retry.'
            if ($DownloadLog -and (Test-Path -LiteralPath $DownloadLog)) {
                Write-Host ('Download details: ' + $DownloadLog)
            }
        }
    }
    Write-Host 'Opening PortraitLab...'
    & $AppPython -m portraitlab.app
    if ($LASTEXITCODE -ne 0) { throw ('PortraitLab stopped with error code ' + $LASTEXITCODE + '.') }
    exit 0
} catch {
    Write-Host ''
    Write-Host ('PortraitLab: ' + $_.Exception.Message) -ForegroundColor Red
    exit 1
}
