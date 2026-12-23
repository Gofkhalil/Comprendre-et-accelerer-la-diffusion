param([switch]$InstallOnly, [switch]$CPU)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$Venv = Join-Path $PSScriptRoot "venv"
$Python = Join-Path $Venv "Scripts\python.exe"

function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Echec (code $LASTEXITCODE) : $Exe $($Arguments -join ' ')"
    }
}

function Test-Python {
    param([string]$Exe, [string[]]$Prefix)
    try {
        & $Exe @Prefix -c "import sys,struct;sys.exit(0 if (3,11)<=sys.version_info[:2]<=(3,13) and struct.calcsize('P')==8 else 1)" 2>$null | Out-Null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

try {
    if (-not (Test-Path -LiteralPath $Python)) {
        Write-Host "[1/4] Creation du venv local..." -ForegroundColor Cyan
        $Base = $null
        $Prefix = @()
        if (Get-Command py.exe -ErrorAction SilentlyContinue) {
            foreach ($Choice in @("-3.12", "-3.11", "-3.13")) {
                if (Test-Python "py.exe" @($Choice)) {
                    $Base = "py.exe"
                    $Prefix = @($Choice)
                    break
                }
            }
        }
        if (-not $Base -and (Get-Command python.exe -ErrorAction SilentlyContinue)) {
            if (Test-Python "python.exe" @()) { $Base = "python.exe" }
        }
        if (-not $Base) {
            throw "Python 64 bits 3.11, 3.12 ou 3.13 requis. Installez Python 3.12 depuis python.org, avec le launcher Python."
        }
        Invoke-Checked $Base ($Prefix + @("-m", "venv", $Venv))
    } else {
        Write-Host "[1/4] Reutilisation du venv de ce projet." -ForegroundColor Green
    }
    if (-not (Test-Python $Python @())) {
        throw "Le venv local est invalide. Renommez le dossier venv puis relancez DEMARRER.bat."
    }
    Write-Host "Python : $Python"

    $Flavor = if ($CPU) { "cpu" } else { "cu128" }
    $Index = "https://download.pytorch.org/whl/$Flavor"
    $Stamp = Join-Path $Venv ".fastdiffusion-ready-$Flavor"
    $Hash = ((Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $PSScriptRoot "requirements.txt")).Hash + (Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $PSScriptRoot "requirements-studio.txt")).Hash + "-torch2.8.0-$Flavor")
    $Probe = if ($CPU) { "import torch,torchvision; assert torch.version.cuda is None" } else { "import torch,torchvision; assert torch.version.cuda == '12.8'" }
    $Ready = $false
    if (Test-Path -LiteralPath $Stamp) {
        if ((Get-Content -LiteralPath $Stamp -Raw).Trim() -eq $Hash) {
            try {
                & $Python -c "$Probe; import fastapi,uvicorn,PIL,numpy,pandas,matplotlib,nbformat,ipywidgets,gradio,ipykernel" 2>$null | Out-Null
                $Ready = $LASTEXITCODE -eq 0
            } catch { $Ready = $false }
        }
    }
    if (-not $Ready) {
        Write-Host "[2/4] Installation des dependances (premiere execution, plusieurs Go possibles)..." -ForegroundColor Cyan
        Invoke-Checked $Python @("-m","pip","install","--upgrade","pip")
        Invoke-Checked $Python @("-m","pip","install","torch==2.8.0+$Flavor","torchvision==0.23.0+$Flavor","--index-url",$Index)
        Invoke-Checked $Python @("-m","pip","install","-r","requirements-studio.txt","-r","requirements.txt","ipykernel")
        Invoke-Checked $Python @("-m","pip","check")
        Invoke-Checked $Python @("-c","$Probe; import fastapi,uvicorn,PIL,numpy,pandas,matplotlib,nbformat,ipywidgets,gradio,ipykernel")
        Set-Content -LiteralPath $Stamp -Value $Hash -Encoding ASCII
    } else {
        Write-Host "[2/4] Dependances deja installees." -ForegroundColor Green
    }

    Write-Host "[3/4] Verification de PyTorch et du GPU..." -ForegroundColor Cyan
    Invoke-Checked $Python @("-c","import torch; print('PyTorch:',torch.__version__); print('CUDA:',torch.cuda.is_available()); print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'); x=torch.ones(1,device='cuda' if torch.cuda.is_available() else 'cpu'); print('Calcul test:',(x+x).item())")
    if (-not $CPU) {
        & $Python -c "import torch,sys;sys.exit(0 if torch.cuda.is_available() else 1)"
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "CUDA indisponible. Verifiez le pilote NVIDIA avec nvidia-smi. Le studio utilisera le CPU."
        }
    }
    if ($InstallOnly) {
        Write-Host "Installation terminee. Choisissez venv\Scripts\python.exe dans VS Code." -ForegroundColor Green
        exit 0
    }
    Write-Host "[4/4] Demarrage de FastDiffusion Studio : http://127.0.0.1:7860" -ForegroundColor Cyan
    Invoke-Checked $Python @("app.py")
} catch {
    Write-Host ("ERREUR : " + $_.Exception.Message) -ForegroundColor Red
    exit 1
}
