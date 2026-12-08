<#
.SYNOPSIS
    GestureOps one-command operational task runner (Windows / PowerShell).
.DESCRIPTION
    Wraps the most common MLOps workflows so you do not have to remember
    long python -m ... invocations.

    Examples:
        .\tasks.ps1 test
        .\tasks.ps1 data
        .\tasks.ps1 train
        .\tasks.ps1 pipeline
        .\tasks.ps1 serve
        .\tasks.ps1 mlflow
        .\tasks.ps1 docker
        .\tasks.ps1 status
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet("help", "install", "import", "data", "train", "pipeline", "serve", "mlflow", "docker", "test", "status")]
    [string]$Task = "help"
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
Set-Location $root

function Write-Step([string]$Message) {
    Write-Host ""
    Write-Host "==> $Message" -ForegroundColor Cyan
}

switch ($Task) {
    "install" {
        Write-Step "Installing Python dependencies"
        python -m pip install -r requirements.txt
    }

    "import" {
        Write-Step "Importing HaGRID bootstrap dataset into data/raw"
        python -m src.data.import_hagrid
    }

    "data" {
        Write-Step "Validating raw data"
        python -m src.data.validate
        Write-Step "Preprocessing and session-aware splitting"
        python -m src.data.preprocess
    }

    "train" {
        Write-Step "Training EXP-001..EXP-004 with MLflow tracking"
        python -m src.models.train --all-experiments
    }

    "pipeline" {
        Write-Step "Running the reproducible DVC pipeline (validate -> preprocess -> train)"
        python -m dvc repro
        Write-Step "Pushing DVC-tracked data to the local remote"
        python -m dvc push
    }

    "serve" {
        Write-Step "Starting FastAPI Studio on http://127.0.0.1:8000"
        python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
    }

    "mlflow" {
        Write-Step "Starting MLflow UI on http://127.0.0.1:5000"
        python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
    }

    "docker" {
        Write-Step "Building and starting the Docker Compose stack"
        docker compose up --build
    }

    "test" {
        Write-Step "Running the full pytest suite"
        python -m pytest -v
    }

    "status" {
        Write-Step "Checking local GestureOps services"
        foreach ($url in @("http://127.0.0.1:8000/health", "http://127.0.0.1:5000/health")) {
            try {
                $response = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 5
                Write-Host ("  {0} -> {1}" -f $url, $response.StatusCode) -ForegroundColor Green
            }
            catch {
                Write-Host ("  {0} -> offline" -f $url) -ForegroundColor Yellow
            }
        }
    }

    default {
        Write-Host @"
GestureOps task runner

Usage: .\tasks.ps1 <task>

  install    pip install -r requirements.txt
  import     Import the HaGRID bootstrap landmark dataset
  data       validate raw CSVs, then preprocess + session-aware split
  train      Train EXP-001..EXP-004 with MLflow tracking
  pipeline   Reproducible DVC pipeline (validate -> preprocess -> train) + dvc push
  serve      Start the FastAPI Studio/inference server on :8000
  mlflow     Start the MLflow tracking UI on :5000
  docker     docker compose up --build
  test       Run the full pytest suite
  status     Probe the local API and MLflow services
"@
    }
}
