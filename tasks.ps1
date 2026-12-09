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
    [ValidateSet("help", "install", "bootstrap", "import", "data", "train", "pipeline", "pull", "push", "serve", "mlflow", "monitor", "docker", "test", "status")]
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
        python -m pip install -r requirements.txt -c constraints.txt
    }

    "import" {
        Write-Step "Importing HaGRID bootstrap dataset into data/raw"
        python -m src.data.import_hagrid
    }

    "bootstrap" {
        Write-Step "Bootstrapping a fresh checkout (HaGRID import -> DVC pipeline)"
        if ($env:GESTUREOPS_DVC_REMOTE) {
            Write-Step "Configuring DVC remote from GESTUREOPS_DVC_REMOTE"
            python -m dvc remote add -d -f local_remote $env:GESTUREOPS_DVC_REMOTE
        }
        python -m src.data.import_hagrid
        python -m dvc repro
        python -m dvc push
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
        if ($env:GESTUREOPS_DVC_REMOTE) {
            Write-Step "Configuring DVC remote from GESTUREOPS_DVC_REMOTE"
            python -m dvc remote add -d -f local_remote $env:GESTUREOPS_DVC_REMOTE
        }
        python -m dvc repro
        Write-Step "Pushing DVC-tracked data and model to the configured remote"
        python -m dvc push
    }

    "pull" {
        Write-Step "Pulling DVC-tracked data and model from the configured remote"
        python -m dvc pull
    }

    "push" {
        Write-Step "Pushing DVC-tracked data and model to the configured remote"
        python -m dvc push
    }

    "monitor" {
        Write-Step "Starting the scheduled drift monitor (auto-retrain enabled)"
        if (-not $env:GESTUREOPS_DRIFT_INTERVAL_SECONDS) { $env:GESTUREOPS_DRIFT_INTERVAL_SECONDS = "60" }
        python -m src.monitoring.scheduler --interval $env:GESTUREOPS_DRIFT_INTERVAL_SECONDS --auto-retrain
    }

    "serve" {
        Write-Step "Starting FastAPI Studio on http://127.0.0.1:8000"
        if (-not $env:GESTUREOPS_DRIFT_INTERVAL_SECONDS) { $env:GESTUREOPS_DRIFT_INTERVAL_SECONDS = "60" }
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

  install    pip install -r requirements.txt -c constraints.txt
  import     Import the HaGRID bootstrap landmark dataset
  bootstrap  Fresh checkout: import -> dvc repro -> dvc push
  data       validate raw CSVs, then preprocess + session-aware split
  train      Train EXP-001..EXP-004 with MLflow tracking
  pipeline   Reproducible DVC pipeline (validate -> preprocess -> train) + dvc push
  pull       Restore DVC-tracked data/model from the remote
  push       Publish DVC-tracked data/model to the remote
  monitor    Run the scheduled drift monitor with auto-retrain
  serve      Start the FastAPI Studio/inference server on :8000
  mlflow     Start the MLflow tracking UI on :5000
  docker     docker compose up --build
  test       Run the full pytest suite
  status     Probe the local API and MLflow services
"@
    }
}
