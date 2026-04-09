# ============================================================
# LLM Code Review Assistant — ZIP Creator
# Double-click this file OR right-click > Run with PowerShell
# ============================================================

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$ZipPath     = Join-Path $ProjectRoot "llm-code-review-assistant-FINAL.zip"

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  LLM Code Review Assistant — Packaging" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Remove old ZIP if exists
if (Test-Path $ZipPath) { Remove-Item $ZipPath -Force }

# Temp staging folder
$TempDir = Join-Path $env:TEMP "llm_code_review_pkg"
if (Test-Path $TempDir) { Remove-Item $TempDir -Recurse -Force }

$Root = Join-Path $TempDir "llm-code-review-assistant"

# Create folder structure
$Folders = @(
    "$Root",
    "$Root\README",
    "$Root\frontend",
    "$Root\backend\api\routes",
    "$Root\backend\api\middleware",
    "$Root\backend\scripts",
    "$Root\backend\configs",
    "$Root\backend\tests",
    "$Root\model\data",
    "$Root\model\training",
    "$Root\model\inference",
    "$Root\model\configs"
)
foreach ($f in $Folders) { New-Item -ItemType Directory -Path $f -Force | Out-Null }

Write-Host "[1/5] Creating folder structure..." -ForegroundColor Yellow

# ─── README folder ─────────────────────────────────────────
Copy-Item "$ProjectRoot\README.md"         "$Root\README\README.md"         -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\.env.example"      "$Root\README\.env.example"      -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\.gitignore"        "$Root\README\.gitignore"        -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\requirements.txt"  "$Root\README\requirements.txt"  -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\setup.py"          "$Root\README\setup.py"          -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\pyproject.toml"    "$Root\README\pyproject.toml"    -ErrorAction SilentlyContinue

Write-Host "[2/5] Copied README & config files" -ForegroundColor Green

# ─── FRONTEND folder ───────────────────────────────────────
Copy-Item "$ProjectRoot\frontend\app.py"   "$Root\frontend\app.py"          -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\Dockerfile"        "$Root\frontend\Dockerfile"       -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\docker-compose.yml" "$Root\frontend\docker-compose.yml" -ErrorAction SilentlyContinue

Write-Host "[3/5] Copied FRONTEND files" -ForegroundColor Green

# ─── BACKEND folder ────────────────────────────────────────
# API routes
Copy-Item "$ProjectRoot\api\main.py"                  "$Root\backend\api\main.py"               -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\api\__init__.py"              "$Root\backend\api\__init__.py"           -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\api\routes\review.py"         "$Root\backend\api\routes\review.py"     -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\api\routes\webhook.py"        "$Root\backend\api\routes\webhook.py"    -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\api\routes\feedback.py"       "$Root\backend\api\routes\feedback.py"   -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\api\routes\health.py"         "$Root\backend\api\routes\health.py"     -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\api\routes\__init__.py"       "$Root\backend\api\routes\__init__.py"   -ErrorAction SilentlyContinue

# Scripts
Copy-Item "$ProjectRoot\scripts\generate_dataset.py"  "$Root\backend\scripts\generate_dataset.py"  -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\scripts\train_model.py"       "$Root\backend\scripts\train_model.py"       -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\scripts\run_evaluation.py"    "$Root\backend\scripts\run_evaluation.py"    -ErrorAction SilentlyContinue

# Tests
Copy-Item "$ProjectRoot\tests\test_data.py"           "$Root\backend\tests\test_data.py"       -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\tests\test_inference.py"      "$Root\backend\tests\test_inference.py"  -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\tests\test_api.py"            "$Root\backend\tests\test_api.py"        -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\tests\__init__.py"            "$Root\backend\tests\__init__.py"        -ErrorAction SilentlyContinue

# Configs (backend copy)
Copy-Item "$ProjectRoot\configs\model_config.yaml"    "$Root\backend\configs\model_config.yaml"    -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\configs\training_config.yaml" "$Root\backend\configs\training_config.yaml" -ErrorAction SilentlyContinue

Write-Host "[4/5] Copied BACKEND files" -ForegroundColor Green

# ─── MODEL folder ──────────────────────────────────────────
# Data layer
Copy-Item "$ProjectRoot\data\schemas.py"              "$Root\model\data\schemas.py"             -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\data\github_collector.py"     "$Root\model\data\github_collector.py"    -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\data\preprocessor.py"         "$Root\model\data\preprocessor.py"        -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\data\dataset_generator.py"    "$Root\model\data\dataset_generator.py"   -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\data\__init__.py"             "$Root\model\data\__init__.py"            -ErrorAction SilentlyContinue

# Training
Copy-Item "$ProjectRoot\training\trainer.py"          "$Root\model\training\trainer.py"         -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\training\evaluate.py"         "$Root\model\training\evaluate.py"        -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\training\prompt_templates.py" "$Root\model\training\prompt_templates.py" -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\training\__init__.py"         "$Root\model\training\__init__.py"        -ErrorAction SilentlyContinue

# Inference
Copy-Item "$ProjectRoot\inference\model_loader.py"    "$Root\model\inference\model_loader.py"   -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\inference\anti_patterns.py"   "$Root\model\inference\anti_patterns.py"  -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\inference\reviewer.py"        "$Root\model\inference\reviewer.py"       -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\inference\__init__.py"        "$Root\model\inference\__init__.py"       -ErrorAction SilentlyContinue

# Model configs
Copy-Item "$ProjectRoot\configs\model_config.yaml"    "$Root\model\configs\model_config.yaml"   -ErrorAction SilentlyContinue
Copy-Item "$ProjectRoot\configs\training_config.yaml" "$Root\model\configs\training_config.yaml" -ErrorAction SilentlyContinue

Write-Host "[5/5] Copied MODEL files" -ForegroundColor Green

# ─── Create ZIP ────────────────────────────────────────────
Write-Host ""
Write-Host "Creating ZIP archive..." -ForegroundColor Yellow

Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory($TempDir, $ZipPath)

# Cleanup temp
Remove-Item $TempDir -Recurse -Force

$ZipSize = [math]::Round((Get-Item $ZipPath).Length / 1KB, 1)

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  ZIP CREATED SUCCESSFULLY!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "  File : $ZipPath" -ForegroundColor White
Write-Host "  Size : $ZipSize KB" -ForegroundColor White
Write-Host ""
Write-Host "  Structure inside ZIP:" -ForegroundColor Yellow
Write-Host "  llm-code-review-assistant/" -ForegroundColor Gray
Write-Host "  ├── README/        (README, .env, requirements)" -ForegroundColor Gray
Write-Host "  ├── frontend/      (Streamlit app, Docker)" -ForegroundColor Gray
Write-Host "  ├── backend/       (FastAPI, routes, tests, scripts)" -ForegroundColor Gray
Write-Host "  └── model/         (data, training, inference, configs)" -ForegroundColor Gray
Write-Host ""
Write-Host "Press any key to exit..."
$null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")
