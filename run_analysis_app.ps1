param()

$projectRoot = "E:\Programming\Diplom"
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
$script = Join-Path $projectRoot "analysis_app.py"

Set-Location $projectRoot
& $python $script
