param(
    [ValidateSet("train", "val", "test")]
    [string]$Split = "test"
)

$projectRoot = "E:\Programming\Diplom"
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"
$config = Join-Path $projectRoot "configs\russia_review_combined_21scenes_ensemble.yaml"
$w1 = Join-Path $projectRoot "outputs\russia_review_combined_21scenes_balanced\runs\train\weights\best.pt"
$w2 = Join-Path $projectRoot "outputs\russia_review_combined_18scenes_balanced\runs\train\weights\best.pt"

& $python -m mineral_yolo.cli ensemble-evaluate `
  --config $config `
  --weights $w1 $w2 `
  --split $Split `
  --conf 0.8 `
  --ensemble-iou 0.5 `
  --min-votes 2 `
  --iou-match 0.5
