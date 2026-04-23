param(
    [string]$Config = "E:\Programming\Diplom\configs\kola_review_combined_6scenes_balanced.yaml",
    [ValidateSet("train", "val", "test")]
    [string]$Split = "test"
)

Set-Location "E:\Programming\Diplom"
& "E:\Programming\Diplom\.venv\Scripts\streamlit.exe" run "E:\Programming\Diplom\review_viewer.py" -- --config $Config --split $Split
