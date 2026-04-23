# Review Viewer

Interactive viewer for checking whether the model detected a mineral prospect correctly.

## What it shows

- Original Earth image for the same tile
- Model input tile used during training
- Model output with predictions
- Ground-truth boxes and predicted boxes
- Switchable render modes for the original scene:
  - Natural RGB
  - Color Infrared
  - SWIR Geology
  - SWIR2-SWIR1-Red
  - Single spectral band

## Launch

```powershell
cd E:\Programming\Diplom
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\streamlit.exe run E:\Programming\Diplom\review_viewer.py -- --config E:\Programming\Diplom\configs\kola_review_combined_6scenes_balanced.yaml --split test
```

## Notes

- By default the viewer uses `runs/predict_test/labels` if it exists.
- The viewer reads the original source GeoTIFF scene and cuts out the exact tile window, so the left panel is not the feature PNG but a render from the original raster bands.
- For merged datasets, the source scene is resolved from the tile prefix, for example `kola_review_20240813_36wwa`.
