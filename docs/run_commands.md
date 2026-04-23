# Run Commands

Project path:

`E:\Programming\Diplom`

## 1. Check environment

```powershell
cd E:\Programming\Diplom
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m mineral_yolo.cli --help
```

## 2. Greenland pilot data

Already connected:

- `data/raw/greenland/sentinel2_stack.tif`
- `data/raw/greenland/deposits.geojson`

The raster comes from Sentinel-2 L2A and contains 6 bands:

- `blue`
- `green`
- `red`
- `nir`
- `swir1`
- `swir2`

## 3. Preprocess Greenland data

```powershell
cd E:\Programming\Diplom
.\.venv\Scripts\python.exe -m mineral_yolo.cli preprocess --config configs/greenland_sentinel2_mvp.yaml
```

## 4. Prepare labels

```powershell
cd E:\Programming\Diplom
.\.venv\Scripts\python.exe -m mineral_yolo.cli labels --config configs/greenland_sentinel2_mvp.yaml
```

Note:

- `data/raw/greenland/deposits.geojson` is currently an empty template.
- Add point or polygon features there before running `labels`.

## 5. Train

```powershell
cd E:\Programming\Diplom
.\.venv\Scripts\python.exe -m mineral_yolo.cli train --config configs/greenland_sentinel2_mvp.yaml
```

## 6. Predict

```powershell
cd E:\Programming\Diplom
.\.venv\Scripts\python.exe -m mineral_yolo.cli predict --config configs/greenland_sentinel2_mvp.yaml
```

## 7. Import another Sentinel-2 SAFE

```powershell
cd E:\Programming\Diplom
.\.venv\Scripts\python.exe -m mineral_yolo.cli import-sentinel2 --safe-dir "E:\path\to\PRODUCT.SAFE" --output "E:\Programming\Diplom\data\raw\greenland\sentinel2_stack_2.tif"
```

## 8. Existing Kola config

If needed, the earlier config is still available:

- `configs/kola_sentinel2_mvp.yaml`
