# Литературно обоснованные псевдоцветы и наборы признаков для Sentinel-2

Этот файл фиксирует не полный перебор всех каналов, а ограниченную библиотеку осмысленных представлений, которые можно сравнивать в дипломе.

## Почему не делаем полный перебор

Полный перебор всех возможных сочетаний каналов и производных признаков для псевдоцвета вычислительно слишком дорог и плохо обосновывается научно. Вместо этого мы используем ограниченный набор кандидатных представлений:

- комбинации, которые прямо встречаются в литературе по `Sentinel-2` для геологии и гидротермальных изменений;
- комбинации, у которых есть понятный физический смысл;
- несколько собственных инженерных вариантов для сравнения с литературными.

## Рекомендуемая библиотека кандидатов

| Набор | Каналы / признаки | Геологический смысл | Статус |
| --- | --- | --- | --- |
| `review_default` | `B4/B2`, `B11/B12`, `PCA(green, rededge1, nir_narrow, swir1)_PC1` | железистые оксиды, OH/глины, обобщённая изменённость | основной |
| `geology_rgb_12_11_2` | `RGB = (B12, B11, B2)` | классический геологический псевдоцвет для литологии и altered zones | основной |
| `dpca_2_8a_11_12` | `PC1/PC2(B2, B8A, B11, B12)` + `B11/B12` | selective/directed PCA для OH-bearing alterations | основной |
| `sabins_like_s2` | `B11/B12`, `B4/B2`, `B8A/B11` | гидротермальные изменения + оксиды железа + mica-related proxy | основной |
| `vegetation_masked_geology` | `B4/B2`, `B11/B12`, `NDVI` | геологический сигнал с учётом маски растительности | дополнительный |
| `linear_candidate` | `ND(nir, red)`, `swir1 - swir2`, `PCA(green, nir, swir1, swir2)_PC1` | собственный инженерный набор для сравнения с литературой | дополнительный |

## Что брать как основной путь в дипломе

Для основной ветки экспериментов лучше использовать три набора:

1. `review_default`
2. `geology_rgb_12_11_2`
3. `dpca_2_8a_11_12`

Этого уже достаточно, чтобы:

- опереться на литературу;
- показать сравнение нескольких признаковых представлений;
- не распыляться на слишком большой перебор.

## Что можно заявить как собственный вклад

Как собственные инженерные варианты разумно подавать:

- `sabins_like_s2`
- `vegetation_masked_geology`
- `linear_candidate`

Такой подход хорошо выглядит в дипломе: есть и литературная база, и собственные предложения, и честное сравнение качества.

## На какие статьи опираемся

### 1. van der Meer et al., 2014

**Potential of ESA's Sentinel-2 for geological applications**

Основная идея: Sentinel-2 пригоден для геологии, band ratios для ferric/ferrous/gossan-related products действительно работают.

### 2. Scientific Reports, 2023

**Towards better delineation of hydrothermal alterations via multi-sensor remote sensing and airborne geophysical data**

Практически полезные выводы:

- `RGB = (12, 11, 2)` подходит для геологической визуализации;
- `11/12` полезен для OH-bearing alteration;
- directed/selective PCA разумно строить по `2, 8A, 11, 12`.

### 3. Geosciences (MDPI), 2025

**Integrated Sentinel-2 and UAV Remote Sensing for Rare-Metal Pegmatite-Greisen Exploration**

Полезные подтверждения:

- `B11/B12` связан с hydroxyl/clay alteration;
- `B8A/B11` может быть полезен как proxy для mica-related alteration.

### 4. Remote Sensing (MDPI), 2024

**Comparative Performance of Sentinel-2 and Landsat-9 Data for Raw Materials' Exploration**

Полезно как современное подтверждение того, что:

- selective PCA на `Sentinel-2` имеет смысл;
- `Sentinel-2` подходит для задач mineral exploration не хуже, а часто лучше Landsat.

## Как это использовать в проекте

Для запуска бенчмарка по этой библиотеке есть готовый YAML:

- [feature_benchmark_sentinel_literature.yaml](/E:/Programming/Diplom/configs/feature_benchmark_sentinel_literature.yaml)

Пример запуска:

```powershell
cd E:\Programming\Diplom
.\.venv\Scripts\python.exe -m mineral_yolo.cli benchmark-feature-sets `
  --config E:\Programming\Diplom\configs\russia_review_combined_21scenes_balanced.yaml `
  --candidates E:\Programming\Diplom\configs\feature_benchmark_sentinel_literature.yaml `
  --output-root E:\Programming\Diplom\outputs\feature_benchmark_sentinel_literature `
  --epochs 1 `
  --split val
```

Для полноформатного эксперимента вместо `epochs 1` лучше ставить полноценное значение из основного конфига.
