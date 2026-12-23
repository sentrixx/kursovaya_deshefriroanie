import csv
import json
import shutil
import subprocess
import sys
import venv
from datetime import date
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def prepare():
    modules = ["numpy", "rasterio", "fiona", "shapely", "matplotlib"]
    if all(find_spec(name) for name in modules):
        return
    env = ROOT / ".ndwi-env"
    windows = sys.platform == "win32"
    python = env / ("Scripts/python.exe" if windows else "bin/python")
    if Path(sys.prefix) == env:
        raise SystemExit("Не все библиотеки установлены. Проверьте requirements.txt.")
    if not python.exists():
        print("Подготовка локального окружения Python…", flush=True)
        venv.create(env, with_pip=True)
    if not (env / "installed.txt").exists():
        print("Установка библиотек проекта…", flush=True)
        cmd = [str(python), "-m", "pip", "install", "--only-binary=:all:"]
        if windows and sys.version_info[:2] == (3, 12) and (ROOT / "packages").is_dir():
            cmd += ["--no-index", "--find-links", str(ROOT / "packages")]
        subprocess.run(cmd + ["-r", str(ROOT / "requirements.txt")], check=True)
        (env / "installed.txt").write_text("OK", encoding="utf-8")
    raise SystemExit(subprocess.call([str(python), str(ROOT / "main.py")]))


if __name__ == "__main__":
    prepare()

import fiona
import numpy as np
import rasterio as rio
from matplotlib import colormaps
from matplotlib.figure import Figure
from rasterio.features import rasterize, shapes
from rasterio.warp import transform_geom
from shapely.geometry import MultiPolygon, mapping, shape


# 1. Расчёт индекса воды и порога Оцу

def ndwi(green, nir):
    total = green + nir
    index = np.full(green.shape, np.nan, dtype="float32")
    np.divide(green - nir, total, out=index, where=total > 0)
    return index


def otsu(values):
    counts, edges = np.histogram(values, bins=256)
    centers = (edges[:-1] + edges[1:]) / 2
    best, limit = -1, None
    for i in range(1, len(counts)):
        left, right = counts[:i], counts[i:]
        if not left.sum() or not right.sum():
            continue
        a = np.average(centers[:i], weights=left)
        b = np.average(centers[i:], weights=right)
        score = float(left.sum()) * float(right.sum()) * (a - b)**2
        if score > best:
            best, limit = score, float(edges[i])
    return limit


#чтение снимков и проверка качества
def grid_for(data):
    folders = sorted(p for p in data.glob("*") if p.is_dir() and not p.name.startswith("."))
    if not folders:
        raise ValueError("Нужны папки data/ГГГГ-ММ-ДД со снимками.")
    for p in folders:
        if date.fromisoformat(p.name).isoformat() != p.name:
            raise ValueError(f"Проверьте дату папки {p.name}")
    with rio.open(folders[0] / "b03.tif") as src:
        epsg = src.crs.to_epsg() if src.crs else None
        if not epsg or epsg // 100 not in (326, 327) or not 1 <= epsg % 100 <= 60:
            raise ValueError("Для расчёта площади нужна сетка WGS 84 / UTM в метрах.")
        grid = dict(crs=src.crs, transform=src.transform, width=src.width, height=src.height)
    return folders, grid


def read_scene(folder, grid):
    size = (grid["height"], grid["width"])

    def read(name):
        with rio.open(folder / name) as src:
            scale = rio.Affine.scale(src.width / size[1], src.height / size[0])
            aligned = (src.transform * scale).almost_equals(grid["transform"], 1e-8)
            if src.count != 1 or src.crs != grid["crs"] or not aligned:
                raise ValueError(f"Проверьте привязку и число каналов {src.name}")
            if name == "scl.tif":
                return src.read(1, out_shape=size, masked=True,
                                resampling=rio.enums.Resampling.nearest).filled(0)
            if src.shape != size:
                raise ValueError(f"Не совпадают размеры {src.name}")
            band = src.read(1, masked=True, out_dtype="float32").filled(np.nan)
            if np.any(np.isfinite(band) & ((band < 0) | (band > 1))):
                raise ValueError(f"Нужны подготовленные значения 0–1 в {src.name}")
            return band

    green, nir = read("b03.tif"), read("b08.tif")
    scl = read("scl.tif")
    if not np.isin(scl, range(12)).all():
        raise ValueError(f"Неизвестный класс SCL в {folder.name}")
    nodata = ~np.isfinite(green) | ~np.isfinite(nir) | (scl == 0)
    cloud = np.isin(scl, [8, 9, 10])
    excluded = nodata | cloud | np.isin(scl, [1, 3, 11]) | (green + nir <= 0)
    green[excluded] = nir[excluded] = np.nan
    row = {"date": folder.name, "total_pixels": int(scl.size)}
    for name, mask in [("nodata", nodata), ("cloud", cloud),
                       ("overlap", nodata & cloud), ("excluded", excluded)]:
        row[name + "_pixels"] = int(mask.sum())
        row[name + "_pct"] = 100 * int(mask.sum()) / mask.size
    return green, nir, row


#сохранение растров и выделение отдельных водных участков

def save(path, data, grid, nodata, valid=None):
    if valid is None:
        array = np.where(np.isfinite(data), data, nodata).astype("float32")
    else:
        array = np.where(valid, data, nodata).astype("uint8")
    with rio.open(path, "w", driver="GTiff", count=1, **grid,
                  dtype=array.dtype, nodata=nodata, compress="deflate") as dst:
        dst.write(array, 1)


def contours(water, grid, day, method):
    transform = grid["transform"]
    stream = shapes(water.astype("uint8"), mask=water,
                    connectivity=4, transform=transform)
    polygons = sorted((shape(g) for g, value in stream), key=lambda g: -g.area)
    result = []
    for number, polygon in enumerate(polygons, 1):
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        if polygon.geom_type == "Polygon":
            polygon = MultiPolygon([polygon])
        attrs = dict(date=day, method=method, object_id=number,
                     pixels=round(polygon.area / abs(transform.determinant)),
                     area_ha=polygon.area / 10000, area_km2=polygon.area / 1e6)
        result.append(dict(geometry=mapping(polygon), properties=attrs))
    if sum(f["properties"]["pixels"] for f in result) != int(water.sum()):
        raise ValueError(f"Не сходится площадь полигонов {day} {method}")
    if result:
        restored = rasterize([f["geometry"] for f in result], water.shape, transform=transform)
        if not np.array_equal(restored, water):
            raise ValueError(f"Контуры не совпали с маской {day} {method}")
    return result


#проверка по ручной разметке и построение графиков

def compare(folder, masks, common, grid, dest):
    for name in ("reference.tif", "errors_fixed.tif", "errors_otsu.tif"):
        (dest / name).unlink(missing_ok=True)
    control = folder.parent.parent / "control.geojson"
    manual = folder / "manual.gpkg"
    if not manual.exists() or not control.exists():
        return []

    def burn(path, zones=False):
        with fiona.open(path) as layer:
            pairs = [(transform_geom(layer.crs_wkt, grid["crs"], f.geometry),
                      {"a": 1, "b": 2}[f.properties["name"]] if zones else 1)
                     for f in layer if f.geometry]
        if not pairs:
            return None
        return rasterize(pairs, common.shape, transform=grid["transform"])

    truth, zones = burn(manual), burn(control, True)
    if truth is None or zones is None:
        return []
    inside = (zones > 0) & common
    save(dest.parent / "zones.tif", zones, grid, 0, inside)
    save(dest / "reference.tif", truth, grid, 255, inside)
    rows = []
    for method, water in masks.items():
        code = np.select([water & (truth == 1), water, truth == 1], [1, 2, 3], 0)
        save(dest / f"errors_{method}.tif", code, grid, 255, inside)
        for name, mask in [("a", zones == 1), ("b", zones == 2), ("ab", inside)]:
            tn, tp, fp, fn = map(int, np.bincount(code[mask & common], minlength=4))
            union = tp + fp + fn
            iou = tp / union if union else None
            rows.append(dict(date=folder.name, method=method, zone=name,
                             TP=tp, FP=fp, FN=fn, TN=tn, IoU=iou))
    return rows


def plots(dest, index, masks, limit):
    fig = Figure(figsize=(10, 3.8), layout="constrained")
    axes = fig.subplots(1, 1 + len(masks))
    gray = colormaps["gray_r"].with_extremes(bad="0.6")
    axes[0].imshow(index, cmap=gray, vmin=-1, vmax=1, interpolation="nearest")
    axes[0].set_title("NDWI")
    for ax, method in zip(axes[1:], masks):
        ax.imshow(np.where(np.isfinite(index), masks[method], np.nan),
                  cmap=gray, vmin=0, vmax=1, interpolation="nearest")
        ax.set_title("NDWI > 0" if method == "fixed" else f"NDWI ≥ {limit:.4f} (Оцу)")
    for ax in axes:
        ax.axis("off")
    fig.savefig(dest / "preview.png", dpi=150)
    fig = Figure(figsize=(8, 3.7), layout="constrained")
    ax = fig.subplots()
    ax.hist(index[np.isfinite(index)], bins=256, color="0.65")
    ax.axvline(0, color="black", label="Порог 0")
    if limit is not None:
        ax.axvline(limit, color="black", ls="--", label=f"Оцу {limit:.4f}")
    ax.set(xlabel="NDWI", ylabel="Количество пикселей")
    ax.legend(frameon=False)
    fig.savefig(dest / "histogram.png", dpi=170)


def trends(out, rows):
    for key, title, filename in [("_ha", "Площадь воды, га", "areas.png"),
                                 ("_change_ha", "Изменение к первой дате, га", "changes.png")]:
        fig = Figure(figsize=(8, 3.8), layout="constrained")
        ax = fig.subplots()
        for method, name in [("fixed", "NDWI > 0"), ("otsu", "Оцу")]:
            style = "ko-" if method == "fixed" else "ks--"
            ax.plot([r["date"] for r in rows], [r[method+key] for r in rows], style, label=name)
        ax.set_ylabel(title)
        ax.legend(frameon=False)
        fig.savefig(out / filename, dpi=160)


#запись таблиц и слоя для ГИС

def table(path, rows, columns=None):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns or list(rows[0]), delimiter=";")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: str(v).replace(".", ",") if isinstance(v, float)
                             else v for k, v in row.items()})


def write_results(out, grid, common, rows, objects, checks):
    schema = {"geometry": "MultiPolygon", "properties": {
        "date": "str", "method": "str", "object_id": "int",
        "pixels": "int", "area_ha": "float", "area_km2": "float"}}
    with fiona.open(out / "water.gpkg", "w", driver="GPKG", layer="water",
                    crs_wkt=grid["crs"].to_wkt(), schema=schema) as layer:
        layer.writerecords(objects)
    pixel = abs(grid["transform"].determinant)
    areas = []
    for row in rows:
        row["common_pixels"] = int(common.sum())
        row["common_ha"] = row["common_pixels"] * pixel / 10000
        for method in ("fixed", "otsu"):
            for key in ("pixels", "ha", "km2", "objects"):
                row.setdefault(method + "_" + key, None)
            n, first = (r[method + "_pixels"] for r in (row, rows[0]))
            change = n - first if n is not None and first is not None else None
            delta = change * pixel / 10000 if change is not None else None
            pct = round(100 * change / first, 6) if first and change is not None else None
            row[method + "_change_ha"] = delta
            row[method + "_change_pct"] = pct
            iou = next((c["IoU"] for c in checks if c["date"] == row["date"]
                        and c["method"] == method and c["zone"] == "ab"), None)
            row[method + "_iou"] = iou
            areas.append(dict(date=row["date"], method=method,
                              threshold=0 if method == "fixed" else row["otsu_threshold"],
                              pixels=n, common_ha=row["common_ha"], water_ha=row[method+"_ha"],
                              water_km2=row[method+"_km2"], change_ha=delta, change_pct=pct,
                              IoU=iou))
    table(out / "stats.csv", rows)
    table(out / "areas.csv", areas)
    if checks:
        table(out / "accuracy.csv", checks)
    else:
        (out / "accuracy.csv").unlink(missing_ok=True)
        (out / "zones.tif").unlink(missing_ok=True)
    summary = dict(crs=grid["crs"].to_string(), pixel_m2=pixel, connectivity=4,
                   cloud_scl=[8, 9, 10], excluded_scl=[0, 1, 3, 8, 9, 10, 11],
                   area_scope="common_valid_pixels", percent_scope="full_scene",
                   fixed_threshold=0, baseline=rows[0]["date"], dates=rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False),
                                       encoding="utf-8")


#Порядок выполнения программы

def main(root=ROOT):
    folders, grid = grid_for(root / "data")
    out = root / "results"
    pixel_m2 = abs(grid["transform"].determinant)
    indices, rows, objects, checks = {}, {}, [], []

    # находим пригодную часть каждого снимка.
    for folder in folders:
        green, nir, rows[folder] = read_scene(folder, grid)
        indices[folder] = ndwi(green, nir)
    common = np.logical_and.reduce([np.isfinite(x) for x in indices.values()])
    if not common.any():
        raise ValueError("Нет общих пригодных пикселей.")

    print(f"Общая область: {common.sum()} пикселей, {common.sum()*pixel_m2/10000:.2f} га")
    print("Дата         Метод      Порог    Вода, га    Вода, км²    Контуры")
    # сравниваем одни и те же места
    for folder, index in indices.items():
        dest = out / folder.name
        dest.mkdir(parents=True, exist_ok=True)
        index[~common] = np.nan
        save(dest / "ndwi.tif", index, grid, -9999)
        limit = otsu(index[common])
        row = rows[folder]
        row["otsu_threshold"] = limit
        masks = {"fixed": index > 0}
        if limit is not None:
            masks["otsu"] = index >= limit
        else:
            print(folder.name, "Нет контраста для метода Оцу")
            (dest / "water_otsu.tif").unlink(missing_ok=True)
            (dest / "objects_otsu.csv").unlink(missing_ok=True)
        for method, water in masks.items():
            save(dest / f"water_{method}.tif", water, grid, 255, common)
            parts = contours(water, grid, folder.name, method)
            objects.extend(parts)
            count = int(water.sum())
            area_ha = count * pixel_m2 / 10_000
            row[method + "_pixels"] = count
            row[method + "_ha"] = area_ha
            row[method + "_km2"] = count * pixel_m2 / 1_000_000
            row[method + "_objects"] = len(parts)
            columns = ["object_id", "pixels", "area_ha", "area_km2"]
            details = [{key: part["properties"][key] for key in columns} for part in parts]
            table(dest / f"objects_{method}.csv", details, columns)
            threshold = 0 if method == "fixed" else limit
            print(f"{folder.name}   {method:5}   {threshold:8.5f}   {area_ha:9.2f}"
                  f"   {area_ha / 100:10.4f}   {len(parts):8d}")
        checks.extend(compare(folder, masks, common, grid, dest))
        plots(dest, index, masks, limit)
    write_results(out, grid, common, list(rows.values()), objects, checks)
    trends(out, list(rows.values()))
    project = root / "metadata" / "results.qgz"
    if project.exists() and not (out / "results.qgz").exists():
        shutil.copyfile(project, out / "results.qgz")
    print("Готово. Результаты сохранены в папке results.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, rio.errors.RasterioError, fiona.errors.FionaError) as error:
        raise SystemExit(f"Ошибка. {error}")
