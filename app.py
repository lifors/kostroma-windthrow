"""Панель оператора для картирования известных или подозреваемых ветровалов."""

import hashlib
import json

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFilter
from rasterio.errors import RasterioError
from streamlit_image_coordinates import streamlit_image_coordinates

from download_model import ASSETS, FILES
from geo import DATA, metrics, open_case, open_scene, to_geojson
from segment import Segmenter, enhance_contrast


PREDICTION = (250, 163, 47)
REFERENCE = (94, 227, 233)


@st.cache_resource
def get_model():
    return Segmenter()


@st.cache_data(show_spinner=False, max_entries=8)
def get_embeddings(rgb):
    return get_model().encode(rgb)


@st.cache_data(max_entries=12)
def get_demo(case):
    return open_case(case)


def draw_overlay(rgb, prediction, reference, points):
    image = Image.fromarray(rgb)
    if prediction is not None:
        alpha = Image.fromarray(prediction.astype(np.uint8) * 112)
        image.paste(PREDICTION, mask=alpha)
    if reference is not None:
        source = Image.fromarray(reference.astype(np.uint8) * 255)
        outline = np.asarray(source.filter(ImageFilter.MaxFilter(3))) > np.asarray(source.filter(ImageFilter.MinFilter(3)))
        image.paste(REFERENCE, mask=Image.fromarray(outline))
    draw = ImageDraw.Draw(image)
    radius = max(3, round(min(rgb.shape[:2]) / 75))
    for x, y, label in points:
        bounds = (x - radius, y - radius, x + radius, y + radius)
        draw.ellipse(bounds, fill="#106B44" if label else "#951E36", outline="white", width=2)
    return image


def select_data():
    source = st.sidebar.radio("Источник снимков", ["Каталог событий", "Свой GeoTIFF"])
    if source == "Каталог событий":
        cases = json.loads((DATA / "cases.json").read_text(encoding="utf-8"))
        ids = {case["id"]: case for case in cases}
        selected = st.sidebar.selectbox("Участок", list(ids), format_func=lambda key: ids[key]["name"])
        case = ids[selected]
        before, after, reference = get_demo(case)
        return selected, case, before, after, reference

    upload = st.sidebar.file_uploader("Снимок после события", type=["tif", "tiff"], max_upload_size=10)
    if upload is None:
        st.info("Загрузите RGB GeoTIFF в проекции UTM. Размер от 32 до 1024 пикселей по каждой стороне.")
        return None
    payload = upload.getvalue()
    try:
        after = open_scene(payload)
    except (ValueError, RasterioError) as error:
        st.error(f"Не удалось прочитать GeoTIFF. {error}")
        return None
    return hashlib.sha256(payload).hexdigest()[:16], None, None, after, None


def edit_points(site, scene, display, reference, preset):
    if st.session_state.get("site") != site:
        st.session_state.update(site=site, points=list(preset), masks=[], click=None, image_version=0)
    mode = st.sidebar.radio("Следующая точка", ["Внутри повреждения", "На соседнем фоне"])
    if st.sidebar.button("Убрать последнюю точку", disabled=not st.session_state.points):
        st.session_state.points = st.session_state.points[:-1]
        st.session_state.masks = []
        st.session_state.image_version += 1
    if st.sidebar.button("Сбросить точки"):
        st.session_state.points = list(preset)
        st.session_state.masks = []
        st.session_state.image_version += 1

    points = st.session_state.points
    masks = st.session_state.masks
    index = st.sidebar.selectbox("Вариант контура", range(1, len(masks) + 1)) - 1 if len(masks) > 1 else 0
    prediction = masks[index] if masks else None
    image = draw_overlay(display, prediction, reference, points)
    clicked = streamlit_image_coordinates(image, width="stretch", key=f"map-{site}-{st.session_state.image_version}")
    if clicked and clicked != st.session_state.click:
        st.session_state.click = clicked
        height, width = scene.valid.shape
        # Компонент сообщает размер, в котором снимок отображается в браузере.
        x = min(width - 1, max(0, int(clicked["x"] * width / clicked.get("width", width))))
        y = min(height - 1, max(0, int(clicked["y"] * height / clicked.get("height", height))))
        if scene.valid[y, x] and len(points) < 20:
            st.session_state.points = points + [(x, y, 1 if mode == "Внутри повреждения" else 0)]
            st.session_state.masks = []
            st.rerun()
        st.caption("Точка должна попасть на участок с данными. Допускается до 20 точек.")
    return points, prediction


def show_result(scene, reference, site, threshold, prediction):
    if prediction is None:
        return
    area = np.count_nonzero(prediction) * scene.pixel_ha
    stats = st.columns(3)
    stats[0].metric("Площадь по модели", f"{area:.2f} га")
    if reference is not None:
        result = metrics(prediction, reference, scene.pixel_ha)
        stats[1].metric("Площадь по каталогу", f"{result['reference_ha']:.2f} га")
        stats[2].metric("Совпадение контуров · IoU", f"{result['iou']:.1%}" if result["iou"] is not None else "—")
    if np.count_nonzero(prediction) > np.count_nonzero(scene.valid) / 2:
        st.warning("Маска заняла больше половины снимка. Проверьте другой вариант контура или добавьте фоновые точки.")
    elif area >= threshold:
        st.warning(f"Приоритетный осмотр по заданному порогу {threshold:g} га. Сверьте контур со снимком до события.")
    if prediction.any():
        st.download_button("Скачать контур GeoJSON", to_geojson(scene, prediction, site), f"{site}-candidate.geojson", mime="application/geo+json")
    else:
        st.info("Модель вернула пустую маску. Попробуйте уточнить подсказку на снимке.")


def main():
    st.set_page_config(page_title="Картирование ветровалов", layout="wide")
    st.title("Картирование ветровалов")
    st.write("Костромская область · контуры повреждений и площадь по спутниковым снимкам")

    selected = select_data()
    if selected is None:
        return
    site, case, before, after, reference = selected
    threshold = st.sidebar.number_input("Порог приоритетного осмотра, га", min_value=0.1, value=10.0, step=1.0)
    show_reference = reference is not None and st.sidebar.checkbox("Показать контур из каталога")
    contrast = case is not None and st.sidebar.checkbox("Усилить контраст Sentinel-2", value=True)
    if st.session_state.get("contrast") != contrast:
        st.session_state.contrast = contrast
        st.session_state.masks = []
    preset = [(*case["point"], 1)] if case else []
    after_rgb = enhance_contrast(after.rgb) if contrast else after.rgb

    if case:
        st.subheader(case["name"])
        st.caption(f"Событие по каталогу Shikhov et al. · {case['event_date']} · ID {case['windthrow_id']}")
    before_column, after_column = st.columns(2) if before else (None, st.container())
    if before_column is not None:
        with before_column:
            st.markdown(f"**До события · {case['before']['date']}**")
            st.image(enhance_contrast(before.rgb) if contrast else before.rgb, width="stretch")
    with after_column:
        title = f"После события · {case['after']['date']}" if case else "Снимок для анализа"
        st.markdown(f"**{title}**")
        points, prediction = edit_points(site, after, after_rgb, reference if show_reference else None, preset)
        st.caption("Щёлкните по повреждению. Фоновая точка поможет уточнить границу.")

    missing = any(not (ASSETS / file).is_file() for file in FILES)
    if missing:
        st.info("Для запуска модели выполните python download_model.py и обновите панель.")
    elif st.button("Построить контур", type="primary", disabled=not any(point[2] for point in points)):
        with st.spinner("SAM 2.1 строит маску…"):
            masks = get_model().candidates(after_rgb, get_embeddings(after_rgb), points)
            st.session_state.masks = [mask & after.valid for mask in masks]
        st.rerun()

    if points:
        lat, lon = after.location(*points[0][:2])
        st.caption(f"Точек: {len(points)} · первая точка {lat:.5f}° с. ш., {lon:.5f}° в. д.")
    if show_reference:
        st.caption("Бирюзовая линия — опубликованный контур. Оранжевая заливка — маска модели.")
    show_result(after, reference, site, threshold, prediction)


if __name__ == "__main__":
    main()
