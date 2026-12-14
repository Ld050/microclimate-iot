"""Презентация к защите (10 минут, из них ~2 минуты показ стенда). Числа - из results/, текст доклада - в заметках.

Запуск:  python report/build_slides.py
"""
import json
from pathlib import Path

import pandas as pd
from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "results" / "figures"
OUT = ROOT.parent / "Final_Exam" / "Дмитриев_Презентация_IoT_ML.pptx"

DARK, INK, MUTED = RGBColor(0x0F, 0x3D, 0x3E), RGBColor(0x1C, 0x24, 0x24), RGBColor(0x5B, 0x66, 0x66)
TEAL, ORANGE, TINT, WHITE = RGBColor(0x1B, 0x7F, 0x79), RGBColor(0xE0, 0x6A, 0x2B), RGBColor(0xE8, 0xF3, 0xF2), RGBColor(255, 255, 255)
GREY = RGBColor(0xA9, 0xB3, 0xB3)
FONT = "Calibri"

fm = pd.read_csv(RES / "forecast_metrics.csv")
fr = pd.read_csv(RES / "hvac_fresh.csv").groupby("strategy", sort=False).mean(numeric_only=True)
ts = pd.read_csv(RES / "fault_overall_seeds.csv").groupby("method").mean(numeric_only=True)
hits = pd.read_csv(RES / "fault_hits_seeds.csv")
situ = pd.read_csv(RES / "forecast_error_by_situation.csv", index_col=0)
live = json.loads((RES / "live_demo.json").read_text(encoding="utf-8"))
sec = json.loads((RES / "security_demo.json").read_text(encoding="utf-8"))
le = live["live_error"]["CO2_30"]


def rmse(var, m, h):
    return float(fm[(fm.target == var) & (fm.model == m) & (fm.horizon == h)].RMSE.iloc[0])


prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
TITLE_ONLY = prs.slide_layouts[5]
# место заголовка задаётся один раз, на макете
for ph in list(TITLE_ONLY.placeholders):
    if ph.placeholder_format.type == 1 or ph.placeholder_format.idx == 0:
        ph.left, ph.top, ph.width, ph.height = Inches(0.6), Inches(0.4), Inches(12.1), Inches(0.95)
    else:
        ph._element.getparent().remove(ph._element)


def style(run, size, bold=False, color=INK):
    run.font.name, run.font.size, run.font.bold = FONT, Pt(size), bold
    run.font.color.rgb = color


def text(slide, x, y, w, h, lines, size=18, color=INK, bold=False, anchor=MSO_ANCHOR.TOP, align=PP_ALIGN.LEFT, bullet=False, after=8):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap, tf.vertical_anchor = True, anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, ln in enumerate([lines] if isinstance(lines, str) else lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment, p.space_after = align, Pt(after)
        for part in ([ln] if isinstance(ln, str) else ln):          # ("текст", True) - жирный фрагмент
            t, b = part if isinstance(part, tuple) else (part, bold)
            style(p.add_run(), size, b, color)
            p.runs[-1].text = t
        if bullet:
            ppr = p._p.get_or_add_pPr()
            ppr.set("marL", str(Inches(0.25)))
            ppr.set("indent", str(-Inches(0.25)))
            c = etree.SubElement(ppr, qn("a:buClr"))
            etree.SubElement(c, qn("a:srgbClr")).set("val", str(TEAL))
            etree.SubElement(ppr, qn("a:buFont")).set("typeface", "Arial")
            etree.SubElement(ppr, qn("a:buChar")).set("char", "•")
    return tb


def slide(title, notes):
    s = prs.slides.add_slide(TITLE_ONLY)
    tf = s.shapes.title.text_frame
    tf.word_wrap, tf.vertical_anchor = True, MSO_ANCHOR.MIDDLE
    tf.margin_left = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    style(p.add_run(), 32, True, DARK)
    p.runs[0].text = title
    s.notes_slide.notes_text_frame.text = notes
    if len(prs.slides) > 1:
        text(s, 12.1, 7.0, 0.65, 0.3, str(len(prs.slides)), size=12, color=MUTED, align=PP_ALIGN.RIGHT)
    return s


def picture(s, name, x, y, w, h, alt):
    """Вписывает рисунок в прямоугольник без искажения."""
    iw, ih = Image.open(FIG / name).size
    k = min(w / iw, h / ih)
    pic = s.shapes.add_picture(str(FIG / name), Inches(x + (w - iw * k) / 2), Inches(y + (h - ih * k) / 2), Inches(iw * k), Inches(ih * k))
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic


def stat(s, x, y, w, big, small, color=TEAL, h=1.9):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    b.adjustments[0] = 0.07
    b.fill.solid()
    b.fill.fore_color.rgb = TINT
    b.line.fill.background()
    b.shadow.inherit = False
    text(s, x + 0.25, y + 0.15, w - 0.5, 0.8, big, size=36 if w > 3 else 30, color=color, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.25, y + 0.98, w - 0.5, h - 1.05, small, size=15)


def chart(s, kind, x, y, w, h, cats, series, colors, fmt="0", legend=True, size=13, vmax=None, gap=60, overlap=-5):
    cd = CategoryChartData()
    cd.categories = cats
    for n, v in series:
        cd.add_series(n, v)
    ch = s.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    ch.font.name, ch.font.size, ch.font.color.rgb = FONT, Pt(size), INK
    ch.has_title = False
    ch.has_legend = legend
    if legend:
        ch.legend.position, ch.legend.include_in_layout = XL_LEGEND_POSITION.TOP, False
    ch.value_axis.visible = False
    ch.value_axis.has_major_gridlines = False
    ch.value_axis.minimum_scale = 0
    if vmax:
        ch.value_axis.maximum_scale = vmax
    ch.category_axis.format.line.color.rgb = GREY
    ch.category_axis.has_major_gridlines = False
    if kind == XL_CHART_TYPE.BAR_CLUSTERED:
        ch.category_axis.reverse_order = True
    pl = ch.plots[0]
    pl.gap_width, pl.overlap, pl.has_data_labels = gap, overlap, True
    pl.data_labels.number_format, pl.data_labels.number_format_is_linked = fmt, False
    pl.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    pl.data_labels.font.size = Pt(size)
    for sr, c in zip(pl.series, colors):
        sr.format.fill.solid()
        sr.format.fill.fore_color.rgb = c
    return ch


leg, mpc, pid = fr.loc["legacy"], fr.loc["mpc 1000"], fr.loc["pid 850"]
x30, p30 = rmse("CO2", "XGBoost", 30), rmse("CO2", "Persistence", 30)

# 1 ------------------------------------------------------------------ титул
s = slide("Интеллектуальная IoT-система мониторинга, прогнозирования и защиты микроклимата здания",
          "Здравствуйте. Меня зовут Богдан Дмитриев, группа AI-261M. Тема – система, которая следит за микроклиматом аудитории, "
          "предсказывает его, замечает сломанные датчики и управляет вентиляцией. [20 секунд]")
s.background.fill.solid()
s.background.fill.fore_color.rgb = DARK
t = s.shapes.title
t.left, t.top, t.width, t.height = Inches(0.9), Inches(2.0), Inches(11.2), Inches(2.2)
t.text_frame.paragraphs[0].runs[0].font.color.rgb = WHITE
t.text_frame.paragraphs[0].runs[0].font.size = Pt(40)
text(s, 0.9, 4.6, 11, 1.6, ["Итоговый экзаменационный проект, IoT and ML", "Дмитриев Богдан, AI-261M",
                            "Преподаватель: PhD, ассистент-профессор Дауренбаева Н. А."], size=20, color=WHITE)

# 2 ------------------------------------------------------------------ задача
s = slide("Вентиляция не знает, сколько людей пришло",
          "Сейчас вентиляция в аудитории включается по расписанию. В полной группе CO2 уходит за 1500 ppm, а включить её на полную нельзя: "
          "зимой она выдувает тепло. Я собрал систему целиком, от датчика до решения. Три главных числа на слайде: прогноз CO2 на полчаса "
          "ошибается почти втрое меньше простого; часы дискомфорта падают примерно в одиннадцать раз при той же энергии; защита брокера прошла все проверки. "
          "Сразу скажу: данные из симулятора, железа не было. [50 секунд]")
stat(s, 0.6, 1.7, 3.85, f"{x30:.0f} vs {p30:.0f} ppm", "ошибка прогноза CO₂ на 30 минут: XGBoost и «будет как сейчас» (RMSE)")
stat(s, 4.75, 1.7, 3.85, f"{leg.discomfort_h:.1f} → {mpc.discomfort_h:.1f} ч", "дискомфорта за две недели, энергии при этом не больше")
stat(s, 8.9, 1.7, 3.85, f"{sum(x['passed'] for x in sec)} из {len(sec)}", "проверок защиты MQTT-брокера пройдено")
text(s, 0.6, 4.2, 12.1, 2.6, [
    [("Объект: ", True), "аудитория A101 на 40 мест и лаборатория B204, зима"],
    [("Данные: ", True), "симулятор на уравнениях теплового баланса и баланса CO₂, 8 недель, шаг 1 минута"],
    [("Путь: ", True), "датчики → MQTT → база → прогноз и поиск поломок → управление → экран"]], size=20, after=12)

# 3 ------------------------------------------------------------------ архитектура
s = slide("Один защищённый путь от датчика до экрана",
          "Узел ESP32 раз в минуту отправляет температуру, влажность, CO2 и движение. MQTT выбран, потому что одни данные нужны сразу нескольким "
          "получателям. На узле только то, что должно работать без сети: медиана, буфер и тревога. SQLite и amqtt – для стенда, "
          "для здания нужны Mosquitto и TimescaleDB. Серый блок – исполнительные устройства – только предложен, в стенде их роль играет модель комнаты. [50 секунд]")
picture(s, "01_architecture.png", 0.6, 1.45, 12.1, 5.0, "Схема: узел, брокер, приём, база, аналитика, интерфейс")
text(s, 0.6, 6.6, 11.3, 0.5, "Wi-Fi: уже есть в корпусе. MQTT: много получателей, QoS 1, Last Will. Узел копит до 33 часов данных без связи.", size=16, color=MUTED)

# 4 ------------------------------------------------------------------ стенд
s = slide("Стенд работает вживую: потерь нет, отказ узла виден сразу",
          "ЗДЕСЬ ПОКАЗ, 2 минуты. Стенд запустить заранее, за минуту до выступления: python src/run_live.py. Показать: кривые CO2 и температуры, пунктир прогноза, "
          "таблицу живой ошибки. На 100-й секунде узел B204 убивается сам: красная точка, запись Last Will, через пять минут модели – «нет данных». "
          "Если останется время – цифровой двойник viz/twin.html: добавить 10 человек, сломать термометр +2 градуса. "
          "Если стенд не запустится – рассказать по снимку на слайде.")
picture(s, "10_dashboard.png", 0.6, 1.6, 8.3, 3.7, "Снимок дашборда: узел B204 отказал")
text(s, 9.2, 1.6, 3.6, 5.2, [
    [("180 из 180 ", True), "показаний дошло, хотя брокер лежал 20 секунд"],
    [(f"{le['mae']:.0f} против {le['mae_persistence']:.0f} ppm ", True), "– ошибка прогноза CO₂ на +30 мин на живом потоке (MAE)"],
    [("< 0.1 с ", True), "– брокер сообщил об отказе узла (Last Will)"],
    [("≈ 5 мин модели ", True), "– оповещение «нет данных»"]], size=18, after=16)

# 5 ------------------------------------------------------------------ данные
s = slide("Очистка нашла все выбросы и поймала дрейф датчика CO₂",
          "Генератор сам портит данные, и всё записано в журнал, поэтому очистку можно проверить числом. Пропуски: три метода, для CO2 лучше "
          "интерполяция, но она заглядывает в будущее, поэтому в прогнозе – только последнее значение. Неожиданно: скользящее среднее ухудшило CO2, "
          "потому что запаздывает. Дрейф виден по ночам: пустая комната должна проветриться до 420 ppm. Разделение по времени: 5 недель, 1, 2, с зазором в час. [60 секунд]")
picture(s, "02_before_after.png", 0.6, 1.45, 12.1, 3.35, "Графики до и после очистки")
for i, (b, sm) in enumerate([("1.56 %", "минут потеряно, 5 обрывов до 5 часов"), ("25 из 25", "всплесков найдено фильтром Хампеля, ложных нет"),
                             ("94 → 10 ppm", "смещение CO₂ после поправки дрейфа"), ("39", "признаков, все только из прошлого")]):
    stat(s, 0.6 + i * 3.075, 5.0, 2.875, b, sm, h=1.8)

# 6 ------------------------------------------------------------------ прогноз
s = slide("Точнее всех CO₂ предсказывает XGBoost",
          "Пять моделей и базовый прогноз, горизонты 15, 30 и 60 минут. Параметры подбирал по отдельной неделе, тест открыт один раз. По CO2 лучший XGBoost. По температуре "
          "на 15 и 30 минут чуть лучше случайный лес, на час – MLP. Отрицательный результат: Ridge по MAE для температуры хуже базового. "
          "R квадрат у всех высокий, даже у базового, поэтому сравниваю по RMSE и MAE. LSTM хуже деревьев: данных всего 6 недель. [70 секунд]")
names = ["Persistence", "Ridge", "LSTM", "MLP", "RandomForest", "XGBoost"]
text(s, 0.6, 1.45, 6, 0.4, "RMSE прогноза CO₂ на тесте, ppm", size=16, bold=True)
chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, 0.5, 1.8, 7.9, 5.0, names, [(f"{h} мин", [rmse("CO2", m, h) for m in names]) for h in (15, 30, 60)],
      [RGBColor(0x9C, 0xCF, 0xCB), TEAL, DARK], size=12)
ops = fm[fm.model != "Persistence"].groupby("model")[["fit_s", "infer_us", "size_kb"]].mean()
rows = [["Модель", "T, +30 мин, °C", "Обучение, с", "Размер, МБ"]] + [
    [m, f"{rmse('T', m, 30):.2f}", "–" if m == "Persistence" else f"{ops.fit_s[m]:.1f}", "–" if m == "Persistence" else f"{ops.size_kb[m] / 1024:.1f}"] for m in names]
text(s, 8.7, 1.45, 4, 0.4, "Температура и цена модели", size=16, bold=True)
tb = s.shapes.add_table(len(rows), 4, Inches(8.7), Inches(1.95), Inches(4.05), Inches(3.4)).table
for j, w in enumerate([1.35, 1.0, 0.95, 0.75]):
    tb.columns[j].width = Inches(w)
for i, r in enumerate(rows):
    for j, v in enumerate(r):
        c = tb.cell(i, j)
        c.margin_left = c.margin_right = Inches(0.06)
        c.vertical_anchor = MSO_ANCHOR.MIDDLE
        c.fill.solid()
        c.fill.fore_color.rgb = DARK if i == 0 else TINT if r[0] == "XGBoost" else WHITE
        p = c.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
        style(p.add_run(), 12 if i == 0 else 13, i == 0 or r[0] == "XGBoost", WHITE if i == 0 else INK)
        p.runs[0].text = v
text(s, 8.7, 5.6, 4.05, 1.2, "Выбран XGBoost: лучший по CO₂, почти лучший по температуре и намного легче случайного леса.", size=16)

# 7 ------------------------------------------------------------------ ошибки
s = slide("Модель ошибается там, где не знает о людях и окнах",
          "Разобрал ошибки по ситуациям. Пустая комната – ошибка десять ppm. Идёт пара – 47 против 185. Хуже всего, когда открывают окно: об этом модель не знает. SHAP говорит то же: "
          "прогноз CO2 держится на скорости роста и датчике движения, прогноз температуры – на времени суток. Значит, улучшать надо не модель, а данные: "
          "расписание мероприятий и датчик на окне. [50 секунд]")
order = [("пусто, без изменений", "пусто"), ("пара идёт", "идёт пара"), ("люди придут", "люди придут"), ("люди уйдут", "люди уйдут"), ("откроют окно", "откроют окно")]
text(s, 0.6, 1.45, 7, 0.4, "Средняя ошибка CO₂ на +30 минут по ситуациям, ppm", size=16, bold=True)
chart(s, XL_CHART_TYPE.BAR_CLUSTERED, 0.5, 1.8, 7.2, 5.0, [n for _, n in order],
      [("XGBoost", [float(situ.loc[k, "XGBoost"]) for k, _ in order]), ("Persistence", [float(situ.loc[k, "Persistence"]) for k, _ in order])], [TEAL, GREY], size=14)
pic = picture(s, "07_shap_global.png", 8.0, 1.45, 8.0, 3.4, "Вклад признаков в прогноз CO2 по SHAP")
pic.crop_right = 0.5                              # только половина про CO2
pic.left, pic.width = Inches(8.0), int(pic.width / 2)
text(s, 8.0, 5.0, 4.7, 1.9, [[("CO₂: ", True), "скорость роста и датчик движения"], [("Температура: ", True), "время суток, то есть расписание отопления"],
                             [("Чего не хватает: ", True), "списка мероприятий и датчика на окне"]], size=17, after=5, bullet=True)

# 8 ------------------------------------------------------------------ неисправности
s = slide("Поломку легко заметить, если есть второй датчик для сверки",
          "Пять видов неисправностей с разметкой. На одной раскладке событий слишком мало, поэтому прогнал 20 раскладок. Правила лучше всех по залипанию и потере данных, автоэнкодер – "
          "по дрейфу и всплескам, Isolation Forest почти бесполезен: он смотрит на минуту отдельно, а залипшее число само по себе обычное. Главное справа: смещение температуры видно "
          "почти всё время, смещение CO2 почти никогда, потому что второго датчика CO2 нет. Оповещения: 2639 минут срабатываний стали тридцатью сообщениями, ложных нет. [70 секунд]")
m4 = [("iforest", "Isolation Forest"), ("zscore", "z-score"), ("autoencoder", "Автоэнкодер"), ("правила", "Правила"), ("правила + autoencoder", "Правила + автоэнкодер")]
text(s, 0.6, 1.45, 6, 0.4, "F1 по минутам, среднее по 20 раскладкам", size=16, bold=True)
chart(s, XL_CHART_TYPE.BAR_CLUSTERED, 0.5, 1.8, 5.9, 3.7, [n for _, n in m4], [("F1", [float(ts.F1[k]) for k, _ in m4])], [TEAL], fmt="0.00", legend=False, size=14, vmax=0.85)
h = hits[hits.method == "правила + autoencoder"]
cov = lambda t, c: 100 * h[(h.type == t) & (h.channel == c)].cover.mean()  # noqa: E731
text(s, 6.9, 1.45, 5.9, 0.4, "Доля времени поломки под тревогой, %", size=16, bold=True)
chart(s, XL_CHART_TYPE.BAR_CLUSTERED, 6.8, 1.8, 5.9, 3.7, ["залипание", "смещение", "дрейф"],
      [("температура (два датчика)", [cov(t, "temp_c") for t in ("stuck", "bias", "drift")]), ("CO₂ (один датчик)", [cov(t, "co2_ppm") for t in ("stuck", "bias", "drift")])],
      [ORANGE, TEAL], size=14, vmax=112)
b = ts.loc["правила + autoencoder"]
text(s, 0.6, 5.75, 12.1, 1.2, [f"Связка: Precision {b.precision:.2f}, Recall {b.recall:.2f}, ложных {b.false_alarm_minutes_per_day:.1f} минуты в сутки",
                               "Залипание находится за 14 минут, потеря данных – за 1 минуту"], size=18, bullet=True)

# 9 ------------------------------------------------------------------ HVAC
s = slide("На новых неделях MPC обошёл ПИ-регулятор",
          "Четыре способа управлять. На двух тестовых неделях победил ПИ с уставкой 850. Но я выбрал уставку и проверил её на одних данных, поэтому прогнал всё ещё на трёх новых парах недель. "
          f"Там ПИ даёт {pid.discomfort_h:.1f} часа дискомфорта, а MPC – {mpc.discomfort_h:.1f}, и энергии меньше. MPC не разваливается, даже если его знания о комнате неверны на 20 процентов. "
          "D-составляющую проверил отдельно: пользы почти нет, а заслонка ходит на треть больше. Рабочий режим – MPC с целью 1000, ПИ 850 – запасной. [70 секунд]")
picture(s, "09_tradeoff_fresh.png", 0.6, 1.4, 12.1, 4.2, "Кривая компромисса и проверка на новых неделях")
for i, (bg, sm, c) in enumerate([(f"{leg.discomfort_h:.1f} ч", f"как сейчас, {leg.energy_kwh:.0f} кВт·ч", MUTED), (f"{pid.discomfort_h:.1f} ч", f"ПИ 850, {pid.energy_kwh:.0f} кВт·ч", ORANGE),
                                 (f"{mpc.discomfort_h:.1f} ч", f"MPC 1000, {mpc.energy_kwh:.0f} кВт·ч, выбран", TEAL)]):
    stat(s, 0.6 + i * 4.15, 5.6, 3.85, bg, sm, c, h=1.35)

# 10 ----------------------------------------------------------------- безопасность
s = slide(f"Канал защищён: пройдены {len(sec)} проверок из {len(sec)}",
          "TLS, сертификат у каждого клиента, пароль и права на топики. Одну дыру закрыл при подготовке: сертификат не был связан с логином, и взломанный узел A101 с украденным паролем B204 вошёл бы как B204. "
          "Причём простую проверку можно было обойти, повторив имя клиента: брокер доставал из памяти старую сессию. Теперь на оба случая есть тесты. "
          "Честно о незакрытом: прошивка и кража узла – только предложения. Приватность: по CO2 число людей восстанавливается с точностью до человека. [60 секунд]")
cols = [("Проверено", TEAL, ["TLS 1.2+, порта 1883 нет", "сертификат и пароль у каждого клиента", "логин связан с сертификатом", "узел пишет только в свой топик", "дашборд не видит команд", "обрыв связи и отказ узла"]),
        ("Реализовано", ORANGE, ["отброс дублей", "MPC без данных уходит на расписание", "экран не показывает движение и число людей"]),
        ("Предложено", MUTED, ["Secure Boot и шифрование флеша", "подписанные обновления", "второй брокер", "отдельная сеть для датчиков", "наружу – только средние за 15 минут"])]
for i, (hd, c, it) in enumerate(cols):
    x = 0.6 + i * 4.15
    bx = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(1.6), Inches(3.85), Inches(3.75))
    bx.adjustments[0] = 0.04
    bx.fill.solid()
    bx.fill.fore_color.rgb = TINT
    bx.line.fill.background()
    bx.shadow.inherit = False
    text(s, x + 0.25, 1.75, 3.4, 0.45, hd, size=22, bold=True, color=c)
    text(s, x + 0.25, 2.3, 3.4, 3.0, it, size=16, bullet=True, after=6)
picture(s, "06_privacy_occupancy.png", 0.6, 5.5, 6.6, 1.75, "Число людей, восстановленное по CO2")
text(s, 7.5, 5.7, 5.2, 1.3, "По одному CO₂ и режиму вентиляции видно, сколько людей в комнате. Поэтому данные микроклимата – тоже персональные.", size=17, anchor=MSO_ANCHOR.MIDDLE)

# 11 ----------------------------------------------------------------- итоги
s = slide("Что получилось и где этому нельзя верить",
          "Итог. Система работает целиком и проверена. Два вывода изменились после более строгой проверки: про смещения и про лучший регулятор. Для меня это главный урок: одной тестовой "
          "выборки мало. Главное ограничение – симулятор: на настоящей аудитории ошибки будут больше, пороги придётся подбирать заново. Следующий шаг – настоящий узел на неделю и второй датчик CO2. "
          "Спасибо, готов ответить на вопросы. [50 секунд]")
for x, hd, c, it in [(0.6, "Получилось", TEAL, ["путь данных без потерь, экран с живым прогнозом", f"прогноз CO₂ на полчаса: {x30:.0f} ppm против {p30:.0f}",
                                             f"дискомфорт {leg.discomfort_h:.1f} → {mpc.discomfort_h:.1f} ч без лишней энергии", "защита проверена, дыра с чужим логином закрыта",
                                             "дополнительно: цифровой двойник и SHAP"]),
                     (6.85, "Ограничения", ORANGE, ["данные, люди и поломки – из симулятора", "у MPC те же уравнения, что у «настоящей» комнаты", "новых недель всего три пары",
                                                  "смещение и дрейф CO₂ почти не видны", "железа не было: прошивка не защищена"])]:
    bx = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(1.6), Inches(5.9), Inches(3.9))
    bx.adjustments[0] = 0.04
    bx.fill.solid()
    bx.fill.fore_color.rgb = TINT
    bx.line.fill.background()
    bx.shadow.inherit = False
    text(s, x + 0.3, 1.8, 5.3, 0.5, hd, size=24, bold=True, color=c)
    text(s, x + 0.3, 2.45, 5.3, 3.0, it, size=18, bullet=True)
text(s, 0.6, 5.85, 12.1, 0.9, [[("Дальше: ", True), "настоящий ESP32 на неделю в аудитории, второй датчик CO₂, датчик на окне"],
                               [("Код и данные: ", True), "github.com/Ld050/microclimate-iot"]], size=18)

OUT.parent.mkdir(exist_ok=True)
prs.core_properties.author, prs.core_properties.title = "Дмитриев Богдан", "Микроклимат: IoT and ML, итоговый проект"
prs.save(OUT)
print(OUT, len(prs.slides))
