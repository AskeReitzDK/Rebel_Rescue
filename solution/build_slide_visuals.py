"""Create the star-map image and empirical signal-rate chart for the slides."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rebel_decode.diagnostics.analyze_patterns import (
    collect_leak_plot_data,
    collect_speed_plot_data,
    load_training_worlds,
)
from rebel_decode.readers import parse_truth_data


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "solution" / "plots"
DATA_DIR = ROOT / "RR" / "out"

COLORS = {
    "paper": "#FFFFFF",
    "white": "#FFFFFF",
    "navy": "#142D43",
    "ink": "#203746",
    "teal": "#007D79",
    "blue": "#2F6FED",
    "green": "#15966F",
    "coral": "#B45A49",
    "muted": "#566B79",
    "grid": "#D5E0E4",
    "pale": "#EAF0F5",
}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    filename = "segoeuib.ttf" if bold else "segoeui.ttf"
    path = Path(r"C:\Windows\Fonts") / filename
    try:
        return ImageFont.truetype(str(path), size=size)
    except OSError:
        return ImageFont.load_default()


def _project(x: float, y: float, z: float) -> tuple[float, float]:
    azimuth = 0.72
    elevation = 0.58
    horizontal = x * __import__("math").cos(azimuth) - y * __import__("math").sin(azimuth)
    depth = x * __import__("math").sin(azimuth) + y * __import__("math").cos(azimuth)
    vertical = depth * __import__("math").sin(elevation) - z * __import__("math").cos(elevation)
    return horizontal, vertical


def _color_for_neighbours(value: float, maximum: float) -> tuple[int, int, int, int]:
    ratio = max(0.0, min(1.0, value / maximum if maximum else 0.0))
    start = (0, 125, 121)
    end = (47, 111, 237)
    return tuple(round(a + ratio * (b - a)) for a, b in zip(start, end)) + (215,)


def make_star_map() -> Path:
    stars = parse_truth_data(DATA_DIR / "0001_truth.txt").stars
    width, height = 1600, 820
    image = Image.new("RGB", (width, height), COLORS["paper"])
    draw = ImageDraw.Draw(image)
    draw.text((82, 45), "STJERNEKORT", font=font(31, True), fill=COLORS["navy"])
    draw.text(
        (82, 91),
        f"TRÆNINGSVERDEN 0001  ·  {len(stars):,} STJERNER".replace(",", "."),
        font=font(18),
        fill=COLORS["muted"],
    )

    projected_corners = [
        _project(x, y, z)
        for x in (0, 1000)
        for y in (0, 1000)
        for z in (0, 1000)
    ]
    min_x = min(point[0] for point in projected_corners)
    max_x = max(point[0] for point in projected_corners)
    min_y = min(point[1] for point in projected_corners)
    max_y = max(point[1] for point in projected_corners)
    plot_box = (115, 160, 1285, 895)
    scale = min(
        (plot_box[2] - plot_box[0]) / (max_x - min_x),
        (plot_box[3] - plot_box[1]) / (max_y - min_y),
    )
    x_pad = plot_box[0] + ((plot_box[2] - plot_box[0]) - (max_x - min_x) * scale) / 2
    y_pad = plot_box[1] + ((plot_box[3] - plot_box[1]) - (max_y - min_y) * scale) / 2

    def canvas_point(x: float, y: float, z: float) -> tuple[int, int]:
        horizontal, vertical = _project(x, y, z)
        return round(x_pad + (horizontal - min_x) * scale), round(y_pad + (max_y - vertical) * scale)

    edges = []
    for x in (0, 1000):
        for y in (0, 1000):
            edges.append(((x, y, 0), (x, y, 1000)))
    for x in (0, 1000):
        for z in (0, 1000):
            edges.append(((x, 0, z), (x, 1000, z)))
    for y in (0, 1000):
        for z in (0, 1000):
            edges.append(((0, y, z), (1000, y, z)))
    for start, end in edges:
        draw.line((*canvas_point(*start), *canvas_point(*end)), fill=COLORS["grid"], width=2)

    for tick in range(0, 1001, 200):
        for a, b in [((tick, 0, 0), (tick, 1000, 0)), ((0, tick, 0), (1000, tick, 0)), ((0, 0, tick), (1000, 0, tick))]:
            draw.line((*canvas_point(*a), *canvas_point(*b)), fill="#EDF1F3", width=1)

    maximum_neighbours = max(float(stars["nNeigh"].max()), 1.0)
    points = []
    for row in stars.itertuples(index=False):
        px, py = canvas_point(float(row.x), float(row.y), float(row.z))
        points.append((py, px, float(row.nNeigh)))
    for py, px, neighbours in sorted(points, reverse=True):
        radius = 3 if neighbours > 0 else 2
        colour = _color_for_neighbours(neighbours, maximum_neighbours)
        draw.ellipse((px - radius, py - radius, px + radius, py + radius), fill=colour)

    draw.text((1320, 360), "4.158", font=font(35, True), fill=COLORS["navy"])
    draw.text((1320, 412), "stjerner", font=font(18), fill=COLORS["muted"])
    draw.text((1320, 475), "X · Y · Z", font=font(16, True), fill=COLORS["teal"])
    draw.text((82, 935), "Koordinater fra en mærket træningsverden — ikke et kort over den ukendte verden.",
              font=font(17), fill=COLORS["muted"])
    path = OUTPUT_DIR / "stars.png"
    image.save(path)
    return path


def make_signal_plot() -> Path:
    profiles = collect_leak_plot_data(load_training_worlds(DATA_DIR))["spatial_profiles"]
    bins = ["0-250", "250-500", "500-750", "750-1000"]
    series = [
        ("COT · x", "COT", "X", COLORS["blue"]),
        ("LOC · y", "LOC", "Y", COLORS["teal"]),
        ("NEA · z", "NEA", "Z", COLORS["coral"]),
    ]
    values = {}
    for label, message_type, coordinate, _ in series:
        subset = profiles.loc[
            (profiles["message_type"] == message_type)
            & (profiles["coordinate"] == coordinate)
        ].copy()
        subset["bin"] = subset["bin"].astype(str)
        indexed = subset.set_index("bin")["relative_rate"]
        values[label] = [float(indexed.loc[bin_label]) for bin_label in bins]

    width, height = 1600, 1000
    image = Image.new("RGB", (width, height), COLORS["paper"])
    draw = ImageDraw.Draw(image)
    draw.text((88, 42), "Udsendelsesrater falder langs hver sin akse", font=font(30, True), fill=COLORS["navy"])
    draw.text((90, 91), "Verdensbalanceret gennemsnit · 10 mærkede verdener · 4 positions-bins",
              font=font(17), fill=COLORS["muted"])

    left, top, right, bottom = 150, 170, 1510, 560
    y_max = 2.2

    def y_point(value: float) -> int:
        return round(bottom - (value / y_max) * (bottom - top))

    for tick in (0, 0.5, 1.0, 1.5, 2.0):
        py = y_point(tick)
        dash = 13 if tick == 1.0 else 0
        if dash:
            x = left
            while x < right:
                draw.line((x, py, min(x + dash, right), py), fill="#98A6B0", width=2)
                x += dash * 2
        else:
            draw.line((left, py, right, py), fill=COLORS["grid"], width=2)
        draw.text((83, py - 11), f"{tick:.1f}".replace(".", ","), font=font(16), fill=COLORS["muted"])

    x_positions = [left + 70 + index * ((right - left - 140) / 3) for index in range(4)]
    for x, label in zip(x_positions, bins):
        draw.line((round(x), top, round(x), bottom), fill="#F1F4F5", width=1)
        draw.text((round(x) - 42, bottom + 18), label, font=font(16), fill=COLORS["ink"])

    for label, _, _, colour in series:
        coords = [(round(x), y_point(value)) for x, value in zip(x_positions, values[label])]
        draw.line(coords, fill=colour, width=6, joint="curve")
        for px, py in coords:
            draw.ellipse((px - 9, py - 9, px + 9, py + 9), fill=colour, outline=COLORS["white"], width=2)

    y_label = Image.new("RGBA", (260, 34), (255, 255, 255, 0))
    ImageDraw.Draw(y_label).text((0, 0), "Relativ rate pr. rebel", font=font(17, True), fill=COLORS["muted"])
    y_label = y_label.rotate(90, expand=True)
    image.paste(y_label, (28, round((top + bottom - y_label.height) / 2)), y_label)
    draw.text((555, bottom + 58), "Koordinatinterval på beskedtypens relevante akse", font=font(17), fill=COLORS["muted"])
    legend_x = 250
    for label, _, _, colour in series:
        draw.line((legend_x, 688, legend_x + 45, 688), fill=colour, width=6)
        draw.ellipse((legend_x + 17, 680, legend_x + 33, 696), fill=colour)
        draw.text((legend_x + 60, 674), label, font=font(18, True), fill=COLORS["ink"])
        legend_x += 335
    draw.text((90, 785), "Hver rebels rate normaliseret til egen middelrate. Beskrivende trend — ikke en bevist lov.",
              font=font(16), fill=COLORS["muted"])
    path = OUTPUT_DIR / "signal_rate_plot.png"
    image.save(path)
    print("World-balanced within-rebel profiles:")
    for label, profile in values.items():
        print(f"  {label}: " + ", ".join(f"{value:.3f}" for value in profile))
    return path


def make_movement_plot() -> Path:
    movement_data = collect_speed_plot_data(load_training_worlds(DATA_DIR))
    steps = movement_data["steps"].dropna(
        subset=["remaining_distance", "speed", "rule_speed"]
    )
    summary = movement_data["summary"].iloc[0]

    width, height = 1600, 820
    image = Image.new("RGB", (width, height), COLORS["paper"])
    draw = ImageDraw.Draw(image)
    draw.text((88, 42), "Skibene bevæger sig højst 100 enheder pr. tidsskridt",
              font=font(30, True), fill=COLORS["navy"])
    draw.text((90, 91), "Kontrolleret mod afstanden til næste observerede destination i mærkede verdener",
              font=font(17), fill=COLORS["muted"])

    left, top, right, bottom = 150, 155, 1510, 610
    x_max, y_max = 1200.0, 120.0

    def point(distance: float, speed: float) -> tuple[int, int]:
        x = left + max(0.0, min(distance, x_max)) / x_max * (right - left)
        y = bottom - max(0.0, min(speed, y_max)) / y_max * (bottom - top)
        return round(x), round(y)

    for speed in (0, 25, 50, 75, 100):
        y = point(0, speed)[1]
        draw.line((left, y, right, y), fill=COLORS["grid"], width=2)
        draw.text((92, y - 11), str(speed), font=font(16), fill=COLORS["muted"])
    for distance in (0, 100, 200, 400, 600, 800, 1000, 1200):
        x = point(distance, 0)[0]
        draw.line((x, top, x, bottom), fill="#F1F4F5", width=1)
        draw.text((x - 15, bottom + 12), str(distance), font=font(15), fill=COLORS["ink"])

    rule_start = point(0, 0)
    rule_cap = point(100, 100)
    rule_end = point(x_max, 100)
    draw.line((*rule_start, *rule_cap), fill=COLORS["coral"], width=6)
    draw.line((*rule_cap, *rule_end), fill=COLORS["coral"], width=6)
    x100 = point(100, 0)[0]
    draw.line((x100, top, x100, bottom), fill=COLORS["coral"], width=2)
    draw.text((x100 + 12, top + 8), "100", font=font(15, True), fill=COLORS["coral"])

    dots = Image.new("RGBA", (width, height), (255, 255, 255, 0))
    dots_draw = ImageDraw.Draw(dots)
    sample_count = min(6500, len(steps))
    sampled_steps = steps.sample(n=sample_count, random_state=42)
    for step in sampled_steps.itertuples(index=False):
        x, y = point(float(step.remaining_distance), float(step.speed))
        color = (47, 111, 237, 230) if step.phase == "En route" else (0, 125, 121, 230)
        radius = 3 if step.phase == "En route" else 2
        dots_draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    image = Image.alpha_composite(image.convert("RGBA"), dots).convert("RGB")
    draw = ImageDraw.Draw(image)

    draw.text((640, bottom + 49), "Afstand til næste registrerede destination (enheder)",
              font=font(17), fill=COLORS["muted"])
    draw.text((90, 680), "Skridtlængde (enheder / tidsskridt)",
              font=font(16, True), fill=COLORS["muted"])
    draw.line((530, 727, 575, 727), fill=COLORS["coral"], width=5)
    draw.text((588, 716), "Regel: min(100, resterende afstand)", font=font(16), fill=COLORS["ink"])
    draw.ellipse((1035, 720, 1047, 732), fill=COLORS["blue"])
    draw.text((1060, 716), "Undervejs", font=font(16), fill=COLORS["ink"])
    draw.ellipse((1215, 720, 1227, 732), fill=COLORS["teal"])
    draw.text((1240, 716), "Ved destination", font=font(16), fill=COLORS["ink"])

    checked = int(summary["rule_checked_steps"])
    matches = int(summary["rule_matches_1e_6"])
    draw.text((90, 765), f"{matches:,} / {checked:,} kontrollerbare skridt matcher reglen".replace(",", "."),
              font=font(16, True), fill=COLORS["teal"])
    draw.text((810, 765), "Destinationen kendes fra facit i denne mønsteranalyse.",
              font=font(15), fill=COLORS["muted"])

    path = OUTPUT_DIR / "movement_rule_plot.png"
    image.save(path)
    return path


def make_carry_interpolation_diagram() -> Path:
    width, height = 1600, 820
    image = Image.new("RGB", (width, height), COLORS["paper"])
    draw = ImageDraw.Draw(image)
    panels = [(55, 35, 770, 750), (830, 35, 1545, 750)]
    for panel in panels:
        draw.rounded_rectangle(panel, radius=18, fill="#F3F6F7", outline=COLORS["grid"], width=2)

    draw.text((95, 78), "CARRY-FORWARD", font=font(21, True), fill=COLORS["blue"])
    draw.text((870, 78), "INTERPOLATION", font=font(21, True), fill=COLORS["teal"])
    draw.text((95, 122), "Seneste LOC holdes fast frem til næste.", font=font(18), fill=COLORS["ink"])
    draw.text((870, 122), "Forrige og næste LOC forbindes over tid.", font=font(18), fill=COLORS["ink"])

    left_points = ((200, 425), (620, 250))
    right_points = ((975, 425), (1395, 250))
    axis_y = 545
    for x1, x2 in ((125, 735), (900, 1510)):
        draw.line((x1, axis_y, x2, axis_y), fill=COLORS["muted"], width=3)
        draw.polygon(((x2, axis_y), (x2 - 12, axis_y - 7), (x2 - 12, axis_y + 7)), fill=COLORS["muted"])
    for x, y in (left_points + right_points):
        draw.line((x, y + 14, x, axis_y), fill=COLORS["grid"], width=2)
        draw.ellipse((x - 11, y - 11, x + 11, y + 11), fill=COLORS["navy"], outline=COLORS["paper"], width=3)
    draw.text((left_points[0][0] - 33, axis_y + 17), "t₀", font=font(17), fill=COLORS["ink"])
    draw.text((left_points[1][0] - 33, axis_y + 17), "t₁", font=font(17), fill=COLORS["ink"])
    draw.text((right_points[0][0] - 33, axis_y + 17), "t₀", font=font(17), fill=COLORS["ink"])
    draw.text((right_points[1][0] - 33, axis_y + 17), "t₁", font=font(17), fill=COLORS["ink"])
    draw.text((655, axis_y + 17), "tid →", font=font(17, True), fill=COLORS["muted"])
    draw.text((1430, axis_y + 17), "tid →", font=font(17, True), fill=COLORS["muted"])

    x0, y0 = left_points[0]
    x1, y1 = left_points[1]
    draw.line((x0, y0, x1, y0), fill=COLORS["blue"], width=8)
    draw.line((x1, y0, x1, y1), fill=COLORS["blue"], width=8)
    draw.line((x1, y1, 735, y1), fill=COLORS["blue"], width=8)
    draw.line((x0, y0, 125, y0), fill=COLORS["blue"], width=3)
    draw.line((x1, y1, 735, y1), fill=COLORS["blue"], width=3)

    x0, y0 = right_points[0]
    x1, y1 = right_points[1]
    draw.line((900, y0, x0, y0), fill=COLORS["teal"], width=4)
    draw.line((x0, y0, x1, y1), fill=COLORS["teal"], width=8)
    draw.line((x1, y1, 1510, y1), fill=COLORS["teal"], width=4)

    draw.text((95, 620), "Mellem LOC-meldinger: samme position.", font=font(16), fill=COLORS["ink"])
    draw.text((870, 620), "Bruger også senere LOC: offline smoothing.", font=font(16), fill=COLORS["ink"])
    draw.text((95, 690), "Ved kanterne udvides nærmeste observerede LOC.", font=font(15), fill=COLORS["muted"])
    draw.text((870, 690), "Tegnede spor er skematiske, ikke måledata.", font=font(15), fill=COLORS["muted"])

    path = OUTPUT_DIR / "carry_interpolation.png"
    image.save(path)
    return path


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(make_star_map())
    print(make_signal_plot())
    print(make_movement_plot())
    print(make_carry_interpolation_diagram())


if __name__ == "__main__":
    main()