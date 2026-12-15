"""Update the edited Rebel Rescue ODP using LibreOffice's native UNO API."""

from __future__ import annotations

import importlib
import socket
import os
import subprocess
import sys
import tempfile
import time
import io
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path


FOLDER = Path(__file__).resolve().parent
SOURCE = FOLDER / "Rebel_Rescue_presentation.odp"
OUTPUT = FOLDER / "Rebel_Rescue_presentation_updated.odp"
LIBREOFFICE = Path(r"C:\Program Files\LibreOffice\program")
SLIDE_WIDTH = 33867
SLIDE_HEIGHT = 19050

COLORS = {
    "navy": 0x142D43,
    "ink": 0x203746,
    "teal": 0x007D79,
    "blue": 0x2F6FED,
    "green": 0x15966F,
    "coral": 0xB45A49,
    "muted": 0x566B79,
    "pale": 0xEAF4F2,
    "blue_pale": 0xEAF0F5,
    "gray": 0xF3F6F7,
    "line": 0xD5E0E4,
    "orange": 0xA45714,
    "orange_pale": 0xFFF3E7,
    "white": 0xFFFFFF,
}


def _property(uno, name: str, value):
    item = uno.createUnoStruct("com.sun.star.beans.PropertyValue")
    item.Name = name
    item.Value = value
    return item


def _launch_office():
    uno = importlib.import_module("uno")

    profile = Path(tempfile.mkdtemp(prefix="rebel-rescue-lo-"))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]

    process = subprocess.Popen(
        [
            str(LIBREOFFICE / "soffice.exe"),
            "--headless",
            "--norestore",
            "--nodefault",
            "--nofirststartwizard",
            f"-env:UserInstallation={profile.as_uri()}",
            f"--accept=socket,host=127.0.0.1,port={port};urp;StarOffice.ServiceManager",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    local_context = uno.getComponentContext()
    resolver = local_context.ServiceManager.createInstanceWithContext(
        "com.sun.star.bridge.UnoUrlResolver", local_context
    )
    remote_context = None
    for _ in range(120):
        try:
            remote_context = resolver.resolve(
                f"uno:socket,host=127.0.0.1,port={port};urp;StarOffice.ComponentContext"
            )
            break
        except Exception:
            if process.poll() is not None:
                raise RuntimeError("LibreOffice stopped before its UNO service was ready")
            time.sleep(0.1)
    if remote_context is None:
        process.terminate()
        raise TimeoutError("LibreOffice UNO service did not start")

    desktop = remote_context.ServiceManager.createInstanceWithContext(
        "com.sun.star.frame.Desktop", remote_context
    )
    return uno, process, desktop, remote_context


def _cm(value: float) -> int:
    return round(value * 1000)


def _position(uno, x: float, y: float):
    point = uno.createUnoStruct("com.sun.star.awt.Point")
    point.X = _cm(x)
    point.Y = _cm(y)
    return point


def _size(uno, width: float, height: float):
    size = uno.createUnoStruct("com.sun.star.awt.Size")
    size.Width = _cm(width)
    size.Height = _cm(height)
    return size


def add_rectangle(document, page, uno, x, y, width, height, fill, line=None):
    shape = document.createInstance("com.sun.star.drawing.RectangleShape")
    shape.setPosition(_position(uno, x, y))
    shape.setSize(_size(uno, width, height))
    shape.FillStyle = 1
    shape.FillColor = COLORS[fill] if isinstance(fill, str) else fill
    shape.LineStyle = 0 if line is None else 1
    if line is not None:
        shape.LineColor = COLORS[line] if isinstance(line, str) else line
        shape.LineWidth = 35
    page.add(shape)
    return shape


def add_text(
    document,
    page,
    uno,
    value,
    x,
    y,
    width,
    height,
    size=18,
    tone="ink",
    bold=False,
    font="Candara",
    align=0,
):
    shape = document.createInstance("com.sun.star.drawing.TextShape")
    shape.setPosition(_position(uno, x, y))
    shape.setSize(_size(uno, width, height))
    shape.FillStyle = 0
    shape.LineStyle = 0
    page.add(shape)
    shape.setString(value)
    shape.CharFontName = font
    shape.CharHeight = size
    shape.CharColor = COLORS[tone] if isinstance(tone, str) else tone
    shape.CharWeight = 150 if bold else 100
    shape.ParaAdjust = align
    shape.TextWordWrap = True
    shape.TextLeftDistance = 0
    shape.TextRightDistance = 0
    shape.TextUpperDistance = 0
    shape.TextLowerDistance = 0
    return shape


def add_image(document, page, context, uno, svg_text, x, y, width, height):
    asset = Path(tempfile.gettempdir()) / "rebel-rescue-cover-stars.svg"
    asset.write_text(svg_text, encoding="utf-8")
    graphic_provider = context.ServiceManager.createInstanceWithContext(
        "com.sun.star.graphic.GraphicProvider", context
    )
    graphic = graphic_provider.queryGraphic(
        (_property(uno, "URL", uno.systemPathToFileUrl(str(asset))),)
    )
    shape = document.createInstance("com.sun.star.drawing.GraphicObjectShape")
    shape.Graphic = graphic
    shape.setPosition(_position(uno, x, y))
    shape.setSize(_size(uno, width, height))
    shape.Description = "Illustrative star map and inferred route; not measured coordinates."
    page.add(shape)
    return shape


def shape_text(shape):
    try:
        return shape.getString().strip()
    except Exception:
        return ""


def find_text(page, value):
    for index in range(page.getCount()):
        shape = page.getByIndex(index)
        if shape_text(shape) == value:
            return shape
    raise ValueError(f"Could not find slide text: {value}")


def replace_text(page, old, new):
    find_text(page, old).setString(new)


def set_notes(page, value):
    note_page = page.getNotesPage()
    for index in range(note_page.getCount()):
        shape = note_page.getByIndex(index)
        if shape.getShapeType().endswith("NotesShape"):
            shape.setString(value)
            return
    raise ValueError("Could not find speaker-notes placeholder")


def find_page_number(page, old_number, new_number):
    for index in range(page.getCount()):
        shape = page.getByIndex(index)
        if shape_text(shape) == str(old_number):
            shape.setString(str(new_number))
            return
    raise ValueError(f"Could not update slide number {old_number}")


def add_slide_frame(document, page, uno, step, title, source, number):
    add_rectangle(document, page, uno, 0, 0, SLIDE_WIDTH / 1000, SLIDE_HEIGHT / 1000, "white")
    add_rectangle(document, page, uno, 0, 0, 0.14, SLIDE_HEIGHT / 1000, "teal")
    add_text(document, page, uno, step.upper(), 1.6, 0.34, 29.5, 0.34, 11, "teal", True)
    add_text(document, page, uno, title, 1.6, 0.82, 30, 1.25, 30, "navy", True, "Georgia")
    add_rectangle(document, page, uno, 1.6, 2.35, 30.0, 0.025, "line")
    add_text(document, page, uno, source, 1.7, 17.47, 28.5, 0.35, 9.5, "muted")
    add_text(document, page, uno, f"{number:02}", 30.9, 17.96, 0.8, 0.35, 9, "muted", align=2)


def add_takeaway(document, page, uno, label, content, fill="pale", label_color="teal"):
    add_rectangle(document, page, uno, 1.95, 15.18, 29.7, 1.38, fill)
    add_text(document, page, uno, label.upper(), 2.35, 15.54, 4.3, 0.48, 12, label_color, True)
    add_text(document, page, uno, content, 6.75, 15.38, 23.8, 0.9, 16, "navy", True)


def add_nea_slide(document, page, uno):
    add_slide_frame(
        document,
        page,
        uno,
        "Trin 13 · Afprøv NEA",
        "ID-naboer er ofte tættere end tilfældige par",
        "Kilde: stjerne-ID-analysen; udviklingsverdener 0001–0007.",
        14,
    )
    add_text(
        document,
        page,
        uno,
        "ANDEL AF PAR MED AFSTAND UNDER 50 ENHEDER",
        2.0,
        3.0,
        22.0,
        0.55,
        13,
        "muted",
        True,
    )
    add_text(document, page, uno, "Nabo-ID'er", 2.0, 4.0, 4.4, 0.65, 20, "navy", True)
    add_rectangle(document, page, uno, 7.1, 4.05, 20.0 * 0.6749, 0.75, "blue")
    add_text(document, page, uno, "67,49 %", 27.0, 4.0, 4.2, 0.7, 20, "blue", True)
    add_text(document, page, uno, "Tilfældige par", 2.0, 6.0, 4.8, 0.65, 17, "navy", True)
    add_rectangle(document, page, uno, 7.1, 6.05, 0.2, 0.75, "coral")
    add_text(document, page, uno, "0,58 %", 27.0, 6.0, 4.2, 0.65, 20, "coral", True)
    add_text(document, page, uno, "Medianafstand", 2.0, 8.1, 4.4, 0.55, 14, "muted", True)
    add_text(document, page, uno, "31,08", 7.1, 8.0, 3.3, 0.7, 22, "blue", True)
    add_text(document, page, uno, "626,04", 18.2, 8.0, 3.5, 0.7, 22, "coral", True)
    add_text(document, page, uno, "Nabo-ID'er", 7.1, 8.8, 5.0, 0.45, 13, "muted")
    add_text(document, page, uno, "Tilfældige par", 18.2, 8.8, 5.0, 0.45, 13, "muted")
    add_takeaway(
        document,
        page,
        uno,
        "Fortolkning",
        "NEA bidrager med et lokalt signal, ikke et koordinat eller en garanti.",
    )
    set_notes(
        page,
        "I udviklingsverdenerne 0001–0007 lå 67,49 % af stjerner med fortløbende ID inden for 50 enheder, mod 0,58 % for et seedet udvalg af tilfældige par. Medianafstandene var henholdsvis 31,08 og 626,04 enheder. Stjernekoordinater genbruges ikke som et fælles opslag på tværs af verdener. Den afprøvede model anvender et regionalt NEA-signal, hvor data tillader det, og blander 25 % af signalet ind i gruppebaselinen. Det er en heuristik; værdierne dokumenterer en sammenhæng, ikke en fysisk regel.",
    )


def add_evaluation_slide(document, page, uno):
    add_slide_frame(
        document,
        page,
        uno,
        "Trin 14 · Evaluer modellen",
        "Resultater på hele verdener",
        "Kilde: fastlåst evaluering i solution/README.md; verdenerne var undersøgt tidligere.",
        15,
    )
    add_text(
        document,
        page,
        uno,
        "Modellen blev fastlagt før denne kørsel; 0008–0010 er ikke en uberørt blindtest.",
        1.9,
        2.68,
        29.0,
        0.6,
        16,
        "ink",
    )
    headers = ["Verden", "Score", "Dækning", "Gns. fejl", "Median", "95 %-fraktil"]
    rows = [
        ["0008", "221,9", "69,9 %", "68,7", "25,3", "396,5"],
        ["0009", "31,9", "97,2 %", "161,1", "33,5", "769,2"],
        ["0010", "221,4", "99,3 %", "93,2", "28,9", "576,0"],
    ]
    starts = [2.0, 6.2, 10.9, 15.3, 20.0, 24.0]
    widths = [3.4, 3.9, 3.8, 4.0, 3.4, 5.2]
    for column, heading in enumerate(headers):
        add_text(
            document,
            page,
            uno,
            heading,
            starts[column],
            3.72,
            widths[column],
            0.7,
            13,
            "muted",
            True,
        )
    for row_index, row in enumerate(rows):
        y = 4.55 + row_index * 1.68
        add_rectangle(document, page, uno, 1.85, y, 29.9, 1.3, "pale" if row_index % 2 == 0 else "gray")
        for column, value in enumerate(row):
            add_text(
                document,
                page,
                uno,
                value,
                starts[column],
                y + 0.25,
                widths[column],
                0.75,
                16,
                "navy" if column == 0 else "ink",
                column == 0,
            )
    add_text(
        document,
        page,
        uno,
        "3D-fejl på forudsagte rækker · ligevægtet radial 68 %-dækning: 0,09 %",
        2.0,
        10.15,
        29.0,
        0.65,
        15,
        "muted",
    )
    add_takeaway(
        document,
        page,
        uno,
        "Kalibrering",
        "Fast usikkerhed 0,5 var stærkt overkonfident i denne test.",
    )
    set_notes(
        page,
        "Modellen og dens parametre blev fastlåst før denne evalueringskørsel. Verdenerne 0008–0010 var allerede blevet udforsket tidligere, så resultatet er ikke en uberørt blindtest. Forudsigelser blev lavet ud fra offentlige data, inden facit blev indlæst til scoring. Dækning betyder andel af facitrækker med et estimat; fejl og den nominelle 68-procents 3D-dækning beregnes kun på estimerede rækker. Ligevægtet over de tre verdener var score 158,43, rækkedækning 88,80 %, gennemsnitlig fejl 107,67 og radial 68 %-dækning 0,0906 %. Fast sigma 0,5 er stærkt overkonfident. Tre tidligere udforskede verdener er et begrænset grundlag for generalisering.",
    )


def add_score_slide(document, page, uno):
    add_slide_frame(
        document,
        page,
        uno,
        "Trin 15 · Følg scorebidragene",
        "Få hændelser kan dominere en gevinst",
        "Kilde: score-attribution i udviklingsverdenerne 0004 og 0005.",
        16,
    )
    add_text(document, page, uno, "VERDEN 0004", 2.0, 3.0, 6.0, 0.55, 14, "muted", True)
    add_text(document, page, uno, "Samlet gevinst", 2.0, 4.0, 5.3, 0.65, 18, "navy", True)
    add_rectangle(document, page, uno, 8.0, 4.05, 16.0 * (95.81 / 160), 0.72, "blue_pale")
    add_rectangle(document, page, uno, 8.0, 4.05, 16.0 * (88.69 / 160), 0.72, "blue")
    add_text(document, page, uno, "+95,81", 25.0, 4.0, 3.5, 0.7, 19, "blue", True)
    add_text(document, page, uno, "Én hændelse", 2.0, 5.05, 5.3, 0.65, 18, "navy", True)
    add_rectangle(document, page, uno, 8.0, 5.1, 16.0 * (88.69 / 160), 0.72, "teal")
    add_text(document, page, uno, "+88,69 af +95,81", 23.8, 5.05, 8.0, 0.7, 16, "teal", True)

    add_text(document, page, uno, "VERDEN 0005 · ÉT SKIB, TO TIDSPUNKTER", 2.0, 7.15, 20.0, 0.55, 14, "muted", True)
    center = 17.2
    add_rectangle(document, page, uno, 2.8, 9.3, 28.0, 0.035, "muted")
    add_text(document, page, uno, "−67,69 ved t = 204", 9.3, 8.55, 7.5, 0.6, 15, "coral", True)
    add_text(document, page, uno, "+143,61 ved t = 367", 18.0, 8.55, 8.0, 0.6, 15, "green", True)
    add_rectangle(document, page, uno, center - 6.77, 9.85, 6.77, 0.68, "coral")
    add_rectangle(document, page, uno, center, 9.85, 14.36, 0.68, "green")
    add_text(document, page, uno, "Netto: +104,84", 2.0, 11.05, 12.0, 0.6, 19, "navy", True)
    add_takeaway(
        document,
        page,
        uno,
        "Forbehold",
        "En scoregevinst koncentreret på få tidspunkter er ikke robust ruteevidens.",
    )
    set_notes(
        page,
        "Sammenligningen er et udviklingseksperiment, ikke en uafhængig sluttest. I verden 0004 kom 88,69 af den samlede scoregevinst på 95,81 fra skib 00002 ved tid 461, hvor 11 passagerer deler estimatet. I verden 0005 gav skib 00001 ved tid 367 et bidrag på +143,61, mens tid 204 bidrog med −67,69; nettogevinsten var 104,84. Fordi passagererne har fælles position, bør disse træf ikke tælles som uafhængige beviser. Score kan stige, selv om gennemsnitsfejlen bliver dårligere. Negative bidrag er forskelle mellem modellers scorer, ikke negative enkeltscorer.",
    )


def add_gap_slide(document, page, uno):
    add_slide_frame(
        document,
        page,
        uno,
        "Trin 16 · Lær af en fejl",
        "Et informationshul i verden 0008",
        "Kilde: skib 00003; facit bruges kun til efterfølgende diagnose.",
        17,
    )
    add_text(document, page, uno, "OFFENTLIGE GRUPPEDATA", 2.0, 3.1, 9.0, 0.5, 13, "muted", True)
    add_rectangle(document, page, uno, 3.2, 5.0, 27.0, 0.055, "line")
    add_rectangle(document, page, uno, 7.0, 4.54, 14.0, 0.92, "orange_pale")
    add_rectangle(document, page, uno, 2.9, 4.72, 0.5, 0.5, "teal")
    add_rectangle(document, page, uno, 29.95, 4.72, 0.5, 0.5, "teal")
    add_text(document, page, uno, "t = 25\nLOC", 1.9, 5.45, 3.3, 1.15, 16, "navy", True)
    add_text(document, page, uno, "Ingen gruppe-LOC eller NEA\ni mellemrummet", 8.0, 4.62, 12.0, 0.72, 16, "orange", True)
    add_text(document, page, uno, "t = 77\nLOC", 28.5, 5.45, 3.5, 1.15, 16, "navy", True)

    add_text(document, page, uno, "FACIT · KUN EFTERFØLGENDE", 2.0, 7.45, 11.0, 0.48, 13, "muted", True)
    add_rectangle(document, page, uno, 2.8, 9.0, 28.0, 0.045, "line")
    add_rectangle(document, page, uno, 7.1, 8.63, 13.6, 0.78, "pale")
    add_text(document, page, uno, "t ≈ 33–58 · bevægelse omkring et lokalt område", 7.45, 8.73, 13.0, 0.55, 14, "teal", True)
    add_text(document, page, uno, "Carry-forward sprang ca. 752 enheder ved t = 77.", 2.0, 10.1, 25.0, 0.68, 18, "ink")
    add_takeaway(
        document,
        page,
        uno,
        "Læring",
        "Manglende direkte evidens er ikke bevis for, at intet kan udledes.",
    )
    set_notes(
        page,
        "Her ser vi på skib 00003 i verden 0008. Gruppen havde en LOC ved tid 25 og den næste ved tid 77, uden gruppe-LOC eller gruppe-NEA i mellemrummet. Facit viser efterfølgende et område omkring koordinaterne (145, 950, 600) i tiden cirka 33–58. Punkterne bevæger sig mellem nærliggende destinationer; det er ikke en påstand om, at skibet stod helt stille. Carry-forward-modellen holdt sidste LOC fast og skiftede ved tid 77 omkring 751,7 enheder. Dette spring er et modelartefakt og bryder med den empiriske 100-enheders regel. Manglende direkte evidens viser ikke, at opholdet var umuligt at udlede: bevægelsesbegrænsninger, andre grupper eller andre indirekte metoder kan indsnævre mulighederne. Dette er en efterfølgende diagnose med facit, ikke information til forudsigelsen.",
    )


def add_rate_sparklines(document, page, uno):
    charts = [
        (2.2, "COT · x", "blue"),
        (12.0, "LOC · y", "teal"),
        (21.8, "NEA · z", "coral"),
    ]
    heights = [0.52, 0.40, 0.29, 0.18]
    for x, label, tone in charts:
        add_text(document, page, uno, label, x, 10.78, 2.0, 0.38, 10, tone, True)
        base_y = 11.82
        for index, height in enumerate(heights):
            add_rectangle(document, page, uno, x + 2.2 + index * 0.7, base_y - height, 0.34, height, tone)
        add_rectangle(document, page, uno, x + 2.1, base_y, 3.3, 0.025, "line")
    add_text(document, page, uno, "skematisk", 27.3, 10.78, 4.0, 0.38, 9.5, "muted")


def update_existing_slides(document, pages, uno):
    for page_index in range(1, pages.getCount()):
        page = pages.getByIndex(page_index)
        for shape_index in range(page.getCount()):
            shape = page.getByIndex(shape_index)
            value = shape_text(shape)
            if value.startswith("TRIN ") and len(value) > 24:
                shape.CharFontName = "Georgia"
                shape.CharHeight = 29
                shape.CharColor = COLORS["navy"]
                shape.CharWeight = 150
                break

    cover = pages.getByIndex(0)
    title = find_text(cover, "Rebel Rescue")
    title.setPosition(_position(uno, 2.25, 3.25))
    title.setSize(_size(uno, 19.4, 2.6))
    title.CharFontName = "Georgia"
    title.CharHeight = 52
    title.CharColor = COLORS["blue"]
    title.CharWeight = 150
    cursor = title.createTextCursor()
    cursor.gotoStart(False)
    cursor.gotoEnd(True)
    cursor.CharFontName = "Georgia"
    cursor.CharHeight = 52
    cursor.CharWeight = 150
    cursor.CharColor = COLORS["blue"]
    cursor.gotoEnd(False)
    cursor.goLeft(len("Rescue"), True)
    cursor.CharColor = COLORS["green"]
    subtitle = find_text(cover, "Fra offentlige beskeder til en mulig rekonstruktion")
    subtitle.setPosition(_position(uno, 2.25, 6.25))
    subtitle.setSize(_size(uno, 18.8, 1.25))

    nea_page = pages.getByIndex(6)
    replace_text(
        nea_page,
        "Undersøg NEA som blød regional evidens sammen med LOC og COT.",
        "Vurdér NEA som blød regional evidens, ikke som selvstændig position.",
    )
    rate_page = pages.getByIndex(7)
    add_rate_sparklines(document, rate_page, uno)
    rate_note = rate_page.getNotesPage()
    for index in range(rate_note.getCount()):
        shape = rate_note.getByIndex(index)
        if shape.getShapeType().endswith("NotesShape"):
            shape.setString(
                shape.getString()
                + " Den lille skitse på sliden viser kun den observerede retning i fire positionsbins; den er ikke en tilpasset sandsynlighedskurve eller et estimat af størrelsen."
            )
            break

    plan = pages.getByIndex(12)
    replace_text(plan, "TRIN 13 · PLANLÆG NÆSTE ITERATION", "TRIN 17 · PLANLÆG NÆSTE ITERATION")
    replace_text(
        plan,
        "Afprøv NEA og udsendelsesrater som separate, bløde informationskilder.",
        "Forbedr den afprøvede NEA-model; undersøg udsendelsesrater separat.",
    )
    find_page_number(plan, 14, 18)
    set_notes(
        plan,
        "Foreslået rækkefølge: arbejd videre fra den afprøvede gruppe-LOC- og NEA-baseline, integrér bevægelsesbegrænsninger og mulige destinationer, og undersøg udsendelsesrater som en separat informationskilde. Sammenlign ændringer på hele verdener med særlig opmærksomhed på score, fejl, dækning og kalibrering. Brug nye uafhængige verdener til en endelig evaluering, hvis muligt. Den ukendte verden indeholder ikke facitpositioner, facitskibe eller et stjernekatalog.",
    )
    conclusion = pages.getByIndex(13)
    replace_text(
        conclusion,
        "Uafklaret: rutevalg, nyttig NEA-information og pålidelig usikkerhed.",
        "Uafklaret: rutevalg, robust brug af NEA og pålidelig usikkerhed.",
    )
    find_page_number(conclusion, 15, 19)
    set_notes(
        conclusion,
        "Opsummér forskellen mellem opgavens givne regler, empiriske fund, faktisk testede baselines og endnu uafprøvede idéer. NEA er afprøvet som et blødt signal, men robustheden er uafklaret. Spørgsmål: Hvordan håndterer vi passagerer uden LOC? Hvornår er gruppesammenlægning berettiget? Hvad er forskellen på høj score og troværdig usikkerhed? Udprint slides og eventuelt notesider og relevante kodeudsnit, da samtalen foregår uden elektroniske hjælpemidler.",
    )


def star_map_svg():
    return """<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="760" viewBox="0 0 1000 760">
<g fill="none" stroke-linecap="round">
 <path d="M98 544 C210 458 250 270 398 236 S674 330 862 152" stroke="#d5e0e4" stroke-width="2" stroke-dasharray="5 12"/>
 <path d="M100 545 C238 468 284 328 427 336 S680 446 866 154" stroke="#2f6fed" stroke-width="9"/>
 <path d="M425 335 C510 334 559 363 615 392" stroke="#15966f" stroke-width="7"/>
 <circle cx="425" cy="335" r="78" stroke="#eaf0f5" stroke-width="3"/>
 <circle cx="425" cy="335" r="123" stroke="#eaf0f5" stroke-width="2" stroke-dasharray="3 12"/>
</g>
<g fill="#142d43" opacity=".55">
 <circle cx="160" cy="206" r="4"/><circle cx="263" cy="126" r="3"/><circle cx="743" cy="276" r="4"/>
 <circle cx="779" cy="540" r="3"/><circle cx="321" cy="593" r="4"/><circle cx="559" cy="174" r="3"/>
</g>
<g stroke="#007d79" stroke-width="4" stroke-linecap="round">
 <path d="M98 531v28M84 545h28"/><path d="M850 154v28M836 168h28"/>
</g>
<circle cx="425" cy="335" r="14" fill="#15966f"/>
<circle cx="615" cy="392" r="11" fill="#b45a49"/>
<circle cx="866" cy="154" r="17" fill="#2f6fed"/>
<g font-family="Georgia,serif" font-size="25" fill="#566b79">
 <text x="63" y="605">LOC</text><text x="578" y="444">COT</text><text x="832" y="118">NEA</text>
</g>
<path d="M116 649H878" stroke="#d5e0e4" stroke-width="2"/>
<text x="117" y="699" font-family="Aptos,sans-serif" font-size="18" fill="#566b79">SIGNAL</text>
<text x="790" y="699" font-family="Aptos,sans-serif" font-size="18" fill="#566b79">ESTIMATE</text>
</svg>"""


def _add_new_slides(document, pages, uno):
    builders = [add_nea_slide, add_evaluation_slide, add_score_slide, add_gap_slide]
    for builder in builders:
        pages.insertNewByIndex(pages.getCount())
        page = pages.getByIndex(pages.getCount() - 1)
        builder(document, page, uno)


def _reorder_slides(output):
    draw_page = "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0}page"
    presentation_tag = "{urn:oasis:names:tc:opendocument:xmlns:office:1.0}presentation"
    with zipfile.ZipFile(output, "r") as source:
        content = source.read("content.xml")
        namespaces = dict(
            pair
            for _, pair in ET.iterparse(io.BytesIO(content), events=("start-ns",))
        )
        for prefix, uri in namespaces.items():
            ET.register_namespace(prefix or "", uri)
        root = ET.fromstring(content)
        presentation = root.find(".//" + presentation_tag)
        if presentation is None:
            raise ValueError("Could not find ODP presentation page sequence")
        page_positions = [
            index
            for index, child in enumerate(presentation)
            if child.tag == "{" + draw_page
        ]
        pages = [presentation[index] for index in page_positions]
        if len(pages) != 18:
            raise ValueError(f"Expected 18 ODP pages before ordering, found {len(pages)}")
        ordered = pages[:12] + pages[14:18] + pages[12:14]
        for page in pages:
            presentation.remove(page)
        for position, page in zip(page_positions, ordered):
            presentation.insert(position, page)
        reordered_content = ET.tostring(root, encoding="UTF-8", xml_declaration=True)

        temporary = output.with_suffix(".repacked.odp")
        with zipfile.ZipFile(temporary, "w") as target:
            for item in source.infolist():
                data = reordered_content if item.filename == "content.xml" else source.read(item.filename)
                target.writestr(item, data)
    temporary.replace(output)


def _apply_cover_image(document, page, context, uno):
    add_image(document, page, context, uno, star_map_svg(), 22.0, 1.6, 10.6, 10.4)


def _next_output_path():
    if not OUTPUT.exists():
        return OUTPUT
    version = 2
    while True:
        candidate = OUTPUT.with_name(f"{OUTPUT.stem}_{version}{OUTPUT.suffix}")
        if not candidate.exists():
            return candidate
        version += 1


def build():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Edited ODP source not found: {SOURCE}")
    output = _next_output_path()
    if not (LIBREOFFICE / "soffice.exe").exists():
        raise FileNotFoundError(f"LibreOffice was not found at {LIBREOFFICE}")

    uno, office_process, desktop, context = _launch_office()
    document = None
    try:
        hidden = _property(uno, "Hidden", True)
        source_url = uno.systemPathToFileUrl(str(SOURCE.resolve()))
        document = desktop.loadComponentFromURL(source_url, "_blank", 0, (hidden,))
        pages = document.getDrawPages()
        if pages.getCount() != 14:
            raise ValueError(
                f"Expected the current edited 14-slide ODP, found {pages.getCount()} slides"
            )

        cover = pages.getByIndex(0)
        update_existing_slides(document, pages, uno)
        _apply_cover_image(document, cover, context, uno)
        _add_new_slides(document, pages, uno)

        options = (_property(uno, "FilterName", "impress8"),)
        document.storeAsURL(uno.systemPathToFileUrl(str(output.resolve())), options)
        document.close(True)
        document = None
        _reorder_slides(output)
        print(f"Created {output} from the edited ODP; 18 editable slides with speaker notes.")
    finally:
        if document is not None:
            document.close(True)
        desktop.terminate()
        try:
            office_process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            office_process.terminate()


def main():
    expected_python = LIBREOFFICE / "python.exe"
    if os.environ.get("REBEL_RESCUE_ODP_UNO") != "1":
        environment = os.environ.copy()
        environment["REBEL_RESCUE_ODP_UNO"] = "1"
        subprocess.run(
            [str(expected_python), str(Path(__file__).resolve())],
            check=True,
            env=environment,
        )
        return
    build()


if __name__ == "__main__":
    main()