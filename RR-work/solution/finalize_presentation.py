"""Add the carry/interpolation explanation to saved version 12."""

from __future__ import annotations

import os
import subprocess
import sys
import io
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import odp_deck_builder as deck


FOLDER = Path(__file__).resolve().parent
SOURCE = FOLDER / "Rebel_Rescue_presentation_updated_12.odp"
OUTPUT = deck._next_output_path()
PROJECT_ROOT = FOLDER.parents[1]
VISUALS = PROJECT_ROOT / "solution" / "plots"
STAR_MAP = VISUALS / "stars.png"
SIGNAL_PLOT = VISUALS / "signal_rate_plot.png"
MOVEMENT_PLOT = VISUALS / "movement_rule_plot.png"
CARRY_DIAGRAM = VISUALS / "carry_interpolation.png"


def _text(shape):
    return deck.shape_text(shape)


def _page_has_prefix(page, prefix: str) -> bool:
    return any(
        _text(page.getByIndex(index)).startswith(prefix)
        for index in range(page.getCount())
    )


def _apply_presentation_fonts(pages) -> None:
    for page_index in range(pages.getCount()):
        page = pages.getByIndex(page_index)
        for shape_index in range(page.getCount()):
            shape = page.getByIndex(shape_index)
            text = _text(shape)
            if not text:
                continue
            y = shape.getPosition().Y
            if text == "Rebel Rescue" or (page_index > 0 and 1300 <= y < 2600):
                family = "Georgia"
            else:
                family = "Candara"
            try:
                cursor = shape.createTextCursor()
                cursor.gotoStart(False)
                cursor.gotoEnd(True)
                cursor.CharFontName = family
            except Exception:
                shape.CharFontName = family


def _clear_body(page) -> None:
    for index in reversed(range(page.getCount())):
        shape = page.getByIndex(index)
        position = shape.getPosition()
        if 2600 <= position.Y < 17000:
            page.remove(shape)


def _renumber_footer(page, number: int) -> None:
    for index in range(page.getCount()):
        shape = page.getByIndex(index)
        value = _text(shape)
        if value.isdigit() and shape.getPosition().Y >= 17000:
            shape.setString(f"{number:02}")
            return


def _add_png(document, page, context, uno, image_path, x, y, width, height, description):
    if not image_path.exists():
        raise FileNotFoundError(f"Slide image not found: {image_path}")
    provider = context.ServiceManager.createInstanceWithContext(
        "com.sun.star.graphic.GraphicProvider", context
    )
    graphic = provider.queryGraphic(
        (deck._property(uno, "URL", uno.systemPathToFileUrl(str(image_path.resolve()))),)
    )
    shape = document.createInstance("com.sun.star.drawing.GraphicObjectShape")
    shape.Graphic = graphic
    shape.setPosition(deck._position(uno, x, y))
    shape.setSize(deck._size(uno, width, height))
    shape.Description = description
    page.add(shape)
    return shape


def _add_point(document, page, uno, y, label, content):
    deck.add_text(document, page, uno, label, 2.45, y, 6.0, 0.4, 12, "teal", True)
    deck.add_text(document, page, uno, content, 2.45, y + 0.5, 13.2, 1.18, 17, "ink")


def _update_nea_page(document, page, context, uno) -> None:
    _clear_body(page)
    deck.add_text(document, page, uno, "NEA-BESKED", 2.0, 3.0, 12.5, 0.4, 12, "teal", True)
    deck.add_text(
        document,
        page,
        uno,
        "Nærmeste stjerne,\nikke skibets position",
        2.0,
        3.55,
        12.5,
        1.65,
        25,
        "navy",
        True,
        "Georgia",
    )
    deck.add_text(document, page, uno, "ID-naboer < 50 enheder", 2.0, 5.65, 8.0, 0.42, 14, "muted", True)
    deck.add_text(document, page, uno, "Nabo-ID'er", 2.0, 6.35, 3.5, 0.42, 13, "ink")
    deck.add_rectangle(document, page, uno, 5.65, 6.38, 6.65, 0.4, "blue_pale")
    deck.add_rectangle(document, page, uno, 5.65, 6.38, 6.65 * 0.6749, 0.4, "blue")
    deck.add_text(document, page, uno, "67,49 %", 12.45, 6.3, 2.4, 0.5, 16, "blue", True)
    deck.add_text(document, page, uno, "Tilfældige par", 2.0, 7.25, 3.5, 0.42, 13, "ink")
    deck.add_rectangle(document, page, uno, 5.65, 7.28, 6.65, 0.4, "blue_pale")
    deck.add_rectangle(document, page, uno, 5.65, 7.28, 0.12, 0.4, "coral")
    deck.add_text(document, page, uno, "0,58 %", 12.45, 7.2, 2.4, 0.5, 16, "coral", True)
    deck.add_text(
        document,
        page,
        uno,
        "Stjerne-ID'er er lokale for hver verden; de giver ikke et fælles koordinatopslag.",
        2.0,
        8.45,
        12.6,
        1.5,
        16,
        "ink",
    )
    _add_png(
        document,
        page,
        context,
        uno,
        STAR_MAP,
        15.3,
        2.85,
        17.4,
        10.8,
        "3D star map screenshot of the 4,158-star training catalog in world 0001.",
    )
    deck.add_takeaway(
        document,
        page,
        uno,
        "Modelvalg",
        "Brug ID-nærhed som blød regional evidens sammen med LOC og COT.",
    )


def _update_movement_page(document, page, context, uno) -> None:
    _clear_body(page)
    _add_png(
        document,
        page,
        context,
        uno,
        MOVEMENT_PLOT,
        1.9,
        2.55,
        30.0,
        15.0,
        "Observed ship step lengths against distance to the next truth destination; destination information comes from truth for this pattern check.",
    )
    deck.set_notes(
        page,
        "Plottet sammenligner observeret skridtlængde med afstanden til den næste registrerede destination i ti mærkede verdener. Den røde linje er min(100, resterende afstand); farverne skelner en-route-skridt fra skridt ved destination. Alle 47.942 kontrollerbare skridt matcher reglen inden for 1e-6. Det er en retrospektiv mønsterkontrol: næste destination identificeres fra facit og er ikke kendt direkte i den ukendte verden. Plottet viser derfor den empiriske bevægelsesregel, ikke en færdig public-only ruteestimator.",
    )


def _add_carry_interpolation_page(document, page, context, uno) -> None:
    deck.add_slide_frame(
        document,
        page,
        uno,
        "Trin 10 · To måder at udfylde LOC-huller",
        "Carry-forward og interpolation",
        "Offentlige LOC-observationer i dokumenterede COT-grupper.",
        9,
    )
    _add_png(
        document,
        page,
        context,
        uno,
        CARRY_DIAGRAM,
        1.8,
        2.85,
        30.0,
        11.6,
        "Schematic comparison of carry-forward and linear interpolation between LOC observations.",
    )
    deck.add_takeaway(
        document,
        page,
        uno,
        "Forskellen",
        "Carry ser bagud; interpolation bruger også senere offentlige LOC-beskeder.",
    )
    deck.set_notes(
        page,
        "Begge metoder udfylder manglende tider for en COT-gruppe med LOC-observationer. Carry-forward holder den seneste observerede position fast indtil næste LOC og bruger dermed kun tidligere eller samtidig evidens; den kan overse bevægelse mellem målingerne. Lineær interpolation fordeler ændringen mellem forrige og næste LOC efter tid og ser derfor også på senere offentlige beskeder. Det er en offline rekonstruktion, ikke en online prognose. Før første og efter sidste observation udvides den nærmeste LOC. Diagrammet er skematisk, ikke observerede koordinater.",
    )


def _update_test_page(document, page, uno) -> None:
    _clear_body(page)
    deck.add_rectangle(document, page, uno, 2.0, 3.05, 12.8, 4.7, "blue_pale")
    deck.add_rectangle(document, page, uno, 19.0, 3.05, 12.8, 4.7, "pale")
    deck.add_text(document, page, uno, "UDVIKLING", 2.55, 3.55, 7.0, 0.42, 13, "blue", True)
    deck.add_text(document, page, uno, "0001–0007", 2.55, 4.25, 10.8, 0.85, 30, "navy", True, "Georgia")
    deck.add_text(document, page, uno, "Sammenlign baselines og fastlæg parametre.", 2.55, 5.45, 10.9, 1.0, 17, "ink")
    deck.add_text(document, page, uno, "→", 15.0, 4.45, 2.2, 0.95, 36, "teal", True, align=2)
    deck.add_text(document, page, uno, "EVALUERING", 19.55, 3.55, 7.0, 0.42, 13, "teal", True)
    deck.add_text(document, page, uno, "0008–0010", 19.55, 4.25, 10.8, 0.85, 30, "navy", True, "Georgia")
    deck.add_text(document, page, uno, "Mål hver verden på score, dækning og positionsfejl.", 19.55, 5.45, 10.9, 1.0, 17, "ink")
    deck.add_text(document, page, uno, "VURDÉR USIKKERHED", 2.25, 8.55, 6.0, 0.4, 12, "muted", True)
    measures = [
        (2.25, "SCORE", "Samlet belønning"),
        (9.5, "DÆKNING", "Andel med estimat"),
        (16.75, "3D-FEJL", "Afstand til facit"),
        (24.0, "KALIBRERING", "Usikkerhed mod fejl"),
    ]
    for x, label, description in measures:
        deck.add_text(document, page, uno, label, x, 9.25, 6.2, 0.4, 13, "teal", True)
        deck.add_text(document, page, uno, description, x, 9.85, 6.2, 0.65, 14, "ink")
    deck.add_takeaway(
        document,
        page,
        uno,
        "Princip",
        "Hold hele verdener adskilt, så nærliggende punkter fra samme rute ikke deles.",
    )
    deck.set_notes(
        page,
        "Udviklingsverdenerne 0001–0007 bruges til at sammenligne modeller og fastlægge modelvalg. Resultater fra verdener 0008–0010 vises separat på næste relevante resultatslide; vurder ikke en model ud fra ét tal alene. Rapportér score, dækning, positionsfejl og usikkerhedskalibrering side om side. En verdensopdeling reducerer lækage mellem punkter på samme bane.",
    )


def _remove_score_blindness_caveat(document, page, uno) -> None:
    for index in reversed(range(page.getCount())):
        shape = page.getByIndex(index)
        value = _text(shape)
        position = shape.getPosition()
        size = shape.getSize()
        if value in {
            "FORBEHOLD",
            "Verdener 0008–0010 var tidligere undersøgt; de er ikke en blindtest.",
        }:
            page.remove(shape)
        elif (
            shape.getShapeType().endswith("RectangleShape")
            and position.Y >= 15000
            and size.Width >= 29000
            and size.Height <= 1500
        ):
            page.remove(shape)
    deck.add_rectangle(document, page, uno, 1.95, 15.18, 29.7, 1.38, "blue_pale")
    deck.add_text(document, page, uno, "LÆS TOTALER", 2.35, 15.54, 4.3, 0.48, 12, "teal", True)
    deck.add_text(
        document,
        page,
        uno,
        "Kolonnerne dækker forskelligt antal verdener; sammenlign samme interval.",
        6.75,
        15.38,
        23.8,
        0.9,
        15,
        "navy",
        True,
    )
    deck.set_notes(
        page,
        "Tabellen viser summen af den eksisterende per-world assignment score for hver fast modelkonfiguration; det er ikke én score over sammenlagt truth. Intervallerne indeholder henholdsvis 7, 3 og 10 verdener, så totalsummer på tværs af forskellige kolonner bør ikke sammenlignes som gennemsnit. Modelkonfigurationerne bruger de usikkerheder, der står i modelnavnene. Den nærliggende NEA-model bruger sin star-ID-prior fra verdenerne 0001–0007.",
    )


def _update_rate_page(document, page, context, uno) -> None:
    _clear_body(page)
    _add_png(
        document,
        page,
        context,
        uno,
        SIGNAL_PLOT,
        3.2,
        3.1,
        27.3,
        14.0,
        "Measured per-rebel-normalized message rates by position bin across ten labeled worlds.",
    )
    deck.set_notes(
        page,
        "Plottet viser det verdensbalancerede gennemsnit af hver rebels udsendelsesrate i fire positionbins på den relevante akse: COT efter x, LOC efter y og NEA efter z. Først normaliseres hver rebels bins mod egen gennemsnitsrate; derefter gennemsnittes profilerne på tværs af de ti mærkede verdener. Værdierne er beskrivende, ikke en tilpasset sandsynlighedsfunktion. Alle tre profiler falder mod større koordinater, men det viser ikke alene kausalitet eller uafhængighed fra andre variable. Ingen tydelig fælles monoton tidstrend blev set i de første tidsintervaller.",
    )


def _rewrite_score_page(document, page, uno) -> None:
    _clear_body(page)
    deck.replace_text(
        page,
        "Er høj score det samme som troværdig usikkerhed?",
        "En tæt træffer kan dominere mange misses",
    )
    for index in range(page.getCount()):
        shape = page.getByIndex(index)
        if _text(shape).startswith("Kilde:"):
            shape.setString("Kilde: scoring.py; to fejlbidrag med samme usikkerhed σ = 0,5.")
            break

    deck.add_text(
        document,
        page,
        uno,
        "Scoringsreglen påvirker, hvilken løsning der vinder.",
        2.0,
        2.85,
        28.8,
        0.65,
        19,
        "ink",
        True,
    )
    scenarios = [
        (2.0, "LØSNING A", "Fejlafstande: 2 + 2", "Gennemsnitsfejl: 2,0", 0.3408, "blue"),
        (17.15, "LØSNING B", "Fejlafstande: 0 + 5", "Gennemsnitsfejl: 2,5", 507.949, "teal"),
    ]
    max_score = 507.949
    card_width = 14.7
    for x, label, errors, mean_error, score, color in scenarios:
        deck.add_rectangle(document, page, uno, x, 3.8, card_width, 7.6, "gray")
        deck.add_text(document, page, uno, label, x + 0.45, 4.2, 5.0, 0.45, 12, color, True)
        deck.add_text(document, page, uno, errors, x + 0.45, 5.0, 13.6, 0.7, 19, "navy", True)
        deck.add_text(document, page, uno, mean_error, x + 0.45, 6.0, 13.5, 0.55, 15, "muted")
        deck.add_text(document, page, uno, "Scorebidrag", x + 0.45, 7.05, 4.0, 0.45, 13, "muted", True)
        deck.add_rectangle(document, page, uno, x + 0.45, 7.8, 12.8, 0.82, "pale")
        bar_width = max(0.14, 12.8 * score / max_score)
        deck.add_rectangle(document, page, uno, x + 0.45, 7.8, bar_width, 0.82, color)
        deck.add_text(document, page, uno, f"{score:.3f}".replace(".", ","), x + 0.45, 8.9, 8.0, 0.65, 20, color, True)

    deck.add_text(
        document,
        page,
        uno,
        "Løsning B har større gennemsnitsfejl, men scorer langt højere.",
        2.0,
        12.0,
        28.8,
        0.7,
        18,
        "navy",
        True,
    )
    deck.add_takeaway(
        document,
        page,
        uno,
        "Konsekvens",
        "Nære træf belønnes kraftigt; store misses bidrager næsten nul, ikke negativt.",
        fill="orange_pale",
        label_color="orange",
    )
    deck.set_notes(
        page,
        "Den 3D-isotrope Gaussian score for en række er 1000 / ((2π)^(3/2) σ^3) · exp(-d²/(2σ²)). Ved σ=0,5 giver to fejlafstande på 2 og 2 tilsammen cirka 0,3408 i rækkebidrag; fejlafstande på 0 og 5 giver cirka 507,949. Løsning B har altså større gennemsnitsafstand (2,5 mod 2,0), men meget højere score på grund af ét næsten perfekt træf. Store fejl er ikke negative bidrag; deres eksponentialled bliver blot næsten nul. De viste tal er illustrative scorebidrag for to rækker, før den samlede score divideres med rebelantallet. Derfor kan en anden scoringsregel føre til et andet modelvalg.",
    )


def _add_score_sums(document, page, uno, step_number: int, page_number: int) -> None:
    deck.add_slide_frame(
        document,
        page,
        uno,
        f"Trin {step_number} · Samlet score",
        "Summerede scores på tværs af verdener",
        "Eksisterende modelscorer · faste modelopsætninger",
        page_number,
    )
    deck.add_text(
        document,
        page,
        uno,
        "Hver celle er summen af verdensscore i det viste interval.",
        2.0,
        2.72,
        28.5,
        0.55,
        16,
        "muted",
    )

    headers = ["Model", "0001–0007", "0008–0010", "0001–0010"]
    rows = [
        ["LOC carry (σ=1.0)", "163.230076", "83.811358", "247.041435"],
        ["LOC interpolation (σ=0.25)", "225.938251", "125.947891", "351.886142"],
        ["COT carry (σ=0.5)", "954.304551", "474.962732", "1,429.267283"],
        ["COT interpolation (σ=0.5)", "923.719457", "343.484346", "1,267.203803"],
        ["COT nearest (σ=0.5)", "897.108545", "377.162632", "1,274.271177"],
        ["COT + NEA regions (σ=0.5)", "923.718964", "410.581246", "1,334.300209"],
        ["Nearby NEA + COT carry (σ=0.5)", "1,131.062066", "475.303637", "1,606.365704"],
    ]
    starts = [2.0, 12.25, 18.7, 25.0]
    widths = [9.9, 6.1, 6.1, 6.7]
    header_y = 3.55
    deck.add_rectangle(document, page, uno, 1.85, header_y - 0.08, 29.95, 1.05, "navy")
    for column, heading in enumerate(headers):
        deck.add_text(
            document,
            page,
            uno,
            heading,
            starts[column],
            header_y + 0.1,
            widths[column],
            0.62,
            14,
            "white",
            True,
        )
    for row_index, row in enumerate(rows):
        y = 4.67 + row_index * 1.23
        deck.add_rectangle(
            document,
            page,
            uno,
            1.85,
            y,
            29.95,
            1.02,
            "pale" if row_index % 2 == 0 else "gray",
        )
        for column, value in enumerate(row):
            deck.add_text(
                document,
                page,
                uno,
                value,
                starts[column],
                y + 0.18,
                widths[column],
                0.63,
                13 if column == 0 else 14,
                "teal" if column == 3 else "navy",
                column == 3 or column == 0,
            )
    deck.add_text(
        document,
        page,
        uno,
        "Modelernes usikkerheder er som angivet i navnene; score summeres efter verdensscoring.",
        2.0,
        13.65,
        28.5,
        0.55,
        13,
        "muted",
    )
    deck.add_takeaway(
        document,
        page,
        uno,
        "Forbehold",
        "Verdener 0008–0010 var tidligere undersøgt; de er ikke en blindtest.",
        fill="orange_pale",
        label_color="orange",
    )
    deck.set_notes(
        page,
        "Tabellen summerer den eksisterende per-world assignment score for hver fast modelkonfiguration; det er ikke én score over sammenlagt truth. Verdenerne 0001–0007 er development-sættet. Verdenerne 0008–0010 indgår i det viste retrospektive interval, men var allerede tidligere undersøgt og er ikke en pristine blindtest. Modelkonfigurationerne bruger de usikkerheder, der står i modelnavnene. Den nærliggende NEA-model bruger sin star-ID-prior fra verdener 0001–0007. Brug ikke totalsummen som erstatning for uafhængig evaluering.",
    )


def _reorder_score_summary(output: Path) -> None:
    drawing_page_tag = "{urn:oasis:names:tc:opendocument:xmlns:drawing:1.0}page"
    presentation_tag = "{urn:oasis:names:tc:opendocument:xmlns:office:1.0}presentation"
    with zipfile.ZipFile(output, "r") as source:
        content = source.read("content.xml")
        namespaces = dict(
            pair for _, pair in ET.iterparse(io.BytesIO(content), events=("start-ns",))
        )
        for prefix, uri in namespaces.items():
            ET.register_namespace(prefix or "", uri)
        root = ET.fromstring(content)
        presentation = root.find(".//" + presentation_tag)
        if presentation is None:
            raise ValueError("Could not find ODP presentation page sequence")
        positions = [
            index for index, item in enumerate(presentation)
            if item.tag == drawing_page_tag
        ]
        pages = [presentation[index] for index in positions]
        if len(pages) != 14:
            raise ValueError(f"Expected 14 pages before score-summary ordering, found {len(pages)}")
        # Place the appended score summary after the retained analysis slides.
        ordered = pages[:11] + [pages[13]] + pages[11:13]
        for page in pages:
            presentation.remove(page)
        for position, page in zip(positions, ordered):
            presentation.insert(position, page)
        rewritten = ET.tostring(root, encoding="UTF-8", xml_declaration=True)
        temporary = output.with_suffix(".repacked.odp")
        with zipfile.ZipFile(temporary, "w") as target:
            for item in source.infolist():
                data = rewritten if item.filename == "content.xml" else source.read(item.filename)
                target.writestr(item, data)
    temporary.replace(output)


def _reorder_carry_slide(output: Path) -> None:
    drawing_page_tag = "{urn:oasis:names:tc:opendocument:xmlns:drawing:1.0}page"
    presentation_tag = "{urn:oasis:names:tc:opendocument:xmlns:office:1.0}presentation"
    with zipfile.ZipFile(output, "r") as source:
        content = source.read("content.xml")
        namespaces = dict(
            pair for _, pair in ET.iterparse(io.BytesIO(content), events=("start-ns",))
        )
        for prefix, uri in namespaces.items():
            ET.register_namespace(prefix or "", uri)
        root = ET.fromstring(content)
        presentation = root.find(".//" + presentation_tag)
        if presentation is None:
            raise ValueError("Could not find ODP presentation page sequence")
        positions = [
            index for index, item in enumerate(presentation)
            if item.tag == drawing_page_tag
        ]
        pages = [presentation[index] for index in positions]
        if len(pages) != 14:
            raise ValueError(f"Expected 14 pages before carry-slide ordering, found {len(pages)}")
        ordered = pages[:8] + [pages[13]] + pages[8:13]
        for page in pages:
            presentation.remove(page)
        for position, page in zip(positions, ordered):
            presentation.insert(position, page)
        rewritten = ET.tostring(root, encoding="UTF-8", xml_declaration=True)
        temporary = output.with_suffix(".repacked.odp")
        with zipfile.ZipFile(temporary, "w") as target:
            for item in source.infolist():
                data = rewritten if item.filename == "content.xml" else source.read(item.filename)
                target.writestr(item, data)
    temporary.replace(output)


def _set_last_page_number(page, number: int) -> None:
    for index in range(page.getCount()):
        shape = page.getByIndex(index)
        value = _text(shape)
        if value.isdigit() and shape.getPosition().Y >= 17000:
            shape.setString(f"{number:02}")
            return


def _append_next_steps(document, page, uno):
    deck.add_slide_frame(
        document,
        page,
        uno,
        "Trin 17 · Næste iteration",
        "Fra kandidat til mere robust model",
        "Næste forsøg — ikke dokumenterede forbedringer endnu.",
        15,
    )
    points = [
        "Indarbejd bevægelsesgrænsen uden at forudsætte den skjulte destination.",
        "Brug NEA som lokal støtte; udled ikke koordinater direkte fra stjerne-ID'er.",
        "Håndtér grupper og rebeller uden LOC med eksplicitte alternative hypoteser.",
        "Kalibrér usikkerhed på uafhængige verdener og rapportér dækning sammen med score.",
    ]
    for i, point in enumerate(points):
        y = 2.9 + i * 2.35
        deck.add_rectangle(document, page, uno, 2.05, y + 0.22, 0.12, 0.12, "teal")
        deck.add_text(document, page, uno, point, 2.55, y, 28.7, 1.28, 19, "ink")
    deck.add_takeaway(
        document,
        page,
        uno,
        "Mål",
        "Sammenlign én ændring ad gangen på hele verdener, og afslut med ny blind evaluering.",
    )
    deck.set_notes(
        page,
        "Vælg destinationer som skjulte hypoteser, der kan afprøves mod LOC, COT, NEA og bevægelsesbegrænsningen. Den empiriske 100-enhedsregel kræver kendskab til næste destination, så den kan ikke bruges som en simpel fremadskrivning uden at inferere mål. Bevar separate COT-komponenter, medmindre ny evidens retfærdiggør sammenlægning. Fastlæg usikkerhedsmetoden på development data og brug nye, urørte verdener til endelig scoring. De tre tidligere undersøgte evalueringsverdener er ikke en pristine blindtest.",
    )


def _append_conclusion(document, page, uno):
    deck.add_slide_frame(
        document,
        page,
        uno,
        "Afrunding",
        "Struktur først — derefter usikkerhed",
        "Oplæg til samtale · En kandidatmodel, ikke en færdig løsning.",
        16,
    )
    items = [
        ("GIVET", "Rebeller forlader ikke deres skib; COT kan forbinde medrejsende."),
        ("FUNDET", "Bevægelse følger en 100-enhedsregel mod skjulte destinationer; signalrater varierer med position."),
        ("AFPRØVET", "LOC/COT giver dækning; NEA-ID-nærhed kan være et svagt regionalt signal."),
        ("ÅBENT", "Rutevalg, robuste forudsigelser ved lange huller og troværdig usikkerhed."),
    ]
    for i, (label, detail) in enumerate(items):
        y = 2.65 + i * 2.3
        color = "teal" if i < 3 else "orange"
        deck.add_text(document, page, uno, label, 2.1, y + 0.12, 3.8, 0.48, 13, color, True)
        deck.add_text(document, page, uno, detail, 6.0, y, 25.8, 1.1, 18, "navy", i == 3)
    deck.add_takeaway(
        document,
        page,
        uno,
        "Konklusion",
        "Vi har en forklarlig baseline og konkrete næste tests — ikke en valideret løsning.",
    )
    deck.set_notes(
        page,
        "Afslut med at skelne mellem regler givet i opgaven, mønstre målt i mærkede verdener, resultater fra konkrete baselines og hypoteser, der mangler test. COT-resultatsliden er bevidst taget ud; henvis derfor ikke til en detaljeret COT-scoretabel her. Den nye NEA-analyse og modeltest skal fortolkes med de viste forbehold. Invitation til samtale: Hvilken ny evidens ville mest øge tilliden til kandidatmodellen?",
    )


def build() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(f"Saved user source not found: {SOURCE}")
    if not all(path.exists() for path in (STAR_MAP, SIGNAL_PLOT, MOVEMENT_PLOT, CARRY_DIAGRAM)):
        raise FileNotFoundError(
            "Generate the star, signal, movement, and carry/interpolation plots first"
        )

    output = deck._next_output_path()
    uno, office_process, desktop, context = deck._launch_office()
    document = None
    try:
        properties = (
            deck._property(uno, "Hidden", True),
            deck._property(uno, "ReadOnly", True),
        )
        document = desktop.loadComponentFromURL(
            uno.systemPathToFileUrl(str(SOURCE.resolve())), "_blank", 0, properties
        )
        pages = document.getDrawPages()
        if pages.getCount() != 13:
            raise ValueError(f"Expected saved version 12 with 13 slides, found {pages.getCount()}")
        _apply_presentation_fonts(pages)

        movement_page = pages.getByIndex(4)
        nea_page = pages.getByIndex(5)
        test_page = pages.getByIndex(8)
        if not _page_has_prefix(movement_page, "TRIN 5"):
            raise ValueError("TRIN 5 movement page not found at expected position")
        if not _page_has_prefix(nea_page, "TRIN 7"):
            raise ValueError("TRIN 7 NEA page not found at expected position")
        if not _page_has_prefix(test_page, "TRIN 10"):
            raise ValueError("TRIN 10 testing page not found at expected position")
        if not _page_has_prefix(pages.getByIndex(10), "TRIN 14"):
            raise ValueError("TRIN 14 score-summary page not found at expected position")

        _update_movement_page(document, movement_page, context, uno)
        _update_nea_page(document, nea_page, context, uno)
        _update_test_page(document, test_page, uno)
        deck.replace_text(test_page, "TRIN 10 · TEST TILGANGEN", "TRIN 11 · TEST TILGANGEN")

        pages.insertNewByIndex(pages.getCount())
        carry_page = pages.getByIndex(pages.getCount() - 1)
        _add_carry_interpolation_page(document, carry_page, context, uno)

        for index in range(1, 8):
            _set_last_page_number(pages.getByIndex(index), index + 1)
        _set_last_page_number(carry_page, 9)
        _set_last_page_number(test_page, 10)
        _set_last_page_number(pages.getByIndex(9), 11)
        _set_last_page_number(pages.getByIndex(10), 12)
        _set_last_page_number(pages.getByIndex(11), 13)
        _set_last_page_number(pages.getByIndex(12), 14)

        if pages.getCount() != 14:
            raise ValueError(f"Expected 14 slides with carry/interpolation page, found {pages.getCount()}")
        options = (deck._property(uno, "FilterName", "impress8"),)
        document.storeAsURL(uno.systemPathToFileUrl(str(output.resolve())), options)
        document.close(True)
        document = None
        _reorder_carry_slide(output)
        print(f"Created {output} from saved version 12; 14 slides, with source preserved.")
    finally:
        if document is not None:
            document.close(True)
        desktop.terminate()
        try:
            office_process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            office_process.terminate()


def main() -> None:
    expected_python = deck.LIBREOFFICE / "python.exe"
    if os.environ.get("REBEL_RESCUE_ODP_FINALIZE") != "1":
        environment = os.environ.copy()
        environment["REBEL_RESCUE_ODP_FINALIZE"] = "1"
        subprocess.run(
            [str(expected_python), str(Path(__file__).resolve())],
            check=True,
            env=environment,
        )
        return
    build()


if __name__ == "__main__":
    main()