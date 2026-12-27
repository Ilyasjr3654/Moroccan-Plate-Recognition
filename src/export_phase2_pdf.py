"""Crée une explication partageable de la phase 2 avec les métriques mesurées."""

import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, Frame, Image, PageTemplate, Paragraph, Preformatted,
    Spacer, Table, TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results" / "phase2"
DEST = ROOT / "output" / "pdf" / "ALPR_marocain_phase_2_explication.pdf"
FONT = Path("C:/Windows/Fonts")
pdfmetrics.registerFont(TTFont("DejaVu", str(FONT / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVuBold", str(FONT / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVuBold")

NAVY = colors.HexColor("#17324D")
TEAL = colors.HexColor("#087F8C")
PALE = colors.HexColor("#EAF3F5")
GRAY = colors.HexColor("#506070")
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="TitleX", fontName="DejaVuBold", fontSize=21,
                          leading=27, textColor=NAVY, spaceAfter=12))
styles.add(ParagraphStyle(name="Deck", fontName="DejaVu", fontSize=10.5,
                          leading=16, textColor=GRAY, spaceAfter=16))
styles.add(ParagraphStyle(name="H1X", fontName="DejaVuBold", fontSize=13.5,
                          leading=18, textColor=NAVY, spaceBefore=10,
                          spaceAfter=5, keepWithNext=True))
styles.add(ParagraphStyle(name="H2X", fontName="DejaVuBold", fontSize=10.5,
                          leading=14, textColor=TEAL, spaceBefore=8,
                          spaceAfter=5, keepWithNext=True))
styles.add(ParagraphStyle(name="BodyX", fontName="DejaVu", fontSize=9,
                          leading=13, spaceAfter=5))
styles.add(ParagraphStyle(name="SmallX", fontName="DejaVu", fontSize=7.4,
                          leading=11, textColor=GRAY, spaceAfter=5))
styles.add(ParagraphStyle(name="CellX", fontName="DejaVu", fontSize=7.7, leading=10.5))
styles.add(ParagraphStyle(name="CellHeadX", fontName="DejaVuBold", fontSize=7.7,
                          leading=10.5, textColor=colors.white))
styles.add(ParagraphStyle(name="CodeX", fontName="Courier", fontSize=7.5,
                          leading=10.5, backColor=PALE, leftIndent=7,
                          borderPadding=6, spaceAfter=9))
styles.add(ParagraphStyle(name="CaptionX", fontName="DejaVu", fontSize=7.7,
                          leading=11.5, textColor=GRAY, alignment=TA_CENTER,
                          spaceAfter=10))


def main() -> None:
    metrics = json.loads((RESULT / "grouped_v2_metrics.json").read_text(encoding="utf-8"))
    with (RESULT / "grouped_v2" / "results.csv").open(newline="", encoding="utf-8") as stream:
        epochs = list(csv.DictReader(stream))
    if len(epochs) != metrics["requested_epochs"]:
        raise ValueError("Le journal d'entraînement et les métriques ne concordent pas")
    best_epoch = max(epochs, key=lambda row: float(row["metrics/mAP50-95(B)"]))
    story = []

    def p(text: str, style: str = "BodyX") -> None:
        story.append(Paragraph(text, styles[style]))

    def h(text: str) -> None:
        p(text, "H1X")

    def sub(text: str) -> None:
        p(text, "H2X")

    def code(text: str) -> None:
        story.append(Preformatted(text, styles["CodeX"]))

    def table(headers, rows, widths) -> None:
        data = [[Paragraph(escape(str(v)), styles["CellHeadX"]) for v in headers]]
        data.extend([[Paragraph(escape(str(v)), styles["CellX"]) for v in row] for row in rows])
        obj = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        obj.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.extend([obj, Spacer(1, 6)])

    def figure(path: Path, width: float, caption: str) -> None:
        with PILImage.open(path) as source:
            iw, ih = source.size
        story.append(Image(str(path), width=width, height=width * ih / iw))
        p(caption, "CaptionX")

    p("Détection des plaques marocaines", "TitleX")
    p("Guide explicatif de la phase 2  ·  Vision Artificielle  ·  EMSI, 5e année IA & Data",
      "Deck")
    p("La phase 1 a vérifié les images et transformé les contours Roboflow en boîtes YOLO. "
      "La phase 2 entraîne un réseau à localiser une plaque dans une nouvelle image. "
      "Ce document présente la méthode et les chiffres issus de l'exécution réelle sur le poste du projet.")

    h("1. Le résultat attendu")
    p("Le détecteur reçoit une image de véhicule. Pour chaque plaque trouvée, il fournit un "
      "rectangle en pixels, la classe <b>License-Plate</b> et un score de confiance. "
      "Le programme peut dessiner ce rectangle et enregistrer la plaque recadrée. "
      "La lecture des chiffres et lettres arabes fera l'objet des phases suivantes.")
    code("Image du véhicule  ->  YOLOv8n  ->  boîte + confiance  ->  recadrage")

    h("2. Pourquoi YOLOv8n et les poids préentraînés ?")
    p("YOLOv8 effectue la détection d'objets. La variante <b>n</b>, dite nano, est compacte et "
      "convient à une première expérimentation sur la RTX 4060 de 8 Gio. Le fichier initial "
      "<b>yolov8n.pt</b> contient des poids préentraînés. L'entraînement les adapte à la classe "
      "unique de notre dataset, <b>0 = License-Plate</b>. Cette adaptation s'appelle "
      "l'<b>apprentissage par transfert</b>.")
    p("Les poids sont les paramètres numériques internes du réseau. Pendant l'entraînement, "
      "ils sont ajustés pour rapprocher les rectangles prédits des annotations. "
      "Le modèle final est conservé dans <b>models/plate_yolov8n_grouped_v2.pt</b> et utilisé par défaut dans l'application.")

    h("3. Données et paramètres utilisés")
    table(["Lot", "Images", "Plaques", "Rôle"], [
        ["Train groupé", "3 180", "3 180", "Ajuster les poids"],
        ["Validation groupée", "331", "331", "Choisir le checkpoint"],
        ["Test groupé", "166", "166", "Mesure finale"],
    ], [4*cm, 2.2*cm, 2.3*cm, 8.5*cm])
    p("Le fichier <b>data/detection/grouped_v2/data.yaml</b> regroupe les variantes d'une source, "
      "les familles de trames vidéo et les images très similaires. Les images de test ne servent "
      "pas à l'ajustement des poids. Le manifeste confirme qu'aucun groupe ne traverse les splits.")
    table(["Paramètre", "Valeur", "Pourquoi"], [
        ["Modèle initial", "YOLOv8n préentraîné", "Réutiliser des caractéristiques visuelles apprises"],
        ["Résolution", "640 × 640 px", "Identique à l'export des images"],
        ["Batch", "8 images", "Adapté à la mémoire de la RTX 4060"],
        ["Époques", "20 maximum, 20 réalisées", "Passages complets sur l'entraînement"],
        ["Patience", "6", "Arrêt si la validation ne progresse plus"],
        ["Graine / chargement", "42 / workers=0", "Reproductibilité et stabilité sous Windows"],
        ["Calcul", "CUDA, GPU 0", "Accélération par la RTX 4060"],
    ], [4.1*cm, 5.2*cm, 7.7*cm])

    h("4. Comment apprend le réseau ?")
    p("Un <b>batch</b> est un lot d'images traité avant une mise à jour des poids. "
      "Avec 3 180 images et 8 images par lot, une époque contient 398 lots. "
      "Une <b>époque</b> correspond à un passage sur l'ensemble d'entraînement. "
      "Les 20 époques représentent environ 7 960 traitements de lots.")
    p("À chaque lot, YOLO prédit des boîtes, les compare aux annotations et calcule une "
      "<b>perte</b> (loss). PyTorch calcule les gradients, puis l'optimiseur modifie les poids. "
      "Le journal distingue <b>box_loss</b> pour la position des rectangles, "
      "<b>cls_loss</b> pour la classe et <b>dfl_loss</b> pour la précision des bords. "
      "Une baisse de perte sur le train doit être interprétée avec la validation.")
    figure(RESULT / "train" / "results.png", 16.7*cm,
           "Courbes produites pendant les 20 époques. Elles proviennent du journal réel d'entraînement.")
    duration = float(epochs[-1]["time"])
    p(f"La durée des époques enregistrée est de {duration:,.2f} secondes, "
      f"soit environ {duration / 60:.1f} minutes. La meilleure mAP50-95 pendant l'entraînement apparaît à "
      f"l'époque {best_epoch['epoch']}. Ultralytics a conservé le checkpoint <b>best.pt</b>, "
      "qui a été copié dans le dossier <b>models/</b>.")

    h("5. Comprendre les mesures de détection")
    sub("Chevauchement et catégories d'erreurs")
    p("L'<b>IoU</b> compare une boîte prédite à une boîte annotée. Elle vaut l'aire de leur "
      "intersection divisée par l'aire de leur union. Une valeur de 1 signifie que les deux "
      "boîtes coïncident. Un <b>vrai positif</b> correspond à une détection appariée à une "
      "annotation selon le seuil choisi. Un <b>faux positif</b> est une prédiction sans "
      "appariement. Un <b>faux négatif</b> est une plaque annotée non retrouvée.")
    code("IoU = aire(intersection) / aire(union)\n"
         "Précision = VP / (VP + FP)\n"
         "Rappel    = VP / (VP + FN)")
    p("La <b>précision</b> indique la part de détections correctes parmi celles produites. "
      "Le <b>rappel</b> indique la part de plaques annotées retrouvées. "
      "La <b>mAP50</b> résume la courbe précision-rappel avec un seuil IoU de 0,50. "
      "La <b>mAP75</b> utilise 0,75. La <b>mAP50-95</b> agrège les seuils de 0,50 à 0,95. "
      "Elle évalue plus finement la qualité de localisation.")

    h("6. Résultats réellement mesurés")
    def pct(x):
        return f"{100 * x:.2f} %".replace(".", ",")
    rows = []
    for label, key, images in [("Validation groupée", "validation", 331),
                               ("Test groupé", "test", 166)]:
        item = metrics[key]
        rows.append([label, images, pct(item["precision"]), pct(item["recall"]),
                     pct(item["map50"]), pct(item["map75"]), pct(item["map50_95"])])
    table(["Lot", "Images", "Précision", "Rappel", "mAP50", "mAP75", "mAP50-95"],
          rows, [4.1*cm, 1.6*cm, 2.5*cm, 2.1*cm, 2.2*cm, 2.1*cm, 2.4*cm])
    p("Ce sont les mesures d'Ultralytics après rechargement du checkpoint sélectionné. "
      "La valeur de rappel de 100 % sur ce test décrit cet ensemble et les paramètres "
      "d'évaluation. Elle ne garantit pas de retrouver chaque plaque d'une autre collection. "
      "Les chiffres évaluent seulement la <b>localisation</b>, pas la lecture du numéro.")

    h("7. Détecter et recadrer une plaque")
    p("Le script <b>src/detection.py</b> charge le checkpoint et reçoit une image OpenCV. "
      "Pour chaque plaque, il retourne <b>x1, y1, x2, y2</b>, la confiance et une copie "
      "de la région de l'image. Les coins sont bornés aux dimensions de l'image.")
    code("plaque = image[y1:y2, x1:x2]\n"
         ".\\.venv\\Scripts\\python.exe -m src.detection \"chemin\\voiture.jpg\"")
    figure(RESULT / "prediction_grouped_v2.jpg", 7.5*cm,
           "Exemple réel sur la photo de démonstration voiture_07. "
           "La boîte jaune indique la région utilisée pour le recadrage.")
    p("La confiance sert à ordonner et filtrer les détections. Elle ne représente pas une "
      "probabilité garantie que les caractères seront correctement lus.")

    h("8. Limites et suite du projet")
    p("Les résultats sont élevés. Le regroupement empêche les familles connues de traverser "
      "les lots, mais les hashes perceptuels restent approximatifs. Une évaluation sur des "
      "images collectées indépendamment serait utile pour estimer la généralisation réelle.")
    p("La phase 3 améliorera les plaques recadrées. La phase 4 séparera les caractères. "
      "La phase 5 lira les chiffres et les lettres arabes. Pour mesurer cette lecture, "
      "il faudra des transcriptions de référence vérifiées.")
    sub("Questions possibles à la soutenance")
    for question, answer in [
        ("Pourquoi des poids préentraînés ?", "Ils donnent un point de départ pour adapter le réseau au dataset de plaques."),
        ("Quelle différence entre batch et époque ?", "Le batch est un petit lot d'images. L'époque parcourt tout le train."),
        ("Pourquoi conserver best.pt ?", "Il correspond au checkpoint retenu selon la validation."),
        ("Que mesure la mAP50-95 ?", "La précision moyenne de détection à plusieurs seuils de chevauchement."),
        ("La phase 2 lit-elle le numéro ?", "Non. Elle localise et recadre la plaque pour les phases suivantes."),
    ]:
        p(f"<b>{escape(question)}</b> {escape(answer)}")
    p("Sources techniques : https://docs.ultralytics.com/modes/train ; "
      "https://docs.ultralytics.com/modes/val. "
      "Données et mesures locales : results/phase2/grouped_v2_metrics.json et "
      "results/phase2/grouped_v2/results.csv.",
      "SmallX")

    def decorate(canvas, doc):
        canvas.saveState()
        width, height = doc.pagesize
        canvas.setStrokeColor(colors.HexColor("#D9E5E8"))
        canvas.line(1.6*cm, height-1.45*cm, width-1.6*cm, height-1.45*cm)
        canvas.setFont("DejaVu", 7.4)
        canvas.setFillColor(GRAY)
        canvas.drawString(1.6*cm, height-1.25*cm, "ALPR marocain  |  Phase 2")
        canvas.drawRightString(width-1.6*cm, 1.1*cm, f"Page {doc.page}")
        canvas.restoreState()

    DEST.parent.mkdir(parents=True, exist_ok=True)
    doc = BaseDocTemplate(str(DEST), pagesize=(21*cm, 29.7*cm),
                          leftMargin=1.7*cm, rightMargin=1.7*cm,
                          topMargin=1.65*cm, bottomMargin=1.35*cm,
                          title="ALPR marocain - Explication de la phase 2",
                          author="Projet Vision Artificielle - EMSI")
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height,
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates(PageTemplate(id="main", frames=[frame], onPage=decorate))
    doc.build(story)
    print(DEST)


if __name__ == "__main__":
    main()
