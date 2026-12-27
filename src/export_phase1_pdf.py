"""Génère un support pédagogique autonome sur la phase 1 du projet ALPR."""

from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    BaseDocTemplate, Frame, Image, KeepTogether, PageTemplate, Paragraph,
    Preformatted, Spacer, Table, TableStyle,
)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "output" / "pdf" / "ALPR_marocain_phase_1_explication.pdf"
FIG = ROOT / "results" / "phase1"
FONT = Path("C:/Windows/Fonts")
pdfmetrics.registerFont(TTFont("DejaVu", str(FONT / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVuBold", str(FONT / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVuBold")

NAVY = colors.HexColor("#17324D")
TEAL = colors.HexColor("#087F8C")
PALE = colors.HexColor("#EAF3F5")
GRAY = colors.HexColor("#506070")

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="TitleX", fontName="DejaVuBold", fontSize=21, leading=28,
                          textColor=NAVY, spaceAfter=12))
styles.add(ParagraphStyle(name="Deck", fontName="DejaVu", fontSize=11, leading=17,
                          textColor=GRAY, spaceAfter=18))
styles.add(ParagraphStyle(name="H1X", fontName="DejaVuBold", fontSize=14, leading=19,
                          textColor=NAVY, spaceBefore=16, spaceAfter=8, keepWithNext=True))
styles.add(ParagraphStyle(name="H2X", fontName="DejaVuBold", fontSize=10.5, leading=15,
                          textColor=TEAL, spaceBefore=10, spaceAfter=5, keepWithNext=True))
styles.add(ParagraphStyle(name="BodyX", fontName="DejaVu", fontSize=9.1, leading=14,
                          spaceAfter=7))
styles.add(ParagraphStyle(name="SmallX", fontName="DejaVu", fontSize=7.5, leading=11,
                          textColor=GRAY, spaceAfter=6))
styles.add(ParagraphStyle(name="CellX", fontName="DejaVu", fontSize=8, leading=11))
styles.add(ParagraphStyle(name="CellHeadX", fontName="DejaVuBold", fontSize=8,
                          leading=11, textColor=colors.white))
styles.add(ParagraphStyle(name="CodeX", fontName="Courier", fontSize=8, leading=11,
                          backColor=PALE, leftIndent=9, rightIndent=9,
                          borderPadding=7, spaceBefore=4, spaceAfter=9))
styles.add(ParagraphStyle(name="CaptionX", fontName="DejaVu", fontSize=8,
                          leading=12, textColor=GRAY, alignment=TA_CENTER, spaceAfter=12))

story = []


def p(text, style="BodyX"):
    story.append(Paragraph(text, styles[style]))


def h(text):
    p(text, "H1X")


def sub(text):
    p(text, "H2X")


def code(text):
    story.append(Preformatted(text, styles["CodeX"]))


def table(headers, rows, widths=None):
    data = [[Paragraph(escape(str(x)), styles["CellHeadX"]) for x in headers]]
    data += [[Paragraph(escape(str(x)), styles["CellX"]) for x in row] for row in rows]
    obj = Table(data, colWidths=widths, hAlign="LEFT", repeatRows=1)
    obj.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LINEBELOW", (0, -1), (-1, -1), .5, colors.HexColor("#CCDCE1")),
    ]))
    story.append(obj)
    story.append(Spacer(1, 7))


def figure(name, width, caption):
    source = FIG / name
    from PIL import Image as PILImage
    with PILImage.open(source) as source_image:
        iw, ih = source_image.size
    image = Image(str(source), width=width, height=width * ih / iw)
    story.append(image)
    p(caption, "CaptionX")


p("Reconnaissance des plaques marocaines", "TitleX")
p("Guide explicatif de la phase 1  ·  Projet de Vision Artificielle  ·  EMSI, 5e année IA & Data",
  "Deck")
p("Ce document explique les choix réalisés, les vérifications exécutées et les résultats observés "
  "sur l’export Moroccan License Plate v1 de Roboflow. Il permet à un membre de l’équipe de reprendre "
  "le projet dans VS Code. Les chiffres proviennent des données réelles. Aucun modèle n’a encore été entraîné.")

h("1. Le problème à résoudre")
p("Un système ALPR reçoit une image de véhicule et doit retourner le numéro de sa plaque. "
  "Le pipeline prévu comporte la localisation de la plaque, son recadrage et son amélioration, "
  "la segmentation des caractères, puis la reconnaissance des chiffres et lettres arabes. "
  "YOLOv8 servira à la localisation. OpenCV servira au traitement d’image. "
  "Un OCR ou un classifieur de caractères sera étudié ensuite.")
table(["Étape", "Question", "Livrable attendu"], [
    ["Détection", "Où est la plaque ?", "Rectangle, classe et score de confiance"],
    ["Segmentation", "Où sont les caractères ?", "Régions des caractères ordonnées"],
    ["Reconnaissance", "Que lisent les caractères ?", "Numéro reconstruit"],
], [3.5*cm, 5.3*cm, 8.2*cm])
p("La phase 1 prépare les images et les annotations. Elle ne produit donc aucun score de détection "
  "ou de reconnaissance.")

h("2. L’environnement de travail")
p("Le poste vérifié possède Windows 11, Python 3.12.10, un AMD Ryzen 5 7500F, environ "
  "31,5 Gio de RAM utilisable et une NVIDIA RTX 4060 avec 8 Gio de mémoire graphique. "
  "Un environnement virtuel <b>.venv</b> isole les dépendances du projet. "
  "Le fichier <b>requirements.txt</b> fixe les versions utilisées.")
table(["Composant", "Version vérifiée", "Rôle"], [
    ["PyTorch / torchvision", "2.9.1+cu128 / 0.24.1+cu128", "Calcul neuronal et opérations de vision"],
    ["Ultralytics", "8.3.239", "Chargement des données et futur entraînement YOLOv8"],
    ["OpenCV / NumPy", "4.12.0 / 2.2.6", "Lecture d’images et calculs sur les pixels"],
    ["Matplotlib / Streamlit", "3.10.8 / 1.52.2", "Graphiques / future interface"],
], [4.4*cm, 4.5*cm, 8.1*cm])
p("CUDA désigne l’interface de calcul sur les GPU NVIDIA. PyTorch a exécuté sur "
  "<b>cuda:0</b> un produit matriciel et une suppression de boîtes redondantes (NMS). "
  "Cela valide le fonctionnement pratique du GPU. Le programme de diagnostic essaie CUDA, "
  "puis MPS sur Mac compatible, puis le CPU.")
code("py -3.12 -m venv .venv\n"
     ".\\.venv\\Scripts\\python.exe -m src.check_environment")

h("3. Le dataset et sa vérification")
p("L’archive fournie contient 3 740 JPEG en 640 × 640 pixels, 3 740 fichiers TXT "
  "d’annotations, un YAML et deux textes de Roboflow, soit 7 483 fichiers. "
  "Le dossier déjà extrait a été comparé octet par octet au ZIP. L’original est conservé "
  "dans <b>data/detection/roboflow/</b> et une copie adaptée à la détection se trouve dans "
  "<b>data/detection/{train,valid,test}/</b>.")
table(["Lot", "Images", "Plaques annotées", "Rôle"], [
    ["Train", "3 273", "3 285", "Apprentissage des poids"],
    ["Validation", "311", "313", "Choix du modèle et des paramètres"],
    ["Test", "156", "156", "Évaluation finale"],
    ["Total", "3 740", "3 754", "8 images avec plusieurs plaques"],
], [3*cm, 2.8*cm, 3.8*cm, 7.4*cm])
p("Chaque image a un TXT correspondant. Les 3 740 JPEG ont été décodés. Les polygones "
  "ont des coordonnées finies dans [0, 1] et une aire non nulle. Aucun fichier d’annotation "
  "vide, manquant ou orphelin n’a été trouvé. Ces contrôles ne prouvent pas que toute plaque "
  "visible est annotée, ni que chaque contour est dessiné parfaitement.")

h("4. Pourquoi convertir les annotations ?")
p("Les TXT de cet export décrivent le <b>contour polygonal de la plaque entière</b>. "
  "Une ligne suit le schéma <b>0 x1 y1 x2 y2 ...</b>. La classe 0 correspond à "
  "<b>License-Plate</b>. Pour la tâche de détection, les fichiers dérivés suivent le format "
  "YOLO <b>0 xc yc w h</b>. Les valeurs sont normalisées entre 0 et 1.")
code("xmin = min(x des sommets)     xmax = max(x des sommets)\n"
     "ymin = min(y des sommets)     ymax = max(y des sommets)\n"
     "xc = (xmin + xmax) / 2        w = xmax - xmin\n"
     "yc = (ymin + ymax) / 2        h = ymax - ymin")
p("Le rectangle obtenu est aligné avec les axes de l’image. Il contient tous les sommets du "
  "contour. Pour une plaque inclinée, il comprend aussi un peu d’arrière-plan. "
  "La conversion des 3 754 annotations a été vérifiée par le calcul inverse des coins. "
  "Les polygones d’origine restent disponibles pour une future correction d’orientation.")
figure("annotations.png", 17*cm,
       "Six images réelles. Cyan : contour Roboflow. Jaune : rectangle calculé pour la détection.")
p("La segmentation fournie concerne la <b>plaque entière</b>. L’extraction de chaque chiffre "
  "ou lettre correspond à une autre étape, prévue dans la phase 4.")

h("5. Ce que révèle l’exploration")
p("Il y a 3 732 images avec une plaque annotée, 5 avec deux plaques et 3 avec quatre plaques. "
  "Le futur pipeline devra donc gérer plusieurs résultats sur une même image. "
  "La largeur médiane d’un rectangle est de <b>236,67 px</b>, sa hauteur médiane est de "
  "<b>55,61 px</b> et sa surface médiane couvre <b>3,33 %</b> de l’image. "
  "<b>452 plaques, soit 12,04 %</b>, ont moins de 32 px de hauteur.")
figure("distribution.png", 16.2*cm,
       "Distribution des images, tailles et centres des plaques calculée sur les 3 754 annotations.")
p("Les petites plaques représentent un défi pour l’OCR. Les caractères perdent des détails "
  "qu’un simple agrandissement ne peut pas recréer. La carte de chaleur montre aussi une "
  "concentration des centres près du milieu de l’image. Ce biais potentiel devra être gardé "
  "à l’esprit lors de l’évaluation.")

h("6. Variantes d’images et indépendance des lots")
p("La documentation Roboflow mentionne une orientation automatique, un étirement à 640 × 640, "
  "des cisaillements jusqu’à ±10° et des changements d’exposition jusqu’à ±14 %. "
  "Les 3 273 images de train correspondent à <b>1 091 noms sources</b> avec trois variantes "
  "chacun. Le nombre de fichiers surestime donc la diversité des prises de vue.")
p("Une fuite de données survient lorsqu’une même scène ou une scène presque identique apparaît "
  "dans l’entraînement et dans l’évaluation. Les 3 740 empreintes SHA-256 sont uniques, "
  "mais cette vérification ne détecte que les doublons binaires. Une recherche perceptuelle "
  "a été ajoutée. Elle réduit l’image en gris à 32 × 32, calcule sa transformée en cosinus "
  "discrète, conserve 63 coefficients de basse fréquence et compare les empreintes par "
  "distance de Hamming.")
p("Au seuil exploratoire de 6 bits, <b>19 paires candidates</b> ont été relevées entre lots. "
  "L’inspection visuelle en confirme plusieurs comme des scènes quasi identiques. "
  "De plus, <b>20 préfixes vidéo sur 45</b> apparaissent dans plusieurs lots. "
  "Le regroupement vidéo est déduit des noms de fichiers.")
figure("similar_pairs.jpg", 13.1*cm,
       "Exemples de paires entre lots. Certaines montrent clairement la même scène ou le même véhicule.")

h("7. La configuration filtrée")
p("Le projet fournit deux YAML. <b>data.yaml</b> charge les lots Roboflow tels quels. "
  "<b>filtered.yaml</b> utilise des listes d’images conservées pour limiter les rapprochements "
  "détectés. Le test de 156 images est conservé. La variante filtrée écarte 105 images de "
  "train et 2 de validation, sans effacer les originaux.")
table(["Configuration", "Train images / boîtes", "Validation images / boîtes", "Test images / boîtes"], [
    ["Originale", "3 273 / 3 285", "311 / 313", "156 / 156"],
    ["Filtrée", "3 168 / 3 180", "309 / 311", "156 / 156"],
    ["Groupée v2", "3 180 / 3 180", "331 / 331", "166 / 166"],
], [3*cm, 4.6*cm, 5.3*cm, 4.1*cm])
p("Un audit ultérieur a détecté 23 groupes présents dans plusieurs lots d’origine en reliant "
  "les noms source, les familles vidéo et les empreintes perceptuelles. Le jeu groupé v2 a "
  "réuni ces variantes et supprimé les doublons vérifiés des lots d’évaluation. C’est ce jeu "
  "qui a servi au réentraînement du détecteur. Les hashes perceptuels peuvent omettre des "
  "scènes proches ou signaler des images différentes; un test externe indépendant reste utile.")

h("8. Fichiers, reproduction et suite")
p("Les scripts fonctionnels sont <b>prepare_dataset.py</b> pour l’extraction et la conversion, "
  "<b>explore_dataset.py</b> pour les statistiques et les figures, <b>check_splits.py</b> pour "
  "la ressemblance entre lots, et <b>check_environment.py</b> pour la pile Python et CUDA. "
  "Les modules de détection, prétraitement, segmentation, reconnaissance et interface "
  "sont réservés aux prochaines phases.")
code(".\\.venv\\Scripts\\python.exe -m src.prepare_dataset\n"
     ".\\.venv\\Scripts\\python.exe -m src.explore_dataset\n"
     ".\\.venv\\Scripts\\python.exe -m src.check_splits\n"
     ".\\.venv\\Scripts\\python.exe -m src.check_environment\n"
     ".\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v")
p("Ultralytics a chargé les configurations d’origine et filtrée avec les effectifs attendus. "
  "Les tests Python de la phase 1 ont réussi. Le détecteur a ensuite été entraîné sur le lot "
  "groupé v2 et évalué sur sa validation et son test avec précision, rappel, IoU et mAP. "
  "La lecture du numéro nécessite une évaluation "
  "distincte et des transcriptions de référence vérifiées.")

h("Questions possibles pour la soutenance")
for question, answer in [
    ("Pourquoi trois lots ?", "Train apprend les poids, validation guide les choix, test sert à l’évaluation finale."),
    ("Qu’est-ce qu’une boîte normalisée ?", "Un rectangle dont centre et dimensions sont exprimés en proportion de l’image."),
    ("Pourquoi garder les polygones ?", "Ils contiennent la forme et l’inclinaison de la plaque et permettent de régénérer les boîtes."),
    ("Que signifie la fuite de données ?", "Une scène présente dans plusieurs lots peut gonfler les performances estimées."),
    ("Peut-on déjà mesurer l’OCR ?", "Non. Le dataset localise les plaques mais ne fournit pas les transcriptions de leurs caractères."),
]:
    p(f"<b>{escape(question)}</b> {escape(answer)}")

p("Source des données : Moroccan License Plate, Roboflow, v1, export du 26 mars 2024, "
  "licence déclarée CC BY 4.0. "
  "https://universe.roboflow.com/opticoversight-alpr/moroccan-license-plate/dataset/1",
  "SmallX")


def decorate(canvas, doc):
    canvas.saveState()
    w, h = doc.pagesize
    canvas.setStrokeColor(colors.HexColor("#D9E5E8"))
    canvas.line(1.6*cm, h-1.45*cm, w-1.6*cm, h-1.45*cm)
    canvas.setFont("DejaVu", 7.4)
    canvas.setFillColor(GRAY)
    canvas.drawString(1.6*cm, h-1.25*cm, "ALPR marocain  |  Phase 1")
    canvas.drawRightString(w-1.6*cm, 1.1*cm, f"Page {doc.page}")
    canvas.restoreState()


def main():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    doc = BaseDocTemplate(str(DEST), pagesize=(21*cm, 29.7*cm),
                          leftMargin=1.7*cm, rightMargin=1.7*cm,
                          topMargin=1.75*cm, bottomMargin=1.55*cm,
                          title="ALPR marocain - Explication de la phase 1",
                          author="Projet Vision Artificielle - EMSI")
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height,
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates(PageTemplate(id="main", frames=[frame], onPage=decorate))
    doc.build(story)
    print(DEST)


if __name__ == "__main__":
    main()
