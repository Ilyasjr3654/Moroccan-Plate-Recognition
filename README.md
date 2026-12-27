# Détection et reconnaissance des plaques marocaines

## Phase 5 - Reconnaissance OCR

### Version du 23 décembre 2026

## État OCR courant (23 décembre 2026)

La file `data/recognition/annotation_queue.csv` contient 213 plaques `verified`, 37 `unreadable` et aucune `pending`. Le corpus est reconstruit depuis les annotations sources : 257 plaques d'entraînement et 13 plaques de contrôle distinctes. Les nouvelles transcriptions ont été relues visuellement par une seule personne; elles restent provisoires. Une ligne a été classée `unreadable` car elle semblait contenir six chiffres; le format civil ordinaire limite le numéro à cinq chiffres ([arrêté marocain n° 2711-10](https://www.sgg.gov.ma/BO/bo_fr/2010/bo_5878-bis_fr.pdf#page=102)).

Le dernier essai CRNN entraîné depuis zéro sur CUDA, `models/plate_crnn_v6.pt`, a obtenu **0/13 lecture exacte** et **85,71 % d'erreur par caractère**. Il n'est pas utilisé dans l'application. Le moteur actif combine maintenant PP-OCRv5, deux checkpoints YOLO de caractères affinés sur les plaques du projet et EasyOCR. La lecture reste une proposition à confirmer visuellement.

### Amélioration OCR avec YOLO caractères (22 décembre 2026)

Un [checkpoint YOLOv8s de caractères publié par Siinlab](https://github.com/siinlab/moroccan-anpr/tree/develop/models/ocr-model) a été récupéré sous `models/siinlab_ocr_candidate.pt` (22 491 822 octets, empreinte Git `45d5f19bd7974ee4e3fe0779301b4466f8309cda`). Ses 17 classes sont dix chiffres et sept catégories de lettres; la [table de conversion du dépôt source](https://github.com/siinlab/moroccan-anpr/blob/develop/src/utils.py) est reprise dans `src/recognition_yolo_chars.py`. Le modèle externe n'a pas été entraîné dans ce projet. Son jeu d'entraînement exact n'est pas disponible pour audit; un recouvrement avec nos images ne peut donc pas être exclu.

Le choix du moteur a été fixé à partir des 213 crops de développement : **PP-OCRv5 si ses trois champs sont valides**, sinon **YOLO caractères si sa séquence possède le format attendu**, sinon **EasyOCR**. Les sorties complètes divergentes déclenchent `needs_review`. Les scores internes de ces moteurs ne sont pas des probabilités calibrées de lecture correcte.

| Mesure | PP-OCRv5 + EasyOCR | Hybride avec YOLO public | Hybride avec v1 seul | Hybride v1 + v2 | Hybride avec correction, actif |
|---|---:|---:|---:|---:|---:|
| Validation avec recadrage YOLO, lectures exactes (13 plaques) | 10/13 | 12/13 | 13/13 | 13/13 | **13/13** |
| Validation avec recadrage YOLO, erreur par caractère | 10,20 % | 3,06 % | 0 % | 0 % | **0 %** |
| Contrôle groupé réutilisé, lectures exactes (20 plaques lisibles) | 7/20 | 12/20 | 15/20 | 16/20 | **18/20** |
| Contrôle groupé réutilisé, erreur par caractère | 32,24 % | 16,45 % | 8,55 % | 7,89 % | **1,32 %** |

Sur les 213 crops de développement, le YOLO public seul lisait exactement 108 plaques et l'hybride public 133. Ces données ont ensuite servi à sélectionner les exemples d'affinage : leurs scores ne sont plus des estimations indépendantes pour le modèle affiné.

### Affinage du détecteur de caractères (23 décembre 2026)

`src/prepare_character_finetune.py` rapproche les **213 transcriptions de plaques vérifiées** des boîtes de caractères produites par le modèle public. Il garde 149 crops quand chaque caractère peut être associé à une boîte avec au plus une correction : 108 séquences exactes, 30 avec une boîte surnuméraire retirée et 11 avec une classe corrigée. Les 64 alignements incertains sont exclus. Les **boîtes sont des pseudo-annotations issues du modèle**, et non des boîtes tracées manuellement; les textes ont été relus une fois. Le split par groupes contient 119 plaques d'entraînement et 30 de validation, sans groupe partagé. Les 20 plaques du test groupé ne participent pas à cette préparation.

`src/train_character_finetune.py` repart du checkpoint Siinlab et affine YOLOv8s sur ces 119 crops, en taille 640 et lot de 8 sur CUDA si disponible, avec petites variations géométriques et photométriques. L'entraînement demandé pour 35 époques s'est arrêté après 15 par arrêt anticipé; le meilleur checkpoint vient de l'époque 7 et se trouve dans `models/plate_chars_finetune_v1.pt`. La mAP calculée sur les 30 pseudo-annotations décrit surtout l'accord avec les boîtes générées : elle ne valide pas à elle seule la lecture des plaques.

Sur les **30 plaques de validation interne**, le YOLO public seul donne 23/30 lectures exactes et 3,13 % d'erreur par caractère; le YOLO affiné seul donne 25/30 et 6,25 %. Le nombre de lectures exactes progresse, mais certaines erreurs sont plus longues. Cette petite validation a servi aux choix de modèle. Les 13 plaques de validation du pipeline avaient déjà été utilisées pour comparer des méthodes, donc leur 13/13 n'est pas une garantie de généralisation.

### Second lecteur et secours (23 décembre 2026)

`src/prepare_character_finetune_v2.py` réutilise les 119 plaques d'entraînement et les **30 plaques de validation inchangées** de la version v1. Sur les 64 crops auparavant écartés, il ajoute **46** plaques d'entraînement dont les boîtes proposées par v1 peuvent être alignées prudemment avec la transcription. Les 18 autres sont écartées : 13 alignements incertains et 5 groupes réservés hors de l'entraînement. Le nouveau jeu contient **165 plaques d'entraînement et 30 de validation**. Aucun groupe de ces splits ne rejoint les 25 groupes du contrôle local. Ces nouvelles boîtes restent des pseudo-annotations, sans tracé manuel indépendant.

Le checkpoint `models/plate_chars_finetune_v2.pt` repart de v1 avec un taux d'apprentissage initial de 0,0002. L'entraînement s'est arrêté après 15 époques sur 25 demandées; la meilleure époque selon la mAP50–95 des pseudo-boîtes est la 7. YOLO v2 seul passe à **26/30** lectures exactes et **2,23 %** d'erreur par caractère sur la validation interne, contre 25/30 et 6,25 % pour v1. En revanche, sur les 13 crops de contrôle, v2 seul recule de 12/13 à **11/13**. Il ne remplace donc pas v1.

Le mode hybride de l'application conserve **v1 en priorité**. Il calcule aussi v2, mais ne sélectionne sa lecture que si la séquence de caractères v1 ne respecte pas la structure de plaque attendue; si les deux lectures complètes divergent, il demande une vérification. Sur les 13 plaques avec recadrage YOLO, cet ensemble garde **13/13** lectures exactes. Sur le contrôle groupé, il corrige une plaque supplémentaire (`19600 | ب | 40`) et passe de 15/20 à **16/20**. Quatre lectures restent fausses. Le rapport de l'ensemble est `results/phase6/grouped_test_ocr_ensemble_v1_v2.json`.

### Correction d'un caractère surnuméraire (23 décembre 2026)

Sur une photo testée dans Streamlit, la plaque visible est `18923 | أ | 10`, mais le pipeline affichait `1892 | أ | 10`. Le diagnostic sur la photo originale a trouvé : Paddle sans lecture valide, YOLO v1 `18923أأ10`, YOLO v2 `108923أ10`, puis EasyOCR `1892أ10` sélectionné par repli. Les deux détecteurs YOLO avaient reconnu les bons caractères et ajouté chacun un faux caractère. `src/recognition_yolo_chars.py` retire désormais **un seul** caractère détecté en trop lorsque sa suppression rend la structure complète, que sa confiance est au plus 0,8 et qu'elle est inférieure d'au moins 0,1 aux autres suppressions possibles. Sur cette photo, les deux lecteurs proposent alors `18923 | أ | 10` et le pipeline affiche cette lecture.

Sur les 13 plaques de validation avec recadrage YOLO, le pipeline reste à **13/13**. Sur le contrôle groupé déjà réutilisé, deux lectures supplémentaires deviennent exactes, aucune lecture exacte n'est perdue et le total passe de 16/20 à **18/20**; l'erreur par caractère passe de 7,89 % à **1,32 %**. Deux lectures restent fausses. Les nouveaux rapports sont `results/phase6/grouped_v2_ensemble_repair_validation.json` et `results/phase6/grouped_test_ocr_ensemble_repair.json`. Ce contrôle n'est pas un test aveugle indépendant, puisqu'il a été consulté lors des versions précédentes.

Le contrôle est dans `data/recognition/grouped_test/` : 25 groupes absents des corpus OCR locaux, tirés du split groupé `test`, 20 transcriptions lisibles et 5 `unreadable`. Les références ont été lues une fois sur les boîtes YOLO réelles, sans utiliser l'OCR. Le détecteur retrouve les 20 plaques lisibles à IoU ≥ 0,5. **Ce contrôle a déjà été consulté pour comparer les versions précédentes** : son 16/20 est un contrôle de régression réutilisé, pas une estimation aveugle de généralisation. Sa taille et l'absence de seconde annotation limitent aussi sa précision. La séparation est vérifiée par rapport à **nos** données d'entraînement; elle ne peut pas être garantie par rapport au checkpoint Siinlab faute de liste de ses images d'entraînement.

Commandes de reproduction (après préparation du split groupé et de `data/recognition/annotation_queue.csv`) :

```powershell
.\.venv\Scripts\python.exe -m src.evaluate_yolo_characters --model models/siinlab_ocr_candidate.pt --output results/phase5/siinlab_yolo_chars_dev.json
.\.venv\Scripts\python.exe -m src.prepare_character_finetune
.\.venv\Scripts\python.exe -m src.train_character_finetune
.\.venv\Scripts\python.exe -m src.evaluate_yolo_characters --model models/siinlab_ocr_candidate.pt --manifest data/recognition/character_finetune_v1/manifest.csv --split val --output results/phase5/character_finetune_val_baseline.json
.\.venv\Scripts\python.exe -m src.evaluate_yolo_characters --model models/plate_chars_finetune_v1.pt --manifest data/recognition/character_finetune_v1/manifest.csv --split val --output results/phase5/character_finetune_val_v1.json
.\.venv\Scripts\python.exe -m src.compare_character_hybrid
.\.venv\Scripts\python.exe -m src.evaluate_yolo_characters --model models/plate_chars_finetune_v1.pt --output results/phase5/character_finetune_dev_all_v1.json
.\.venv\Scripts\python.exe -m src.prepare_character_finetune_v2
.\.venv\Scripts\python.exe -m src.train_character_finetune --data data/recognition/character_finetune_v2/data.yaml --initial-model models/plate_chars_finetune_v1.pt --checkpoint models/plate_chars_finetune_v2.pt --report results/phase5/character_finetune_v2_training.json --name v2 --epochs 25 --batch 8 --lr0 0.0002
.\.venv\Scripts\python.exe -m src.evaluate_yolo_characters --model models/plate_chars_finetune_v2.pt --manifest data/recognition/character_finetune_v2/manifest.csv --split val --output results/phase5/character_finetune_val_v2.json
.\.venv\Scripts\python.exe -m src.evaluate_ocr_grouped_test --output results/phase6/grouped_test_ocr.json
.\.venv\Scripts\python.exe -m src.evaluate_grouped_pipeline --yolo-characters --secondary-character-model models/plate_chars_finetune_v2.pt --output results/phase6/grouped_v2_ensemble_repair_validation.json
.\.venv\Scripts\python.exe -m src.evaluate_ocr_grouped_test --yolo-characters --secondary-character-model models/plate_chars_finetune_v2.pt --output results/phase6/grouped_test_ocr_ensemble_repair.json
```

Les rapports sont dans `results/phase5/character_finetune_selection.json`, `results/phase5/character_finetune_v2_selection.json`, les deux rapports d'entraînement et `results/phase6/`. Sur un autre poste, placer le [checkpoint public](https://github.com/siinlab/moroccan-anpr/blob/develop/models/ocr-model/best.pt) sous `models/siinlab_ocr_candidate.pt`, puis exécuter les commandes ci-dessus dans l'ordre. Pour lancer l'application, il faut `models/plate_chars_finetune_v1.pt` et `models/plate_yolov8n_grouped_v2.pt`; `models/plate_chars_finetune_v2.pt` active le secours. Les poids et les données d'entraînement ne sont pas suivis par Git. Si le checkpoint OCR v1 manque, l'interface propose PP-OCRv5 ou EasyOCR selon les dépendances disponibles.

Une comparaison exploratoire enregistrée avant la normalisation de l'alif sur les 213 crops vérifiés donne :

| Lecteur sur la file OCR relue | Lectures exactes | Couverture | Erreur par caractère |
|---|---:|---:|---:|
| Pipeline Streamlit, PP-OCRv5 avec repli EasyOCR | 76/213 (35,68 %) | 100 % | 27,98 % |
| PP-OCRv5, lecture stricte des trois champs | 54/213 (25,35 %) | 27,23 % | 72,83 % |
| EasyOCR, meilleure variante des quatre | 38/213 (17,84 %) | 100 % | 31,82 % |

La couverture PP-OCRv5 est faible, car cette comparaison n'enregistre que les lectures dont les trois champs passent les contrôles de format. Les sorties vides comptent comme incorrectes. Le pipeline a accepté PP-OCRv5 sur 58 plaques et utilisé EasyOCR en repli sur les 155 autres. Cette file est plus large que le petit contrôle de 13 plaques, mais elle n'a pas de seconde annotation indépendante. Le rapport détaillé est `results/phase5/reviewed_corpus_engines.json`; la commande est `python -m src.evaluate_ocr_corpus`.

Les essais CRNN v3, v4, v5 et v6 restent à **0/13** sur le contrôle. Leur perte d'entraînement ne prouve donc pas une bonne reconnaissance. Aucun de ces checkpoints n'est branché dans l'application.

### Convention de transcription de la lettre alif

Les références du projet écrivent la première lettre de série `أ`. Les OCR peuvent produire `ا`, `آ` ou `إ` pour ce même champ visuel. `src/recognition.py` convertit ces trois variantes en `أ` uniquement lorsqu'elles occupent la position centrale d'une plaque simple avec deux groupes de chiffres. Le texte brut du modèle reste conservé dans `normalized_text`. Il s'agit d'une convention de transcription de ce corpus, pas d'une équivalence juridique universelle : [l'annexe officielle](https://www.sgg.gov.ma/Portals/1/lois/A_2711.10_Ar.pdf?ver=UN_YtbUEHGuBgv9sbXikBQ%3D%3D#page=41) emploie aussi l'alif sans hamza.

Le recalcul des sorties déjà enregistrées porte le pipeline de **76 à 80/213 lectures exactes** et l'erreur par caractère de **27,98 % à 27,11 %**, sans lecture exacte perdue. Sur les 13 plaques de validation, une lecture supplémentaire devient exacte : **10/13** et **10,20 %** d'erreur par caractère. Cette dernière mesure a été confirmée par une nouvelle exécution du pipeline complet. Les commandes et le détail sont dans `src/evaluate_letter_normalization.py`, `results/phase5/letter_normalization.json` et `results/phase6/grouped_v2_evaluation.json`.

### Essai de variantes de champs PP-OCRv5

Un essai hors production réexécute PP-OCRv5 sur les champs invalides après agrandissement, CLAHE, bord blanc et binarisation Otsu. L'évaluation passe par les crops prédits par YOLO sur les 13 plaques de contrôle : 13/13 détections associées, mais les lectures exactes passent de 9/13 à 8/13. Le taux d'erreur par caractère baisse de 12,24 % à 11,22 %. Comme une plaque initialement exacte devient fausse et que l'échantillon est petit, ces variantes ne sont pas activées dans l'application.

Le rapport `results/phase5/holdout/paddle_variants_yolo.json` est historique et a été calculé avec `models/plate_yolov8n.pt`. Pour le reproduire avec ce checkpoint, lancer `python -m src.evaluate_paddle_field_variants --model models/plate_yolov8n.pt`. Sans `--model`, le script utilise le détecteur groupé de l'application.

### Comparaison champ par champ PP-OCRv5 / EasyOCR

Une autre expérience historique garde les champs déjà reconnus par PP-OCRv5 et remplace seulement un champ quand sa confiance atteint le seuil retenu. Le seuil a été choisi sur les 213 crops de développement : 0,95 donne 79/213 lectures exactes et 26,99 % d'erreur par caractère, contre 76/213 et 27,98 % pour le pipeline de l'époque. Sur le holdout de 13 plaques avec crops YOLO, le résultat baisse à 8/13 lectures exactes et 13,27 % d'erreur, contre 9/13 et 12,24 % pour ce pipeline. Le seul changement de sortie du holdout transforme la plaque exacte `22215 | أ | 73` en `22215 | أ | 3`.

Le seuil ne généralise donc pas assez pour une intégration. Le rapport `results/phase5/fieldwise_hybrid_experiment.json` est historique et provient de `models/plate_yolov8n.pt`. On peut le reproduire avec `python -m src.evaluate_fieldwise_hybrid --model models/plate_yolov8n.pt`. Sans `--model`, l'expérience utilise le détecteur groupé actif. Elle ne modifie pas l'application.

### Jeux de données OCR externes examinés

L'article MSDA décrit 705 images uniques de véhicules marocains annotées pour la segmentation des plaques et l'OCR, puis 4 935 images après augmentation. Son site de téléchargement a interrompu les requêtes pendant cette session. Le jeu Roboflow ANPR publie 6 949 images de classification de caractères, mais ses classes ne sont pas des transcriptions de plaques entières; il faudrait un classifieur par caractère et une segmentation fiable. Le [jeu Roboflow malpr-ocr](https://universe.roboflow.com/new-workspace-49san/malpr-ocr-6sw60) annonce 2 124 images avec 17 classes de boîtes de caractères sous CC BY 4.0; son [export nécessite une clé API](https://docs.roboflow.com/datasets/fr/create-and-upload/download-a-dataset) et n'a pas pu être obtenu. Le [projet ParkiBrain](https://github.com/ParkiBrain-PFE/ParkiBrain-AI) cite MSDA comme origine de ses 2 124 images OCR, donc un audit de recouvrement sera indispensable si l'archive est obtenue. Le challenge Kaggle décrit 450 images d'entraînement étiquetées et 204 images de test; l'accès à ses annotations complètes nécessite une authentification. Aucun jeu OCR externe complet n'a été fusionné.

Le jeu Kaggle de détection a été téléchargé et audité. Son archive contient 1 597 images et 1 596 annotations YOLO de boîtes, sans transcriptions OCR complètes; la fiche annonce une licence CC0 ([fiche Kaggle](https://www.kaggle.com/datasets/elmehditaf96/moroccan-vehicle-registration-plates)). 1 190 noms d'images existent déjà dans notre dataset. Parmi les 407 autres noms, 406 images ont un hash perceptuel à distance ≤ 4 d'une image locale; une inspection visuelle d'exemples confirme les mêmes véhicules et plaques. La dernière image, `car.jpg`, n'a pas d'annotation valide. Ce jeu n'apporte donc pas de nouvel exemple de plaque étiqueté utilisable et n'est pas fusionné.

Le benchmark de détection publié sur Zenodo a également été téléchargé pour vérifier son indépendance. Il contient 261 images et 261 annotations Pascal VOC, sous licence CC BY 4.0 ([fiche Zenodo](https://zenodo.org/records/17618637)). Les 261 noms source normalisés existent déjà dans nos 3 740 images; 211 des images ont une distance pHash ≤ 2 et 35 une distance de 3 ou 4 à une image locale. Il n'ajoute donc pas de scène indépendante et ne contient aucune transcription OCR. Il n'est ni fusionné ni compté comme test externe. Reproduire l'audit avec `python -m src.audit_zenodo_dataset`; rapport : `results/phase6/zenodo_detector_audit.json`.

Les noms source normalisés ne se recoupent pas entre les splits d'origine, mais cela ne suffisait pas à garantir leur indépendance : l'analyse des familles vidéo et des hashes perceptuels a trouvé 23 groupes qui traversaient plusieurs splits. Le challenge OCR Kaggle annonce 450 transcriptions et 204 images de test, mais son endpoint de données a répondu 401 sans authentification; il n'a pas été intégré ([description du challenge](https://github.com/safoinme/Automatic-Number-Plate-Recognition)).

Sources : [article MSDA](https://arxiv.org/abs/2104.08244), [classification Roboflow](https://universe.roboflow.com/anpr-zlij8/moroccan-license-plates/dataset/1), [challenge Kaggle](https://www.kaggle.com/competitions/moroccoai-data-challenge-edition-001/data).

### Phase 6 — Évaluation de la chaîne complète

Le script `src/prepare_grouped_detection.py` reconstruit un split où les variantes d'une même source, les familles vidéo et les images quasi identiques restent dans le même groupe. Les groupes associés à l'ancien test sont gardés en test; ceux associés à l'ancienne validation restent en validation; le reste forme l'entraînement. Le dossier dérivé `data/detection/grouped_v2/` contient 3 180 images d'entraînement, 331 de validation et 166 de test. Le manifeste confirme qu'aucun identifiant de groupe ne traverse les nouveaux splits. Les données d'origine n'ont pas été supprimées.

Le checkpoint `models/plate_yolov8n_grouped_v2.pt` a été entraîné 20 époques sur CUDA avec YOLOv8n préentraîné, une taille d'image de 640 et un lot de 8. Il est maintenant le détecteur par défaut de `app.py`. Sur le test groupé, Ultralytics mesure précision 99,28 %, rappel 100 %, mAP50 99,50 % et mAP50–95 92,57 %. Au seuil de confiance 0,25 et IoU 0,5, l'évaluation de la chaîne compte 166 plaques appariées sur 166, aucune manquée et quatre fausses détections (précision 97,65 %). Ces mesures concernent les boîtes de plaque, pas la lecture des caractères.

Résultats OCR avec le détecteur groupé sur les 13 références visuelles disponibles :

| Évaluation | Résultat |
|---|---:|
| Plaques transcrites associées à une détection | 13/13 |
| Ancien pipeline YOLO + PP-OCRv5 avec repli EasyOCR, lecture exacte | 10/13 |
| Pipeline hybride avec YOLO public, lecture exacte | 12/13 |
| Pipeline hybride avec YOLO v1, lecture exacte | 13/13 |
| Pipeline hybride v1 + v2, lecture exacte | **13/13** |
| Ancien pipeline, erreur par caractère | 10,20 % |
| Pipeline hybride avec YOLO public, erreur par caractère | 3,06 % |
| Pipeline hybride v1 + v2, erreur par caractère | **0 %** |
| Lectures marquées pour vérification après désaccord, ensemble | 6/13 |

Ces 13 transcriptions viennent du nouveau split `valid`, pas du contrôle groupé. Elles sont provisoires, relues par une seule personne et ont servi à comparer des versions du pipeline. Avant la normalisation de l'alif, le détecteur groupé donnait 9/13 lectures exactes et 11,22 % d'erreur par caractère. Avec la convention actuelle mais sans YOLO caractères, la nouvelle exécution donne 10/13 et 10,20 %. Le rapport antérieur est `results/phase6/grouped_v2_before_letter_normalization.json`, le rapport PP-OCRv5 est `results/phase6/grouped_v2_evaluation.json`, celui avec le YOLO public est `results/phase6/grouped_v2_yolo_char_hybrid_validation.json`, celui avec v1 est `results/phase6/grouped_v2_finetune_v1_validation.json` et celui avec l'ensemble corrigé est `results/phase6/grouped_v2_ensemble_repair_validation.json`. Le contrôle supplémentaire sur le split groupé `test` est décrit dans la section OCR ci-dessus.

L'ancien test de 156 images ne possède que des boîtes, sans transcriptions OCR, et ses scores historiques sont potentiellement optimistes à cause des 23 groupes croisés. Le seuil de confiance par défaut reste 0,25. Relancer cette évaluation proprement avec `python -m src.evaluate_grouped_pipeline`; les métriques d'entraînement/validation/test du détecteur sont dans `results/phase2/grouped_v2_metrics.json`.

## Phase 7 — Interface Streamlit

`app.py` propose une interface en français. L'utilisateur importe une image JPG, PNG ou WebP, règle le seuil de détection, puis lance YOLO et la reconnaissance OCR. L'écran montre l'image avec les rectangles, chaque plaque recadrée, le score de détection, la lecture, la confiance OCR et l'état de structure. Les modèles restent chargés en mémoire entre les interactions Streamlit.

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

Sur ce poste, l'application utilise `models/plate_yolov8n_grouped_v2.pt`; YOLO utilise CUDA si PyTorch détecte le GPU. Le mode OCR sélectionné par défaut est **Hybride** : PP-OCRv5 lit les champs sur CPU depuis `models/paddleocr/`, les lecteurs YOLO utilisent `models/plate_chars_finetune_v1.pt` et `models/plate_chars_finetune_v2.pt` avec v1 prioritaire, et EasyOCR sert de repli depuis `models/easyocr/`. Les scores de confiance restent indicatifs. Si les variantes donnent des lectures complètes différentes, l'interface affiche « Désaccord OCR · à confirmer ». Toute lecture est présentée comme une proposition à comparer avec le recadrage avant validation.

Pour une démonstration, cocher « Essayer avec une photo de démonstration », puis cliquer sur « Détecter et lire ». `voiture_07` est présélectionnée; le test direct du mode hybride trouve une plaque et lit `22215 | أ | 73`. Le même contrôle sur `voiture_02` affiche `26305 | أ | 61`, avec demande de vérification en cas de désaccord entre moteurs. Sous chaque lecture, le panneau de traitement montre le gris, le contraste amélioré, la binarisation et les candidats de segmentation. Un changement de seuil demande une nouvelle analyse.

### Essai d'un OCR entraîné sur les transcriptions du projet

Pour élargir le corpus, `src.prepare_ocr_annotation` extrait 250 plaques du split `train`, une image représentative par source vidéo/photo. `pages/1_Transcrire_plaques.py` fournit la saisie manuelle dans Streamlit. Les nouvelles références ne rejoignent `data/recognition/train.csv` qu'après validation par statut `verified`.

```powershell
.\.venv\Scripts\python.exe -m src.prepare_ocr_annotation --limit 250
.\.venv\Scripts\streamlit.exe run app.py
```

Dans l'application, ouvrir la page « Transcrire plaques », lire chaque crop et saisir `numéro | lettre | région`. Marquer une plaque illisible si le texte n'est pas certain. Quand les transcriptions sont terminées, exécuter `python -m src.prepare_ocr_corpus`, puis relancer l'entraînement. La file est dans `data/recognition/annotation_queue.csv` et les recadrages dans `data/recognition/annotation_crops/`.

`src/prepare_ocr_corpus.py` reconstruit le corpus depuis les 44 transcriptions de validation et les lignes `verified` de la file OCR. Il ignore les lignes `unreadable` et `pending`, puis dédoublonne par image. Le corpus courant contient 257 images d'entraînement et 13 images de contrôle sans recouvrement de fichier ni de source. Les étiquettes restent provisoires, car elles n'ont pas été relues par une seconde personne. `src/train_plate_ocr.py` entraine un CRNN avec perte CTC et de petites augmentations d'éclairage, bruit et flou. Il accepte `--model-path` et `--report-path` pour garder les expériences separees.

```powershell
.\.venv\Scripts\python.exe -m src.prepare_ocr_corpus
.\.venv\Scripts\python.exe -m src.train_plate_ocr --epochs 160 --model-path models\plate_crnn_v2.pt --report-path results\phase5\recognition_training_v2.json
```

Les essais historiques sur 44 puis 90 plaques ont obtenu 0/13 lecture exacte (81,44 % puis 98,97 % d'erreur par caractère). L'essai nettoyé sur 257 plaques, v6, obtient 0/13 et 85,71 % d'erreur par caractère. Ces checkpoints restent des expériences non utilisées par `app.py`; voir `results/phase5/recognition_training_v2.json` et `results/phase5/recognition_training_v6.json`.

PP-OCRv5 arabe et anglais reste la première branche du moteur hybride. La normalisation corrige aussi l'ordre inversé quand la région est lue avec un zéro de remplissage (par exemple `073أ22215` devient `22215 | أ | 73`). Les rapports `results/phase6/evaluation.json` (PP-OCRv5) et `results/phase6/easyocr_baseline.json` (EasyOCR) proviennent de l'ancien détecteur. Le résultat hybride du détecteur groupé actif est documenté dans la section phase 6 ci-dessus. Les poids OCR sont disponibles dans `models/paddleocr/`, `models/easyocr/`, `models/plate_chars_finetune_v1.pt` et `models/plate_chars_finetune_v2.pt` sur ce poste; le checkpoint public `models/siinlab_ocr_candidate.pt` permet de reproduire l'affinage. Les modèles PP-OCRv5 tournent sur CPU. Les 13 références de validation restent provisoires.
Dans la sortie de chaque plaque de l'interface, le champ « Confirmez ou corrigez le numéro pour l'entraînement » permet de valider manuellement une lecture. Le bouton « Enregistrer une transcription vérifiée » ajoute ou met à jour le recadrage dans `data/recognition/annotation_queue.csv`. Le bouton n'effectue aucune vérification automatique de vérité. Une personne doit comparer le texte avec l'image avant d'enregistrer.

```powershell
.\.venv\Scripts\python.exe -m src.evaluate_grouped_pipeline
.\.venv\Scripts\python.exe -m src.evaluate_grouped_pipeline --easyocr
```

La branche EasyOCR combine quatre variantes précédentes, une lecture après correction de perspective et une lecture séparée des trois champs. `src/plate_layout.py` repère une zone claire quadrilatère, applique une transformation de perspective et cherche deux séparateurs verticaux par morphologie et Hough. `src/recognition_fields.py` applique le modèle anglais EasyOCR aux champs numériques et le modèle arabe à la lettre centrale. Lorsque Paddle ne valide pas ses trois champs et que YOLO caractères ne produit pas de séquence complète, la sélection EasyOCR privilégie d'abord une structure complète, puis une lecture issue des champs séparés ou de la plaque redressée, puis la confiance OCR. Si les lectures complètes divergent, le résultat est marqué `needs_review` et l'interface demande une vérification.

Les modèles EasyOCR préentraînés ont été téléchargés dans `models/easyocr/`. Les essais utilisent CUDA sur la RTX 4060 disponible. Le mode `--cpu` reste disponible. Le CRNN v2 a été entraîné sur un sous-ensemble des transcriptions du split `valid`; ses 13 exemples de contrôle proviennent aussi de `valid`, mais aucun fichier source ne chevauche le train. La taille réduite et l'origine commune limitent la portée de cette mesure.

| Échantillon | Ancienne méthode | Nouvelle méthode | Erreur par caractère avant / après |
|---|---:|---:|---:|
| Développement, 44 références lisibles sur 50 images | 8/44 (18,18 %) | 14/44 (31,82 %) | 30,63 % / 24,02 % |
| Contrôle supplémentaire, 13 références retenues sur 20 images | 4/13 (30,77 %) | 5/13 (38,46 %) | 21,65 % / 20,62 % |

Les 20 images supplémentaires sont tirées avec la graine 20261221, après exclusion des fichiers du premier échantillon. La lecture visuelle a ensuite identifié quatre plaques déjà vues, exclues de la mesure, et trois plaques incertaines. Les 13 autres références ont été saisies avant l'exécution OCR. Ce petit contrôle reste exploratoire. Les transcriptions des deux ensembles proviennent de l'assistant IA, sans double vérification humaine. Les doublons identifiés visuellement sont documentés dans `results/phase5/holdout/visual_review.json`. Six lectures deviennent exactes sur le premier ensemble et une sur le second, sans perte des plaques précédemment exactes dans ces deux comparaisons.

Les rapports sont `results/phase5/validation/evaluation.json` (méthode `advanced`), `results/phase5/validation/fields_experiment.json` et `results/phase5/holdout/fields_experiment.json`. La méthode conserve des erreurs, notamment lorsque les caractères sont flous ou les séparateurs mal localisés. Sur les exemples de la conversation, `26305 | أ | 61` reste correct. La seconde plaque produit `122 | ز | 5` avec une confiance de 0,147, lecture incorrecte conservée dans `plate_61122/result_advanced.json`. Une structure complète n'assure pas une lecture correcte.

```powershell
.\.venv\Scripts\python.exe -m src.recognition "chemin\vers\plaque.jpg"
.\.venv\Scripts\python.exe -m src.recognition "chemin\vers\plaque.jpg" --basic
.\.venv\Scripts\python.exe -m src.compare_ocr_fields
.\.venv\Scripts\python.exe -m src.compare_ocr_fields --directory results/phase5/holdout
.\.venv\Scripts\python.exe -m src.validate_recognition evaluate
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

La commande `--basic` reproduit la méthode précédente à quatre variantes. `validate_recognition run` enregistre désormais aussi les candidats supplémentaires et `evaluate` recalcule les quatre méthodes. La suite courante passe avec 41 tests et 6 sous-tests. Les sections suivantes conservent l'historique des essais précédents.

### Historique de la reconnaissance sur quatre variantes

Le module `src/recognition.py` utilise EasyOCR avec les langues arabe et anglaise. Il traite une plaque recadrée, réutilise le prétraitement de la phase 3 et essaie quatre variantes (gris redressé, contraste amélioré, binaire et gris simple). La sélection privilégie une lecture contenant les trois groupes attendus, puis la confiance OCR moyenne. Si aucune lecture ne respecte la structure, la plus confiante est conservée. Les chiffres arabo-indiens sont normalisés vers les chiffres latins. Le résultat contient le texte brut, le texte normalisé, les zones OCR, leur confiance, la variante utilisée et `format_complete`. Ce dernier champ indique une conformité de structure, sans certifier les caractères reconnus.

```powershell
.\.venv\Scripts\python.exe -m src.recognition "chemin\vers\plaque.jpg" --cpu
.\.venv\Scripts\python.exe -m src.recognition "chemin\vers\voiture.jpg" --vehicle --cpu
.\.venv\Scripts\python.exe -m src.audit_recognition --limit 5 --cpu
```

Le premier lancement télécharge les modèles EasyOCR dans `models/easyocr/`. Le code les stocke dans le projet pour éviter le problème de permissions rencontré avec le dossier utilisateur Windows. EasyOCR prend en charge l'arabe et l'anglais et expose une confiance pour chaque résultat OCR. Cette confiance est un score interne du modèle, pas une probabilité garantie d'avoir correctement lu toute la plaque. Référence : [dépôt officiel EasyOCR](https://github.com/JaidedAI/EasyOCR).

Sur un échantillon réel de cinq plaques du test, les cinq sorties OCR étaient non vides. La confiance moyenne EasyOCR était de 0,415 et la médiane de 0,255. **Aucune accuracy de transcription n'est déclarée**, car le dataset ne fournit pas le numéro de référence de chaque plaque. Certaines sorties observées sont clairement imparfaites, par exemple des chiffres confondus avec des lettres ou des séparateurs. L'audit complet est dans [audit.json](results/phase5/audit.json). Il s'agit d'un diagnostic de fonctionnement, pas d'une métrique de reconnaissance.

La reconstruction du numéro reste prudente. Le script concatène les tokens selon leur position horizontale, puis présente une lecture compatible sous la forme `numéro | lettre | région`. Il inverse les deux groupes de chiffres seulement si leur longueur distingue clairement le numéro (3 à 5 chiffres) de la région (1 à 2 chiffres). Si la lecture ne permet pas cette distinction, il conserve le texte OCR sans réordonner les groupes. Le JSON contient `normalized_text` et `formatted_text`. Une transcription de référence reste nécessaire pour vérifier l'exactitude des caractères reconnus.

Sur la plaque `results/phase5/plate_26305/input.png`, la commande suivante a produit `normalized_text = 61أ26305` et `formatted_text = 26305 | أ | 61` avec une confiance OCR de 0,539 :

```powershell
.\.venv\Scripts\python.exe -m src.recognition results/phase5/plate_26305/input.png --cpu --output results/phase5/plate_26305/result_formatted.json
```

### Validation complémentaire de la phase 5

L'essai de lecture directe du recadrage, avec `reader.recognize` pour éviter la détection interne des zones de texte, donne 3/44 plaques exactes et 48,35 % d'erreur par caractère. En combinant ces lectures aux variantes habituelles, le résultat devient 7/44 plaques exactes et 29,43 % d'erreur. Cette combinaison perd une plaque exacte malgré la baisse de l'erreur par caractère. Le mode reste expérimental. Le détail figure dans `results/phase5/validation/full_plate_experiment.json`, reproductible avec `python -m src.compare_ocr_options --mode full-plate --cpu`.

Après ces deux essais, le comportement par défaut reste la sélection par structure sur quatre variantes ordinaires, avec 8/44 plaques exactes et 30,63 % d'erreur par caractère. Huit tests de reconnaissance passent, dont un contrôle de l'activation explicite des modes expérimentaux. L'entraînement d'un OCR spécialisé reste à réaliser avec des données d'apprentissage distinctes du jeu de validation.

L'essai d'un alphabet limité aux chiffres et lettres arabes a donné 2/44 plaques exactes et 53,45 % d'erreur par caractère. La combinaison de ces lectures avec les lectures ordinaires donne 8/44 plaques exactes et 35,14 % d'erreur, contre 30,63 % avec la méthode précédente. Cette contrainte reste donc expérimentale et désactivée par défaut. Le détail est dans `results/phase5/validation/alphabet_experiment.json`. La commande de reproduction est `python -m src.compare_ocr_options --mode alphabet --cpu`.

**État actuel avec quatre variantes et sélection par structure.** La règle retient prioritairement les lectures contenant 1 à 5 chiffres, une lettre arabe et 1 à 2 chiffres, après la mise en forme existante. Elle utilise uniquement les caractères effectivement produits par EasyOCR. Sur les 44 références provisoires, elle obtient 8/44 plaques exactes (18,18 %) et 30,63 % d'erreur par caractère. La sélection par confiance seule donne 5/44 plaques exactes et 36,94 % d'erreur. Le rapport actuel est `evaluation.json`, sous la clé `structure_first`. Sept tests de reconnaissance passent.

Trois lectures deviennent exactes dans cette comparaison, `31339 | أ | 50`, `95401 | د | 6` et `43351 | ب | 6`. La règle peut aussi retenir une lecture incorrecte qui respecte la structure. Elle constitue une heuristique évaluée sur le jeu ayant servi à sa sélection. Une évaluation indépendante et une vérification humaine des références restent nécessaires avant de conclure sur la généralisation.

Les paragraphes suivants retracent les essais antérieurs. L'ajout de `plain_gray` utilise le gris agrandi avant débruitage et CLAHE. La sélection par confiance sur trois variantes donnait 42,04 % d'erreur par caractère. Les prédictions correspondantes sont conservées dans `predictions_three_variants.json`.

La comparaison reproductible est disponible avec `python -m src.compare_ocr_gray --cpu` et dans `gray_experiment.json`. Elle utilise les anciennes sorties enregistrées et exécute l'OCR sur le gris simple pour les 50 images. Les références proviennent de la lecture visuelle par l'assistant et les six cas incertains restent exclus.

Les premiers essais d'EasyOCR confirmaient `26305 | أ | 61` pour la première plaque, mais se trompaient sur la deuxième (lecture `51122ن`, confiance 0,913). Cette erreur est conservée dans `plate_61122/result_four_variants.json`. La confiance EasyOCR peut être élevée pour une lecture incorrecte. Les entraînements CRNN plus récents et leurs résultats sont documentés plus haut.

Lors de l'essai antérieur avec trois variantes et la sélection par confiance, la plaque `plate_61122` donnait `61122` avec une confiance de 0,813 (variante `enhanced_gray`), lecture encore incomplète. Le résultat est conservé dans `results/phase5/plate_61122/result_confidence.json`.

La commande `evaluate` produit aussi `errors.json`, qui contient désormais les 36 lectures incorrectes de la sélection par structure, avec leur référence et leur distance d'édition. Les erreurs observées incluent des omissions de lettres arabes, des confusions entre chiffres et lettres et des groupes manquants.

La revue visuelle des 50 recadrages a été réalisée par l'assistant IA. Le fichier `transcriptions.csv` contient 44 lectures renseignées avec le statut `verified` et 6 cas `unreadable`, dont les caractères restent incertains. Ce statut désigne ici la vérification visuelle par l'assistant. Les références restent provisoires, sans double validation humaine. Leur provenance et les motifs d'incertitude figurent dans `results/phase5/validation/visual_review.json`.

L'évaluation initiale à trois variantes donnait 5 plaques entièrement correctes pour chaque règle (11,36 %), avec 52,55 % d'erreur par caractère pour la priorité à la longueur et 42,04 % pour la priorité à la confiance. Toutes ces mesures concernent les 44 plaques jugées lisibles et des recadrages issus des annotations.

Un échantillon reproductible de 50 plaques est tiré du jeu `valid` avec la graine 42. Les recadrages proviennent des annotations YOLO. Cette évaluation mesure la reconnaissance sur des recadrages annotés. L'évaluation du pipeline avec les recadrages prédits par YOLO reste à effectuer en phase 6.

Ouvrir `results/phase5/validation/gallery.html` pour consulter les images. Dans `transcriptions.csv`, remplir `reference` avec le numéro lu de gauche à droite, par exemple `26305 | أ | 61`, puis passer `status` de `pending` à `verified`. Pour une plaque impossible à lire, utiliser `unreadable`. Le CSV est encodé en UTF-8. Les transcriptions doivent être vérifiées sur les images.

```powershell
.\.venv\Scripts\python.exe -m src.validate_recognition prepare --limit 50
.\.venv\Scripts\python.exe -m src.validate_recognition run --cpu
.\.venv\Scripts\python.exe -m src.validate_recognition evaluate
```

La préparation refuse d'écraser un fichier de transcriptions existant. Les quatre variantes OCR sont enregistrées dans `predictions.json`. Trois règles sont comparées, priorité à la longueur, priorité à la confiance et priorité à la structure (règle désormais utilisée). Elles utilisent la même mise en forme du numéro. La commande `evaluate` recalcule la sélection par structure à partir des variantes enregistrées, puis les métriques. Elle évite de relancer l'OCR pour comparer seulement les règles de sélection. La commande `rescore` effectue uniquement ce recalcul.

`evaluation.json` indique la couverture des annotations, le taux de plaques entièrement correctes et le taux d'erreur par caractère (distance de Levenshtein cumulée divisée par le nombre de caractères de référence). Les espaces et séparateurs sont ignorés, les lettres arabes restent distinctes. Les métriques portent uniquement sur les lignes `verified`. En l'absence de référence vérifiée, le champ `metrics` vaut `null`. Le score peut être biaisé si seules les plaques faciles sont vérifiées. La correction de perspective et l'entraînement d'un modèle spécialisé restent des pistes à évaluer après cette mesure.

## Phase 4 - Segmentation des caractères


Le module `src/segmentation.py` transforme la plaque binaire de la phase 3 en **candidats caractères**. Il fonctionne avec une plaque recadrée, une image binaire déjà produite, ou une image de véhicule avec `--vehicle`. Pour cette dernière option, il enchaîne la détection de la phase 2 et le prétraitement de la phase 3.

```powershell
.\.venv\Scripts\python.exe -m src.segmentation "chemin\vers\plaque.jpg" --output results\phase4\ma_plaque
.\.venv\Scripts\python.exe -m src.segmentation "results\phase3\example_vehicle\plate_01\binary.png" --binary
.\.venv\Scripts\python.exe -m src.segmentation "chemin\vers\voiture.jpg" --vehicle
.\.venv\Scripts\python.exe -m src.visualize_segmentation
.\.venv\Scripts\python.exe -m src.audit_segmentation
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Algorithme

1. Une région intérieure est définie en retirant 2,5 % des côtés et 10 % du haut et du bas. Cela limite l'influence du cadre de la plaque.
2. Le noir des caractères devient un premier plan blanc pour OpenCV. Une ouverture morphologique avec un noyau horizontal long repère les lignes du cadre qui relient parfois plusieurs caractères. Ces lignes sont soustraites. Une petite ouverture 2 × 2 réduit les points isolés.
3. `connectedComponentsWithStats` étiquette les régions de pixels connectés et retourne, pour chacune, sa boîte, son aire et sa position. Des règles sur la hauteur, largeur, aire et densité écartent les régions manifestement incompatibles avec un caractère.
4. Les candidats retenus sont triés selon leur position **de gauche à droite dans l'image**. Chacun est centré sur un canevas blanc de 32 × 48 px avec conservation de ses proportions. Ce format prépare leur comparaison ou leur classification ultérieure.

Chaque exécution produit `candidates.png` avec les boîtes, `char_01.png`, `char_02.png`, etc., ainsi qu'un `segmentation.json` listant les coordonnées. [La planche de cinq plaques réelles](results/phase4/comparison.png) montre les recadrages, les régions retenues et les symboles normalisés.

L'audit a exécuté l'algorithme sur les **156 plaques annotées du test**. Trois plaques n'ont produit aucun candidat. La médiane est de huit candidats par plaque. Ces chiffres décrivent la sortie de l'algorithme. **Ils ne constituent pas une précision de segmentation**, car le dataset ne fournit aucune annotation des caractères individuels. Sur la plaque de test utilisée comme exemple en phase 2, huit régions ont été extraites.

La visualisation révèle aussi des **faux candidats**, notamment des séparateurs verticaux, et des caractères absents ou incomplets sur des plaques sombres, floues ou fortement inclinées. Les points de certaines lettres arabes peuvent être séparés du corps de la lettre. La phase 5 devra comparer cette approche géométrique à une lecture OCR de la plaque entière et utiliser des transcriptions vérifiées pour mesurer la lecture.

[Comparaison visuelle](results/phase4/comparison.png) · [Audit JSON](results/phase4/audit.json) · [Exemple détaillé](results/phase4/test_vehicle/plate_01/candidates.png)

## Phase 3 - Prétraitement des plaques

Le module `src/preprocessing.py` reçoit une plaque BGR recadrée et produit les étapes intermédiaires sous forme de tableaux NumPy. L'option `--vehicle` appelle le détecteur de la phase 2 pour traiter directement une image de véhicule.

```powershell
.\.venv\Scripts\python.exe -m src.preprocessing "chemin\vers\plaque.jpg" --output results\phase3\ma_plaque
.\.venv\Scripts\python.exe -m src.preprocessing "chemin\vers\voiture.jpg" --vehicle --output results\phase3\ma_voiture
.\.venv\Scripts\python.exe -m src.visualize_preprocessing
.\.venv\Scripts\python.exe -m src.audit_preprocessing
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Les fichiers `original.png`, `gray.png`, `denoised.png`, `enhanced.png`, `deskewed.png` et `binary.png` permettent d'examiner chaque étape. `metadata.txt` conserve l'angle estimé, la méthode de binarisation et le facteur d'agrandissement. Une planche de comparaison sur cinq plaques annotées est enregistrée dans [comparison.png](results/phase3/comparison.png).

### Algorithmes et ordre des traitements

1. **Agrandissement limité.** Une plaque de moins de 96 px de haut est agrandie jusqu'à 96 px, avec un facteur maximal de 4. L'interpolation bicubique améliore la taille de travail des filtres, sans recréer les détails absents de l'original.
2. **Niveaux de gris.** OpenCV convertit l'image BGR en un canal d'intensité. Cela simplifie les opérations destinées à distinguer caractères sombres et fond clair.
3. **Réduction du bruit.** Le filtre bilatéral lisse les petites variations tout en conservant mieux les bords qu'un flou uniforme.
4. **Contraste local.** CLAHE redistribue les intensités par petites zones et limite l'amplification du bruit.
5. **Orientation.** Canny extrait les bords, puis HoughLinesP recherche des segments longs presque horizontaux. La médiane pondérée de leurs angles estime l'inclinaison. La rotation agrandit le canevas pour préserver les coins et ajoute un fond blanc.
6. **Binarisation.** Si la médiane de luminosité varie fortement entre les quatre quadrants, le module applique un seuil adaptatif gaussien. Dans les autres cas, il utilise le seuil global d'Otsu. La sortie contient uniquement 0 et 255, avec caractères foncés.

Le contrôle sur les 156 plaques annotées du test s'est terminé sans erreur. Il a choisi le seuil adaptatif 109 fois et Otsu 47 fois. Une rotation d'au moins 0,5° a été estimée pour 129 plaques. La médiane des angles absolus estimés est 4,05°. Ce sont des **statistiques du programme**, sans vérité terrain d'orientation et sans mesure de précision de l'OCR. Les quatre nouveaux tests de la phase 3 réussissent, ce qui porte le total à dix.

**Limites observées.** Sur les petites plaques, la binarisation peut épaissir les caractères, fusionner des traits ou conserver le cadre sombre de la plaque. La méthode Hough corrige une inclinaison globale, sans rectifier la perspective ni une courbure. La phase 4 devra tenir compte des bordures lors de l'extraction des composantes connexes. Une vérification visuelle reste nécessaire avant de figer les paramètres de segmentation.

[Comparaison des cinq plaques](results/phase3/comparison.png) · [Exemple détaillé](results/phase3/example_vehicle/plate_01/binary.png) · [Audit JSON](results/phase3/audit.json)

## Phase 2 - Détection YOLOv8

Les sept phases sont implémentées. La phase 6 évalue la chaîne complète et la phase 7 permet de l'utiliser dans Streamlit.

Le script `src/train_detector.py` entraîne un détecteur YOLOv8n initialisé avec des poids préentraînés. La configuration actuelle par défaut utilise `data/detection/grouped_v2/data.yaml`, des images de 640 pixels, des lots de 8, 20 époques maximum, une patience de 6 époques, la graine 42 et le premier GPU CUDA disponible. Sur une autre machine, le script sélectionne MPS ou le CPU. Les opérations de chargement emploient `workers=0` pour limiter les problèmes de processus sous Windows.

```powershell
.\.venv\Scripts\python.exe -m src.train_detector --epochs 20 --batch 8
```

Ultralytics enregistre `results/phase2/grouped_v2/weights/best.pt` et `last.pt`. Le script copie le meilleur modèle dans `models/plate_yolov8n_grouped_v2.pt`, puis évalue ce modèle sur la validation et le test. Les chiffres sont écrits dans `results/phase2/grouped_v2_metrics.json`.

Pour traiter une image, `src/detection.py` renvoie une liste de plaques avec coordonnées, confiance et recadrage. La commande suivante crée une image annotée et un fichier recadré par plaque.

```powershell
.\.venv\Scripts\python.exe -m src.detection "chemin\vers\voiture.jpg" --output "results\phase2\prediction.jpg"
```

La **confiance** est le score produit par le détecteur pour une prédiction. Une boîte de prédiction est comparée à une annotation par l’**IoU**, aire de leur intersection divisée par l’aire de leur union. La précision mesure la proportion de détections correctes parmi les détections produites. Le rappel mesure la proportion de plaques de référence retrouvées. La mAP50 est l’aire moyenne sous la courbe précision-rappel avec un seuil IoU de 0,50. La mAP50-95 agrège les seuils de 0,50 à 0,95. Ces mesures concernent la localisation et ne mesurent pas encore la lecture du numéro.

### Résultats mesurés du détecteur

L'entraînement groupé a atteint 20 époques sur la RTX 4060. Le rapport `grouped_v2_metrics.json` contient la réévaluation du meilleur checkpoint copié dans `models/`.

| Ensemble | Images | Précision | Rappel | mAP50 | mAP75 | mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| Validation groupée | 331 | 0,9933 | 0,9970 | 0,9949 | 0,9907 | 0,9170 |
| Test groupé | 166 | 0,9928 | 1,0000 | 0,9950 | 0,9943 | 0,9257 |

Ces valeurs proviennent d'Ultralytics sur les boîtes de plaques. Elles ne mesurent ni la segmentation des caractères ni la lecture du numéro. Elles sont très élevées; une évaluation sur un autre jeu d'images collecté indépendamment serait utile avant toute conclusion sur une utilisation réelle. La comparaison entre splits repose sur les groupes de sources, familles vidéo et hashes perceptuels décrits dans la phase 1.

[Exemple de détection](results/phase2/prediction_test.jpg) · [Recadrage de la plaque](results/phase2/prediction_test_crop_1.jpg) · [Métriques JSON](results/phase2/metrics.json) · [Courbes d'entraînement](results/phase2/train/results.png)

Projet de vision artificielle · EMSI · 5ᵉ année IA & Data

La phase 1 prépare les annotations et explore les données. La phase 2 entraîne YOLOv8n. Les phases 3 à 5 prétraitent les plaques, segmentent les caractères candidats et lisent le numéro. La phase 6 mesure les performances. La phase 7 présente les résultats dans Streamlit.

L’objectif final est de localiser chaque plaque sur une image, d’en extraire les caractères, puis de reconnaître les chiffres et la lettre arabe pour reconstituer l’immatriculation.

## Résultats mesurés sur l’export Roboflow v1

| Ensemble | Images | Part | Plaques annotées | Images avec plusieurs plaques |
|---|---:|---:|---:|---:|
| Entraînement | 3 273 | 87,51 % | 3 285 | 6 |
| Validation | 311 | 8,32 % | 313 | 2 |
| Test | 156 | 4,17 % | 156 | 0 |
| **Total** | **3 740** | **100 %** | **3 754** | **8** |

- Les 3 740 JPEG ont été décodés par OpenCV en 640 × 640 px. Chaque image a un fichier d’annotations. Aucun fichier orphelin ou vide.
- Chaque polygone a une aire non nulle et des coordonnées finies dans [0, 1]. Les 3 754 boîtes dérivées correspondent aux contours sources. Le contrôle est géométrique. Il ne garantit pas que chaque plaque visible a été annotée correctement.
- 3 732 images ont une plaque annotée, 5 en ont deux et 3 en ont quatre. Prévoir plusieurs résultats par image. Aucune image négative annotée n’est disponible pour tester les scènes sans plaque.
- Les médianes de largeur et de hauteur sont respectivement 236,67 et 55,61 px. La surface médiane d’une boîte représente 3,33 % de l’image. **452 boîtes sur 3 754 (12,04 %) ont moins de 32 px de haut.** Ce seuil descriptif aide à repérer les petits objets. Un agrandissement ultérieur ne récupère pas les détails perdus.

[Voir six images annotées](results/phase1/annotations.png) · [Voir les distributions](results/phase1/distribution.png) · [Statistiques JSON](results/phase1/summary.json) · [Boîtes CSV](results/phase1/boxes.csv)

La planche superpose le contour fourni en cyan et le rectangle calculé en jaune. Les exemples proviennent de l’entraînement et de la validation, avec des plaques de différentes tailles et des scènes à plusieurs véhicules. Ces annotations de référence n’ont pas de score de confiance. Les sorties locales de `results/` sont régénérées par les commandes ci-dessous et exclues de Git.

## Indépendance des ensembles

Les 3 740 empreintes SHA-256 des JPEG sont distinctes. En retirant le suffixe Roboflow `.rf.…`, on trouve 1 558 noms sources distincts, sans nom partagé entre lots. Les 3 273 images d’entraînement regroupent **1 091 noms sources avec trois variantes chacun**. La diversité réelle des scènes est donc inférieure au nombre de fichiers.

Un nom ou un fichier différent peut représenter la même scène. Le script `check_splits.py` recherche deux indices supplémentaires.

1. **Vidéos.** 20 des 45 préfixes de la forme `VID-…-WA…` apparaissent dans plusieurs lots. Les numéros de trame et les suffixes sont ignorés. L’origine vidéo est déduite du nom.
2. **Ressemblance visuelle.** L’image en gris est réduite à 32 × 32. La transformée en cosinus discrète (DCT) décrit ses variations spatiales. On conserve 63 coefficients de basse fréquence en excluant la moyenne, puis on les compare à leur médiane pour obtenir 63 bits. La distance de Hamming compte les bits qui diffèrent. Le seuil exploratoire de 6 bits signale 19 paires de fichiers entre lots, dont 15 entraînement/validation, 3 entraînement/test et 1 validation/test. Après regroupement des variantes, la planche montre 10 paires de noms sources. Certaines montrent manifestement la même voiture dans le même décor.

Une scène déjà vue en entraînement peut faire surestimer la capacité à généraliser. La configuration `filtered.yaml` est une première réduction conservatrice du recouvrement, mais l'audit ultérieur a aussi repéré des groupes croisés via les variantes vidéo et les images presque identiques. **Le modèle d'application a donc été réentraîné sur `data/detection/grouped_v2/`**, préparé par `src/prepare_grouped_detection.py`. La recherche perceptuelle reste approximative et peut manquer des correspondances ou en signaler à tort.

| Configuration vérifiée par Ultralytics | Entraînement | Validation | Test |
|---|---:|---:|---:|
| `data.yaml` · images / boîtes | 3 273 / 3 285 | 311 / 313 | 156 / 156 |
| `filtered.yaml` · images / boîtes | 3 168 / 3 180 | 309 / 311 | 156 / 156 |
| `grouped_v2/data.yaml` · images / boîtes | 3 180 / 3 180 | 331 / 331 | 166 / 166 |

Les deux configurations coexistent. Seules les listes de chemins changent. Aucun fichier n’a été supprimé. La variante filtrée exclut 105 images d’entraînement et 2 de validation. Les tests vérifient qu’aucune des paires signalées ni aucun préfixe vidéo commun ne subsiste entre les lots retenus. Réserver les scores du test à l’évaluation finale, après le choix des paramètres sur la validation.

[Paires illustrées](results/phase1/similar_pairs.jpg) · [Paires CSV](results/phase1/similar_pairs.csv) · [Préfixes vidéo partagés](results/phase1/shared_videos.json) · [Chemins exclus](results/phase1/excluded.txt)

## Installation dans VS Code

Machine vérifiée sous Windows 11 Professionnel 64 bits, AMD Ryzen 5 7500F (6 cœurs, 12 processeurs logiques), environ 31,5 Gio de RAM utilisable, NVIDIA GeForce RTX 4060 (8 Gio), pilote 610.88. Python 3.12.10 et Git 2.55.0. Le pilote indique CUDA 13.3. La distribution PyTorch installée utilise CUDA 12.8. Le produit matriciel et la suppression des boîtes redondantes (NMS) ont réussi sur `cuda:0`.

Dans VS Code, ouvrir la racine du projet. La commande **Python: Select Interpreter** permet de vérifier que `.venv\Scripts\python.exe` est sélectionné. Les commandes PowerShell utilisent directement cet exécutable, sans modifier la politique d’exécution des scripts.

**Sur ce poste, le venv est déjà prêt.** Pour recréer l’environnement sur une machine Windows avec GPU NVIDIA compatible, utiliser un terminal PowerShell à la racine.

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.9.1 torchvision==0.24.1
& $python -m pip install -r requirements.txt
& $python -m pip check
```

Pour installer aussi l’outil de vérification du code :

```powershell
& $python -m pip install -r requirements-dev.txt
& $python -m pytest -q
```

Lancer l’application depuis la racine du projet :

```powershell
& $python -m streamlit run app.py
```

La page d’accueil permet de tester les huit images de `sample_images/` sans en importer une autre. Sur ce poste, le moteur choisi par défaut est l'hybride PP-OCRv5 + YOLO caractères + EasyOCR. Son résultat est mesuré plus haut sur les 13 plaques de validation et les 20 plaques lisibles du nouveau contrôle; les désaccords OCR et la nécessité de confirmer chaque lecture sont visibles dans l'interface.

Pour une machine Windows sans GPU NVIDIA, remplacer `cu128` par `cpu` dans l’URL. Sur Mac, installer les dépendances depuis PyPI dans un environnement Python 3.12 avec `python -m pip install -r requirements.txt`. Le diagnostic privilégie CUDA, puis MPS, puis le CPU. Seul le chemin CUDA a été testé sur ce poste. Les expériences EasyOCR et CRNN de la phase 5 sont documentées plus haut.

## Reproduire la phase 1

Source des données et des métadonnées — [Moroccan License Plate v1, opticoversight-alpr, Roboflow](https://universe.roboflow.com/opticoversight-alpr/moroccan-license-plate/dataset/1), export du 26 mars 2024, licence déclarée [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Les fichiers `README.dataset.txt` et `README.roboflow.txt` accompagnent l’original. Roboflow indique une orientation automatique, un redimensionnement par étirement à 640 × 640, un cisaillement aléatoire jusqu’à ±10° et une exposition modifiée jusqu’à ±14 %. L’étirement peut déformer le rapport largeur/hauteur des caractères.

L’export déjà décompressé a été vérifié octet par octet contre les 7 483 fichiers du ZIP puis rangé dans `data/detection/roboflow/`. L’archive dans `Downloads` est conservée. Son SHA-256 est `48db7c8d7844f7a33e9d6cb74047cacf64ec01c0e3b41e173e43e0a862e98e4f`. L’option `--zip` accepte cette archive précise, l’extrait si nécessaire ou vérifie l’original existant. Si le dossier source est déjà présent, on peut omettre `--zip` et son argument.

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m src.prepare_dataset --zip "$HOME\Downloads\Moroccan License Plate.v1i.yolov8.zip"
& $python -m src.explore_dataset
& $python -m src.check_splits
& $python -m src.check_environment
& $python -m unittest discover -s tests -v
```

La préparation régénère les fichiers dérivés dans `data/detection/{train,valid,test}/`. Placer les éventuelles corrections manuelles dans une copie distincte. Le diagnostic charge les deux YAML avec `YOLODataset` en mode détection, sans apprentissage. Il peut créer des caches locaux d’annotations. Les six tests couvrent la géométrie, les entrées invalides, les fichiers manquants, les noms vidéo, les effectifs et les exclusions.

## Points à expliquer à la soutenance

**Pourquoi convertir les annotations ?** La classe unique est `0 = License-Plate`. L’export décrit le contour de la plaque entière par `0 x1 y1 x2 y2 …`. Pour la détection, on enregistre une ligne `0 xc yc w h` par plaque. Les coordonnées sont normalisées par la largeur et la hauteur de l’image. L’origine est en haut à gauche et y augmente vers le bas.

```text
xc = (xmin + xmax) / 2      w = xmax - xmin
yc = (ymin + ymax) / 2      h = ymax - ymin
```

On prend les extrema sur tous les sommets. C’est le plus petit rectangle aligné avec les axes qui contient le contour. Sur une plaque inclinée, il inclut aussi du fond. Ce phénomène est visible sur la première image de la planche et motive une correction d’orientation avant la segmentation. Le YAML généré conserve la classe et les métadonnées, remplace les chemins `../…` par des chemins relatifs à son propre dossier et associe la clé `val` au dossier `valid/images`.

**Que manque-t-il pour lire le numéro ?** La localisation indique où regarder. La segmentation isolera les caractères. L’OCR attribuera un chiffre ou une lettre arabe à chaque caractère ou lira une séquence. Les polygones disponibles entourent les plaques entières. Pour entraîner un classifieur de caractères, il faudra des exemples étiquetés. Même avec un OCR préentraîné, une évaluation de la lecture exigera des transcriptions de référence vérifiées.

**Comment évaluer la suite ?** Pour la localisation, l’IoU est l’aire d’intersection entre deux rectangles divisée par leur aire d’union. Elle sert à apparier les prédictions aux annotations pour mesurer précision, rappel et mAP. Pour la lecture, mesurer séparément le taux de plaques entièrement correctes et les erreurs de caractères. Aucune de ces performances n’est encore mesurée.

## Organisation

```text
data/detection/    export roboflow/, images et boîtes dérivées, YAML et listes
data/recognition/  futures données de caractères ou transcriptions
models/            futurs poids des modèles
src/               scripts Python de préparation, exploration et vérification
tests/             tests unitaires et contrôles de l’export
results/phase1/    figures, listes et statistiques locales
app.py             emplacement de l’interface Streamlit
```

Le dépôt Git local est initialisé sur `main`. Les données, poids, caches, résultats locaux et l’environnement virtuel sont exclus par `.gitignore`. Aucun envoi sur GitHub.

## Référentiel territorial

La page **Référentiel territorial** lit `codes_immatriculation_maroc.json`, avec les correspondances indexées sous la clé `codes`. Le fichier peut être placé dans `data/` ou à la racine du projet. Les codes marqués `historique` sont signalés comme tels dans l’interface. Le pipeline OCR fournit le dernier groupe numérique ; l’application l’utilise pour chercher le lieu sans modifier la reconnaissance.
