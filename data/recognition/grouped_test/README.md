# Petit jeu de test OCR indépendant

Ce dossier contient 25 plaques recadrées à partir de `data/detection/grouped_v2/test`, accompagnées de transcriptions visuelles. Il sert à mesurer la lecture de texte sur des images distinctes du corpus OCR actuel. Aucun OCR n'a été utilisé pour choisir ou transcrire ces plaques.

## Sélection et découpage

- Le manifeste `data/detection/grouped_v2/split_manifest.csv` fournit 166 images et 154 groupes de sources dans le sous-ensemble `test`.
- Trois groupes présents dans les CSV OCR existants (`data/recognition/train.csv` ou `test.csv`) ont été exclus. Les 25 groupes retenus ne figurent pas non plus dans `annotation_queue.csv`.
- Parmi les 151 groupes restants, un tirage reproductible (`seed=20261222`) choisit cinq groupes dans chacun des cinq intervalles de hauteur de plaque annotée. Pour chaque groupe, l'image qui possède la plus grande boîte valide et unique a été utilisée.
- Les recadrages sont extraits **exactement** de la boîte YOLO réelle, sans marge, rectification ni amélioration. Les bornes entières sont calculées par `floor` pour le coin haut gauche et `ceil` pour le coin bas droit, puis limitées à l'image.
- Vingt-quatre sources proviennent du test d'origine et une de la validation d'origine, mais toutes appartiennent au **test regroupé**. La séparation par groupe et l'audit du corpus OCR évitent leur emploi dans l'entraînement/validation OCR courant.

## Fichiers et colonnes

- `crops/01.png` à `crops/25.png` : recadrages bruts des plaques.
- `transcriptions.csv` : une ligne par image. `crop` et `source` sont des chemins relatifs à la racine du dépôt. `annotation_xyxy` est une liste JSON `[x1,y1,x2,y2]` en pixels de l'image source, avec `x2` et `y2` exclusifs.
- `reference` contient les chiffres, la lettre arabe et le code de province sous forme compacte (par exemple `27596ب40`). `status=verified` signifie qu'une lecture complète était visuellement possible; `status=unreadable` laisse `reference` vide et précise la cause dans `note`.
- `selection_audit.json` enregistre les effectifs et la méthode d'échantillonnage.

Résultat de la revue : **20 lectures complètes, 5 plaques illisibles ou ambiguës**. Pour une métrique de texte exact, évaluer uniquement les lignes `verified` et déclarer séparément la couverture `20/25`. Les 25 images peuvent servir à l'évaluation de localisation grâce à `annotation_xyxy`.

## Limite des références

Ces transcriptions ont été lues par **une seule personne** sur les images, sans seconde lecture indépendante. Elles sont adaptées à un premier contrôle, mais ne constituent pas une vérité terrain définitivement arbitrée. Avant de publier une métrique définitive ou d'entraîner sur ces textes, faire relire les 20 références par un second annotateur et résoudre les désaccords à partir des images sources. Ne pas déplacer ces groupes vers l'entraînement après avoir observé les résultats du modèle.

L'audit de chevauchement porte sur les sources et groupes connus du dépôt au moment de la création. Tout futur corpus externe ou nouveau CSV d'entraînement doit être vérifié à nouveau contre ces 25 sources, idéalement par identifiants de source et comparaison d'images similaires.
