# Présenter Atlas Vision sur un Mac

Ce guide permet de lancer l'application depuis le projet transféré de ton PC Windows vers le Mac. Le PDF de soutenance peut aussi être copié seul et présenté avec Aperçu ou un lecteur PDF.

## 1. Ce qu'il faut transférer

Copie le dossier du projet en conservant cette structure. Le moyen le plus simple est une clé USB ou un espace de partage de fichiers.

- `app.py`, `src/`, `pages/` et les fichiers Python nécessaires au lancement.
- `requirements-mac.txt`.
- Le dossier `models/` complet. Il contient les poids appris et les modèles OCR locaux. Les fichiers essentiels incluent `plate_yolov8n_grouped_v2.pt`, `plate_chars_finetune_v1.pt` et `plate_chars_finetune_v2.pt`.
- `codes_immatriculation_maroc.json` (ou `data/codes_immatriculation_maroc.json`, selon la version du projet).
- `sample_images/` si tu veux utiliser les images de démonstration présentes dans le projet.
- Le PDF final : `output/pdf/presentation_morocco_alpr_12slides_sans_pieds_de_page.pdf`.

Le dossier `data/` d'entraînement, `results/` et l'ancien environnement Windows `.venv/` ne sont pas requis pour lancer la démonstration. Ne copie pas `.venv/` : Python et les bibliothèques installées sous Windows ne sont pas réutilisables sous macOS.

Le dossier `models/` est volumineux (les caches EasyOCR et PaddleOCR représentent environ 330 Mo dans l'état actuel du PC). Il faut le copier en entier pour éviter de retélécharger les modèles OCR pendant la présentation.

## 2. Vérifier le Mac

Dans Terminal, depuis le dossier copié :

```bash
sw_vers
uname -m
python3.12 --version
```

`uname -m` affiche `arm64` pour un Mac Apple Silicon (M1, M2, M3, M4) et `x86_64` pour un Mac Intel. Si `python3.12` n'existe pas, installe Python 3.12 depuis python.org, puis rouvre Terminal.

## 3. Créer l'environnement Mac et installer l'application

Dans Terminal, entre dans le dossier du projet. Adapte le chemin à l'endroit où tu l'as copié, puis exécute :

```bash
cd ~/Desktop/Moroccan-Plate-Recognition
python3.12 -m venv .venv-mac
source .venv-mac/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-mac.txt
python -m pip check
```

La première installation nécessite une connexion Internet. Une fois les dépendances installées et les poids copiés, l'application et ses modèles locaux peuvent être lancés sans reconfigurer le PC Windows.

## 4. Vérifier PyTorch et lancer Streamlit

```bash
python -c "import platform, torch; print('Architecture:', platform.machine()); print('PyTorch:', torch.__version__); print('MPS disponible:', torch.backends.mps.is_available())"
python -m streamlit run app.py
```

Streamlit ouvre normalement l'application dans le navigateur. Laisse la fenêtre Terminal ouverte pendant la démonstration; `Ctrl+C` arrête le serveur. Un Mac Intel ou un Mac sans MPS utilisera le CPU. EasyOCR est configuré en CPU par le code actuel. Ultralytics choisit le périphérique d'inférence disponible automatiquement.

## 5. PaddleOCR (facultatif)

Commence par lancer l'application avec `requirements-mac.txt`. Elle utilise EasyOCR si PaddleOCR n'est pas installé. Sur un Mac Apple Silicon avec Python 3.12, PaddlePaddle publie une roue macOS ARM64. Tu peux essayer d'ajouter le moteur avec :

```bash
python -m pip install paddlepaddle==3.3.1 paddleocr==3.8.0
python -m pip check
```

Sur un Mac Intel, l'installation de PaddlePaddle peut ne pas avoir de roue compatible. Dans ce cas, garde l'installation de base et utilise EasyOCR. N'installe pas PaddleOCR la veille de la présentation sans relancer une image d'essai, car le moteur choisi et le temps de chargement peuvent changer.

## 6. Essai avant la soutenance

1. Ouvre l'application et importe une image de voiture depuis `sample_images/`.
2. Vérifie la détection, la lecture des champs de plaque et le code territorial.
3. Ouvre les images intermédiaires pour vérifier l'affichage.
4. Garde aussi le PDF de présentation sur le Mac pour pouvoir le montrer même si une dépendance doit être réinstallée.

## Éléments propres à Windows

Les poids `.pt` sont des fichiers de modèles et se copient sur macOS. En revanche, `.venv/`, les bibliothèques compilées pour Windows et l'accélération CUDA de la RTX 4060 ne se transfèrent pas. Le Mac installe ses propres dépendances et utilise son processeur ou MPS selon le matériel et la compatibilité effective.
