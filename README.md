# embedkit

Socle d'IA embarquée réutilisable : matériel, registre de modèles, téléchargement épinglé et vérifié, licences, runtimes en processus (ONNX Runtime, llama.cpp). Tout tourne en local, hors ligne une fois les modèles installés, sans PyTorch. Cible actuelle : Mac Intel sous macOS 12 (vérifié sur un MacBook Pro 2015) ; Windows viendra plus tard (non vérifié).

Indépendant des applications qui l'utilisent : [Alrawi](https://github.com/kdev1966/alrawi) (planches de BD en vidéos), [Rexo](https://github.com/kdev1966/Rexo) (outils de studio photo) et Rexo Studio. Chacune épingle une version publiée. Spécification : [`docs/SPEC.md`](docs/SPEC.md).

## Installation

```bash
pip install embedkit-<version>-py3-none-any.whl   # fichier publié avec la version, sha256 dans SHA256SUMS
pip install onnxruntime                            # pour les modèles ONNX
```

La tâche `VLM` demande en plus le programme `llama-mtmd-cli` de llama.cpp : `conda install -c conda-forge llama.cpp`, ou les binaires publiés par llama.cpp (dossier ajouté au `PATH`).

## Modules

| Module | Rôle | État |
|---|---|---|
| `hardware` | CPU, cœurs, RAM, AVX2, accélérateurs, niveau recommandé | ✅ |
| `registry` | manifestes YAML des modèles, validation, choix par tâche et niveau | ✅ |
| `licenses` | refus par défaut des modèles sans licence commerciale | ✅ |
| `store` | téléchargement Hugging Face (reprise, sha256, révision épinglée), cache, hors ligne strict | ✅ |
| `runtimes/onnx` | ONNX Runtime, repli OpenCV DNN (ADR 0003), chargement paresseux, `close()` / `with` | ✅ |
| `tasks.DepthEstimator` | profondeur relative (1 = proche) ; niveau 0 : dégradé vertical | ✅ |
| `bench` | temps et pic de RAM par modèle, chacun dans son processus | ✅ |
| `tasks.TextRecognizer` | lecture d'une ligne de texte (modèles CTC type PaddleOCR), avec la position de chaque caractère lu (`read`) ; niveau 0 : pas de texte | ✅ |
| `tasks.MixedTextRecognizer` | ligne qui mêle une écriture (l'arabe) et des mots latins ou des nombres : le modèle principal lit tout, le modèle latin reprend, tranche par tranche, les mots latins et les nombres dont il est sûr ; sans modèle latin, le principal lit seul | ✅ |
| `tasks.Inpainter` | reconstitution d'une zone masquée (pipeline ONNX type MI-GAN) ; niveau 0 : `cv2.inpaint` (Telea) | ✅ |
| `tasks.Segmenter` | détourage par clics ou cadre (paire ONNX type SAM : encodeur une fois par image, décodeur par invite) ; niveau 0 : GrabCut | ✅ |
| `tasks.Diacritizer` | voyelles de l'arabe (tashkeel, CATT) ; les voyelles saisies l'emportent ; niveau 0 : texte inchangé | ✅ |
| `tasks.SpeechSynthesizer` | voix arabe (tiny-voca, 8 voix, 24 kHz) ; niveau 0 : pas de voix | ✅ |
| `tasks.VLM` | question sur une image, réponse JSON validée (Qwen3-VL par `llama-mtmd-cli`, un processus par question) ; niveau 0 : pas de réponse | ✅ |
| `runtimes/llamacpp` | modèles GGUF vision-langage par `llama-mtmd-cli` (contexte 4096, température 0) | ✅ |

## Commandes

```bash
embedkit hardware                 # la machine et le niveau recommandé
embedkit models list              # modèles déclarés, licence, installés ou non (hors ligne)
embedkit models pull <id>|--all   # télécharger (refuse un modèle non commercial sauf --allow-noncommercial)
embedkit models verify [<id>]     # contrôler le sha256 des fichiers installés
embedkit models bench [<id>]      # temps de chargement, d'inférence et pic de RAM
embedkit licenses audit           # échoue si un modèle n'a pas de licence commerciale
```

## Manifestes

Un fichier YAML par modèle (format : [`docs/SPEC.md`](docs/SPEC.md)). Ordre de lecture, le dernier l'emporte pour un même `id` :

1. `embedkit/models/*.yaml` (livrés avec embedkit) ;
2. les dossiers de `EMBEDKIT_MODELS_PATH` (séparés par `:`, ou `;` sous Windows) ;
3. les dossiers passés par l'application (`Registry(extra_dirs=…)` ou `--models-path`).

Une application déclare ainsi ses propres modèles sans qu'embedkit la connaisse.

Une source peut être un dépôt Hugging Face à un commit épinglé (`repo`, `file`, `revision`) ou une adresse fixe (`url`, `revision` = nom de la publication). Les fichiers annexes (`extras`, par exemple le dictionnaire d'un modèle OCR) ont chacun leur sha256 ; `store.extra_path(m, "dict")` donne leur chemin.

## Variables d'environnement

| Variable | Effet |
|---|---|
| `KDEV_MODELS_DIR` | dossier commun des modèles de toutes les applications (défaut `~/.local/share/kdev-models`, sous Windows `%USERPROFILE%\.local\share\kdev-models`) ; embedkit range les siens dans son sous-dossier `embedkit` |
| `EMBEDKIT_CACHE` | dossier des modèles d'embedkit, prioritaire sur `KDEV_MODELS_DIR` |
| `EMBEDKIT_ONNX_PROVIDERS` | fournisseurs ONNX Runtime, séparés par des virgules (défaut : `CPUExecutionProvider` seul) |
| `EMBEDKIT_OFFLINE=1` | aucune requête réseau |
| `EMBEDKIT_ALLOW_NONCOMMERCIAL=1` | autoriser les modèles sans licence commerciale (avec avertissement) |
| `EMBEDKIT_HF_ENDPOINT` | miroir de Hugging Face |
| `EMBEDKIT_MODELS_PATH` | dossiers de manifestes supplémentaires |

## Exemple

```python
from embedkit.tasks import DepthEstimator

with DepthEstimator.load() as est:   # niveau choisi selon la machine, modèle téléchargé si besoin
    depth = est(image_bgr)           # HxW float32, 1 = le plus proche
```

## Modèles livrés

| Modèle | Tâche | Licence | Mesuré sur la machine de référence |
|---|---|---|---|
| `depth-anything-v2-small` (FP32, 94,5 Mo) | profondeur | Apache 2.0 | 0,57 s de chargement, 536 ms par image 518², 390 Mo de RAM ; ne se charge pas sous OpenCV DNN |
| `paddleocr-arabic-v5-rec` (7,7 Mo + dictionnaire) | OCR, une ligne | Apache 2.0 | 0,19 s de chargement, 20 ms par ligne, 68 Mo de RAM |
| `paddleocr-latin-v5-rec` (8,1 Mo + dictionnaire) | OCR, une ligne (latin accentué, chiffres) | Apache 2.0 | 0,26 s de chargement, 11 ms par ligne, 69 Mo de RAM ; avec le modèle arabe (`MixedTextRecognizer`), bulles Qahwati : 90 % des mots au lieu de 87 % |
| `migan-512` (26,8 Mo) | reconstitution | MIT | 0,35 s de chargement, 0,6 à 1,1 s par case, 850 Mo de RAM |
| `lama-512` (208 Mo) | reconstitution des grandes zones (bulles entières) | Apache-2.0, **usage commercial inconnu** (entraîné sur Places2, conditions non confirmées ; ADR 0032 d'Alrawi) : jamais choisi automatiquement | non mesuré sur la machine de référence ; PC de test Windows (Core i5-3340) : 9,3 s de chargement, 7,9 s par zone 512², 893 Mo de RAM (MI-GAN sur ce PC : 1,3 s et 2,0 s) |
| `mobilesam` (28,2 + 15,7 Mo) | détourage | Apache-2.0 | 0,39 s de chargement, encodeur 0,61 s par case, 560 Mo de RAM |
| `catt-eo-int8` (21,6 Mo) | voyelles de l'arabe | Apache-2.0 | 0,17 s de chargement, 12 ms pour 64 lettres, 91 Mo de RAM |
| `qwen3-vl-2b` (Q4_K_M 1,1 Go + projecteur Q8_0 0,4 Go) | vision-langage | Apache-2.0 | 27 à 37 s par image (128 jetons d'image), 2,3 Go de RAM au plus avec un contexte de 4096 |
| `tiny-voca-arabic-v2.1` (21,4 Mo + `model.json`) | voix | Apache-2.0, **usage commercial inconnu** (données d'entraînement synthétiques d'origine non publiée, ADR 0011 d'Alrawi) | 0,61 s de chargement, 74 ms pour 64 phonèmes, 106 Mo de RAM ; environ 10 fois plus vite que le temps réel |

Machine de référence : MacBook Pro 2015 (i7-4870HQ, 16 Go, macOS 12.7.6), processeur seul.

## Décisions

Les choix d'embedkit ont été pris dans Alrawi et y sont consignés ([`docs/adr/`](https://github.com/kdev1966/alrawi/tree/main/docs/adr)) : ONNX Runtime et le repli OpenCV DNN (ADR 0003), Qwen3-VL-2B et `llama-mtmd-cli` (ADR 0002 et 0013), voix tiny-voca et diacritiseur CATT (ADR 0011).

## Développement

```bash
pip install -e . onnxruntime onnx opencv-python-headless pytest
pytest -q tests                     # les tests sur de vrais modèles sont sautés s'ils ne sont pas installés
ruff check . && ruff format --check . && mypy
```

Il n'y a pas d'intégration continue : la seule cible est le Mac Intel (macOS 12), et GitHub n'en a pas. Tests, style et types tournent sur ce Mac avant chaque commit. Une version se publie depuis ce Mac :

```bash
python -m build --wheel
(cd dist && shasum -a 256 *.whl > SHA256SUMS)
gh release create vX.Y.Z dist/*.whl dist/SHA256SUMS
```

## Licence

Apache-2.0. `embedkit/tasks/_arabic_tts` reprend du code Apache-2.0 (voir son `NOTICE`).
