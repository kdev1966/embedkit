# embedkit — spécification

## Manifeste de modèle (`<id>.yaml`)

```yaml
id: migan-512
task: inpaint            # detect | ocr | inpaint | segment | depth | vlm | asr | classify |
                         # tts | diacritize | upscale | restore | colorize
tier: 1                  # 0 classique (sans modèle), 1 léger embarqué, 2 lourd optionnel
runtime: onnx            # onnx | opencv_dnn | llamacpp | whispercpp
source:
  repo: <org>/<repo>     # Hugging Face, à un commit épinglé
  file: migan_pipeline_v2.onnx
  revision: <commit-sha>
  # ou : url: <adresse fixe>, revision: <nom de la publication>
sha256: <hash>
size_mb: 28
extras:                  # fichiers annexes, chacun avec son sha256 (dictionnaire OCR, projecteur VLM…)
  dict: {file: <nom>, sha256: <hash>}
license:
  code: MIT
  weights: <licence des poids>
  commercial: unknown    # true | false | unknown
io:
  input: {image: rgb_uint8, mask: gray_uint8}
  output: {image: rgb_uint8}
  resolution: 512
notes: "Conçu pour mobile."
```

## API Python (contrat stable)

```python
from embedkit import hardware
from embedkit.tasks import DepthEstimator, MixedTextRecognizer, Segmenter, TextRecognizer, VLM

profile = hardware.probe()               # CPU, RAM, AVX2, accélérateurs, niveau recommandé
with Segmenter.load() as seg:            # le meilleur modèle autorisé pour la machine
    mask = seg(image, box=(x, y, w, h))  # numpy en entrée et en sortie
    mask = seg(image, points=[(x, y, 1), (x2, y2, 0)])  # clics positifs / négatifs

with TextRecognizer.load("paddleocr-arabic-v5-rec") as rec:
    text, conf = rec(line)               # une ligne de texte, encre sombre sur fond clair
    reading = rec.read(line)             # LineReading : texte, confiance, caractères lus
                                         # (tranche, caractère, probabilité), nombre de tranches
with MixedTextRecognizer.load(main="paddleocr-arabic-v5-rec") as rec:
    text, conf = rec(line)               # arabe + mots latins et nombres du modèle latin,
                                         # fusionnés tranche par tranche (depuis 0.2.0)

vlm = VLM.load("qwen3-vl-2b")
data = vlm.ask(image, prompt, schema=SCHEMA)  # réponse JSON validée contre le schéma
```

## Exigences

- **EK-1** : téléchargement depuis Hugging Face (HTTP simple, sans dépendance lourde), avec reprise, vérification sha256 et révision épinglée. Modèles rangés une fois par machine dans `~/.local/share/kdev-models/embedkit`, partagés par toutes les applications (`KDEV_MODELS_DIR` ou `EMBEDKIT_CACHE` pour un autre dossier).
- **EK-2** : mode **hors ligne** strict (`EMBEDKIT_OFFLINE=1`) : aucune requête réseau.
- **EK-3** : politique de licences : `commercial: true` requis par défaut. `--allow-noncommercial` lève la restriction, avec un avertissement.
- **EK-4** : choix automatique du niveau selon `hardware.probe()` et les budgets de RAM. Repli gracieux (niveau 1 → 0) avec un message clair.
- **EK-5** : chaque tâche expose la même interface quel que soit le modèle (images NumPy `HxWx3 uint8`).
- **EK-6** : `embedkit models bench` mesure le temps et le pic de RAM de chaque modèle installé.
- **EK-7** : chargement paresseux et libération explicite (`close()` ou `with`), pour tenir dans 16 Go.
- **EK-8** : sortie structurée des VLM : schéma JSON passé à llama.cpp et réponse validée (`embedkit.schema`).
- **EK-9** : aucune dépendance à PyTorch ni à transformers à l'exécution.
- **EK-10** : la tâche `segment` accepte une boîte **ou** des clics (positifs et négatifs).
- **EK-11** : ONNX Runtime sur le processeur seul par défaut (`EMBEDKIT_ONNX_PROVIDERS` pour d'autres) : le fournisseur CoreML échoue sur l'iMac 2015.
- **EK-12** : cible actuelle le Mac Intel (macOS 12) ; Windows plus tard. D'ici là, aucun chemin ni programme propre à un seul système hors de `hardware` et des runtimes.
- **EK-13** : embedkit ne dépend d'aucune application qui l'utilise. Une application déclare ses propres modèles par ses dossiers de manifestes.
