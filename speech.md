# VisShop AI — Discours de Présentation (10 Slides)

Support oral complet et structuré en français pour présenter les 10 slides de [`docs/presentation.html`](docs/presentation.html).

---

## Slide 1 — Page de Titre : VisShop AI
**Objectif :** Introduire le sujet, le nom du projet et son positionnement technique et éthique dès les premières secondes.

> **À dire à l'oral :**
> « Bonjour à tous. Aujourd'hui, nous présentons **VisShop AI**, un système intelligent de surveillance retail conçu pour détecter en temps réel les comportements suspects de dissimulation d'articles en magasin grâce à la Vision par Ordinateur.
> L'architecture repose sur un pipeline en 6 étapes combinant **YOLOv11n/v8n** pour la détection, **DeepSORT** pour le suivi multi-personnes, **MediaPipe Pose** pour l'analyse du squelette et des mains sur des zones d'intérêt individuelles, le tout validé par une suite de **34 tests automatisés `pytest`**.
> Point essentiel dès le départ : VisShop AI respecte une approche *Human-in-the-Loop* sans aucune reconnaissance faciale. Il ne désigne pas de coupable : il assiste les agents de sécurité en signalant les anomalies à vérifier manuellement. »

---

## Slide 2 — Statistiques & Contexte Économique
**Objectif :** Justifier l'intérêt économique et opérationnel du projet à partir de données réelles du secteur.

> **À dire à l'oral :**
> « Pour comprendre l'enjeu, appuyons-nous sur les chiffres de l'étude de référence *NRF National Retail Security Survey* :
> - La démarque inconnue (*retail shrink*) atteint **112,1 milliards de dollars** de pertes annuelles, contre 93,9 milliards l'année précédente, ce qui représente en moyenne **1,6 %** du chiffre d'affaires des enseignes.
> - Comme le montre le graphique, **36 %** de ces pertes proviennent directement du **vol externe** (*shoplifting* et criminalité organisée) et **29 %** du vol interne, soit **65 %** liés au vol au total, devant les erreurs de processus (27 %) et autres écarts (8 %).
> - Face à cela, la vidéosurveillance classique montre ses limites : un opérateur humain perd rapidement sa vigilance devant des dizaines d'écrans CCTV, les images sont souvent exploitées *a posteriori* après le vol, et les zones autonomes comme les caisses en libre-service augmentent l'exposition au risque. »

---

## Slide 3 — Problématique & Verrous Techniques
**Objectif :** Poser la question scientifique centrale et expliquer les difficultés techniques à résoudre.

> **À dire à l'oral :**
> « Notre problématique centrale est donc la suivante : *comment détecter en temps réel des gestes de dissimulation sur des flux multi-personnes avec un minimum de fausses alertes et sans recourir à la reconnaissance faciale ?*
> Ce problème soulève quatre verrous techniques majeurs :
> 1. **L'ambiguïté de la pose seule :** un client qui met la main dans sa poche pour prendre son téléphone ou ses clés produit presque le même mouvement qu'une dissimulation. Une approche uniquement basée sur le squelette génère donc trop de faux positifs.
> 2. **Les occlusions et la disparition d'objet :** dès qu'un produit est glissé sous une veste ou dans un sac à dos, YOLO cesse de le voir. Il faut donc mémoriser l'article avant sa disparition.
> 3. **La variabilité d'échelle et de FPS :** la distance entre le client et la caméra varie, tout comme la fréquence d'images des vidéos (15, 30 ou 60 FPS).
> 4. **L'exigence éthique et le temps réel :** garantir zéro stockage biométrique tout en restant fluide sur CPU ou GPU. »

---

## Slide 4 — Solution Proposée & Objectifs
**Objectif :** Présenter les comportements ciblés par VisShop AI, les seuils configurés et les objectifs de qualité.

> **À dire à l'oral :**
> « Pour répondre à ces verrous, VisShop AI cible **3 comportements de dissimulation** configurés dans `config/thresholds.yaml` :
> - **Pocket Concealment** (dissimulation en poche, seuil `0.65`),
> - **Under-Clothing Concealment** (dissimulation sous les vêtements, seuil `0.65`),
> - **Backpack Concealment** (dissimulation dans un sac à dos, seuil `0.68`).
>
> Nos cibles industrielles définies dans `docs/evaluation.md` visent une **précision ≥ 92 %**, un **rappel ≥ 87 %**, moins de **2,0 fausses alertes par heure** et une **latence d'alerte inférieure à 2,5 secondes**.
> Le principe clé de notre solution est la **fusion Pose + Contact Objet** : si aucun objet n'a été touché, le score de pose seule reste plafonné à `0.55` (`pose_only_max_score`), ce qui empêche le déclenchement de fausses alertes sur des clients ordinaires. »

---

## Slide 5 — Architecture Globale du Système
**Objectif :** Présenter l'organisation modulaire du code en 3 couches.

> **À dire à l'oral :**
> « Sur le plan logiciel, le système est structuré en **3 couches découplées** :
> 1. **La couche Ingestion & Configuration :** `VideoCaptureStream` gère les flux USB, RTSP, caméras IP et fichiers vidéo, tandis que les fichiers YAML dans `config/` (`settings.yaml`, `thresholds.yaml`, `camera_config.yaml`) centralisent tous les paramètres.
> 2. **Le cœur Vision (`SurveillancePipeline` dans `core/pipeline.py`) :** il coordonne les 6 étapes de traitement. L'interface abstraite `BaseBehaviorClassifier` permet de remplacer à terme le classifieur cinématique par un modèle ML sans modifier le reste du pipeline.
> 3. **La couche Stockage & Sortie :** les événements et décisions sont enregistrés dans une base **SQLite** thread-safe en mode **WAL** (`storage/visshop.db`), accompagnés des captures JPEG d'alerte (`storage/snapshots/`) et du flux vidéo annoté (`run_video.py`). »

---

## Slide 6 — Pipeline de Traitement : Étapes 1 à 4 (Perception & Tracking)
**Objectif :** Détailler les quatre premières étapes qui transforment chaque image en personnes suivies avec leur squelette et les objets détectés.

> **À dire à l'oral :**
> « Voyons maintenant les 4 premières étapes du pipeline :
> - **Étape 1 (`video_capture.py`) :** acquisition de l'image avec reconnexion automatique et détection de la cadence native `source_fps` de la vidéo.
> - **Étape 2 (`yolo_detector.py`) :** détection en temps réel par **YOLOv11n** (avec bascule automatique sur **YOLOv8n**). Le modèle sépare les personnes, les sacs (`backpack`, `handbag`, `suitcase`) et les articles de rayon, tout en ignorant les objets fixes comme les chaises ou les tables (`ignored_object_classes`).
> - **Étape 3 (`deepsort_tracker.py`) :** suivi multi-personnes avec **DeepSORT** et embeddings **MobileNet**, attribuant un `track_id` persistant non biométrique même en cas de courte occlusion (`max_age: 30`).
> - **Étape 4 (`pose_estimator.py`) :** extraction de **MediaPipe Pose** sur un recadrage individuel (**ROI Crop** avec une marge de 15 %) autour de chaque personne suivie. Ce découpage évite que les personnes se perturbent mutuellement et inclut une estimation proportionnelle des hanches en cas d'occlusion partielle. »

---

## Slide 7 — Pipeline : Étape 5 (Contact Objet, Dissimulation & Classification)
**Objectif :** Expliquer le cœur décisionnel qui relie les mains, les objets et les comportements de dissimulation.

> **À dire à l'oral :**
> « L'étape 5 est le cœur décisionnel du projet, divisé en trois composants :
> - **5a. `ObjectTouchDetector` :** mesure la distance entre les points de la main (index, pouce, auriculaire, poignet et centre de paume estimé) et la boîte de chaque article (`max(35 px, 0.04 × diag)`), ainsi que le contact entre deux objets (par exemple un article contre un sac à dos à moins de `15 px`).
> - **5b. `ObjectConcealmentTracker` :** mémorise la position initiale de chaque article et évalue deux règles précises :
>   - **Règle 1 (`near_body_stable`, boost `0.85`) :** l'article a quitté sa position initiale et reste collé au torse ou à un sac porté pendant au moins `8` frames.
>   - **Règle 2 (`hidden`, boost `0.90`) :** l'article a été touché pendant au moins `2` frames, puis disparaît pendant `4` frames dans la zone du corps ou du sac, loin des bords de l'écran (`12 px`).
>   - Avec `sticky_suspicious`, l'état suspect reste verrouillé tant que la personne est suivie.
> - **5c. `KinematicRuleBehaviorClassifier` :** normalise les distances par la hauteur du torse (`0.35`) pour être invariant à l'échelle, calcule les 3 scores (`pocket_score`, `clothing_score`, `backpack_score`) et applique le plafonnement à `0.55` s'il n'y a eu aucun contact objet. Le tableau résume concrètement ces 4 scénarios. »

---

## Slide 8 — Pipeline : Étape 6 (Filtrage 4 Niveaux, Adaptation FPS & Alertes)
**Objectif :** Expliquer la stabilisation temporelle, l'adaptation dynamique au FPS et la génération des alertes visuelles et enregistrées.

> **À dire à l'oral :**
> « L'étape 6 garantit la robustesse temporelle avant d'émettre une alerte :
> - **Le filtre à 4 niveaux (`false_alert_filter.py`) :**
>   1. *Durée minimale :* au moins `3` observations.
>   2. *Lissage WMA :* moyenne mobile pondérée sur `15` frames favorisant les observations récentes.
>   3. *Hystérésis :* activation à `0.60` et seuil bas à `0.35` (ou maintien par `sticky_active`) pour éviter les clignotements.
>   4. *Cooldown anti-spam :* `3.0` secondes entre deux enregistrements d'alerte pour un même comportement.
> - **L'adaptation automatique au FPS (`pipeline.py`) :** comme les seuils sont calibrés pour `30 FPS`, le pipeline calcule `fps_scale = source_fps / 30.0`. Par exemple, sur une vidéo à **60 FPS** (`2.0×`), `disappear_confirm_frames` passe automatiquement de `4` à `8` et `near_body_stable_frames` de `8` à `16`. À **15 FPS** (`0.5×`), ils sont divisés par deux.
> - Enfin, **`AlertManager`** sauvegarde un snapshot annoté et journalise l'incident en base avec le statut `pending_review`, tandis que **`VideoOverlayRenderer`** affiche une boîte **verte (`Normal`)** ou **rouge (`Suspicious`)** avec l'objet caché `[HIDDEN: OBJET]` et le squelette coloré. »

---

## Slide 9 — Validation Technique, Base de Données & Éthique
**Objectif :** Prouver la fiabilité technique du code implémenté et son respect des bonnes pratiques de données.

> **À dire à l'oral :**
> « Pour valider le système, nous avons mis en place une suite de **34 tests automatisés `pytest` qui passent à 100 %**. Ils couvrent la détection YOLO, le suivi DeepSORT, le ROI Pose, le détecteur de contact, le tracker de dissimulation, le classifieur cinématique, le filtre à 4 niveaux, l'adaptation 15/60 FPS, la base SQLite et le pipeline complet de bout en bout.
> Côté données (`database/schema.sql`), les 3 tables (`cameras`, `events`, `alert_status_history`) assurent un historique d'audit immuable des décisions des opérateurs (`verified_suspicious`, `false_alarm`, `resolved`).
> Enfin, sur le plan éthique, il n'y a **aucune biométrie faciale**, une purge automatique des données après **30 jours**, et aucune métrique ML n'est fabriquée tant qu'une évaluation sur dataset annoté n'est pas réalisée. »

---

## Slide 10 — Conclusion & Perspectives d'Évolution
**Objectif :** Clore sur les acquis du projet et ouvrir vers la feuille de route industrielle.

> **À dire à l'oral :**
> « En conclusion, VisShop AI fournit un pipeline complet, modulaire et explicable en 6 étapes. Le couplage entre pose squelettique, contact objet, suivi de disparition et adaptation dynamique au FPS permet de détecter la dissimulation tout en limitant fortement les faux positifs.
> Pour la suite, notre feuille de route (`PLAN.md` et `docs/evaluation.md`) s'articule autour de quatre axes :
> 1. **Apprentissage ML/DL spatio-temporel :** exploiter `BaseBehaviorClassifier` pour intégrer des modèles entraînés tels que **XGBoost** (avec explicabilité SHAP), **LSTM/GRU** ou **ST-GCN / ActionFormer**.
> 2. **Évaluation empirique stricte :** entraîner et benchmarker sur *Kaggle Shoplifting* et *UCF-Crime* avec une séparation stricte par scène (70/15/15) afin de mesurer Précision, Rappel, ROC-AUC et faux positifs par heure.
> 3. **Optimisation Edge :** ingestion vidéo asynchrone multi-threads, option **ByteTrack**, et export **ONNX / TensorRT (FP16)** pour viser 25 FPS et plus sur GPU/Jetson.
> 4. **Déploiement complet :** API **FastAPI + WebSockets**, génération de clips vidéo de preuve (±5 s), éditeur de zones sensibles par polygones ROI, dashboard React et conteneurisation Docker.
>
> Merci pour votre attention. Nous sommes prêts pour vos questions et une démonstration en direct. »
