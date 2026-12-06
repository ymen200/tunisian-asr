# Tunisian ASR — Fine-tuning de Whisper sur TunSwitchTO

Notebook : [`TnASR.ipynb`](./TnASR.ipynb)  
Environnement : Google Colab (GPU)  
Modèle de base : [`openai/whisper-small`](https://huggingface.co/openai/whisper-small)  
Corpus : **TunSwitchTO** (arabe tunisien / code-switching)

Ce projet met en place une chaîne complète de **reconnaissance automatique de la parole (ASR)** pour le dialecte tunisien : nettoyage des données, fine-tuning de Whisper, évaluation (WER/CER), gestion des répétitions, explicabilité (XAI) et résumé de transcription via un LLM.

---

## Objectif

Adapter Whisper (préentraîné principalement sur de l’arabe standard) au **dialecte tunisien**, en s’appuyant sur le corpus TunSwitchTO, puis analyser la qualité des prédictions et enrichir la sortie avec un résumé généré par un grand modèle de langage.

---

## Contenu du notebook (parcours)

### 1. Compréhension et préparation des données

- Installation des outils (`7zip`, `librosa`, `pandas`, etc.)
- Décompression de `TunSwitchTO.zip` (train / dev) et de `test_wavs.zip` (test)
- Exploration des CSV (`train.csv`, `dev.csv`, `test.csv`) : colonnes `ID`, `wav`, `wrd` (transcription), `duration`
- Visualisations :
  - distribution des **durées audio**
  - distribution des **longueurs de transcription** (nombre de mots)

### 2. Nettoyage et normalisation des chemins

Le premier contrôle montrait que **tous** les fichiers audio semblaient manquants. Causes identifiées :

| Problème | Correction |
|----------|------------|
| Préfixe `audio_files/` dans les chemins CSV | Suppression du préfixe |
| Caractère `:` dans les noms (fichiers réels avec `_`) | Remplacement `:` ? `_` |
| Chemins absolus serveur pour le test (`/gpfsscratch/...`) | Alignement sur l’archive `test_wavs` |
| Extension `.wav` parfois absente | Ajout si nécessaire |

Fichiers finaux produits :

- `train_normalized_clean_v2.csv`
- `dev_normalized_clean_v2.csv`
- `test_normalized_clean_v2.csv`

Colonnes retenues : `wrd`, `duration`, `wav_normalized`  
Résultat : **0 fichier manquant** sur les trois splits, unicité des noms vérifiée.

### 3. Exploration et contrôle qualité audio

- Écoute d’exemples (IPython `Audio`)
- Contrôle qualité (`librosa`) sur un échantillon (jusqu’à 50 fichiers / split) :
  - silence presque total
  - durée réelle vs durée CSV (écart > 0,2 s)
  - fichiers trop courts (< 0,3 s)

### 4. Construction du dataset Hugging Face

Conversion des CSV en `DatasetDict` :

| Split | Rôle | Nb. d’audios | Durée moyenne |
|-------|------|--------------|---------------|
| train | Entraînement | 2 128 | ~4,22 s |
| validation (dev) | Validation | 67 | ~3,96 s |
| test | Évaluation | 344 | ~4,13 s |

- Colonne `wrd` ? `text`
- Colonne audio castée en `Audio(sampling_rate=16000)`
- Conservation de `text` + `audio`

### 5. Modèle et prétraitement

- Modèle : **Whisper-small**
- Processor configuré en **arabe** (`language="ar"`, `task="transcribe"`) — langue native Whisper la plus proche du tunisien
- Audio 16 kHz ? spectrogramme **log-Mel** (80 bandes)
- Texte ? tokens ; padding labels remplacé par `-100` (ignoré dans la loss)
- **Data collator** personnalisé : padding dynamique des features (0) et des labels (-100)

### 6. Fine-tuning

Entraînement avec `Seq2SeqTrainer` (suivi Weights & Biases possible).

| Hyperparamètre | Valeur |
|----------------|--------|
| Batch train / eval | 8 / 2 |
| Accumulation de gradient | 2 (batch effectif = 16) |
| Époques | 10 |
| Learning rate | 1e-4 |
| Warmup | 500 pas |
| Précision | fp16 |
| Save / eval / log | tous les 200 / 200 / 100 pas |

- Durée approximative : **~1 h 50** (~1 330 pas)
- Loss d’entraînement : de **~2,31** à **~0,008**
- Modèle + processor sauvegardés puis compressés (`whisper_finetuned_ar.zip`)

### 7. Évaluation (WER / CER)

Métriques calculées avec `evaluate` / `jiwer` sur les **344** audios de test :

- **WER** (Word Error Rate) = (S + D + I) / N  
- **CER** (Character Error Rate)

> Attention : sans limite de génération (`max_new_tokens`), le modèle peut produire des **répétitions massives**, ce qui fausse fortement le WER. Il est recommandé de recalculer les métriques avec une limite adaptée.

### 8. Analyse des erreurs : répétitions de tokens

Problème observé : transcription globalement correcte mais boucles du type « ? ?????… ».

Causes évoquées :

- absence claire de token de fin (EOS)
- décodage greedy qui amplifie les boucles
- features parfois bruitées

Solutions testées :

1. Limiter `max_new_tokens`
2. Post-traitement (mots consécutifs identiques, regex ciblée)
3. Calibrage dynamique : `max_new_tokens ? durée × ratio × marge`  
   (corrélation durée / nb tokens ? **0,90** ; ~6,4 tokens/s en moyenne)

### 9. Explicabilité (XAI)

Trois approches explorées :

1. **Saliency (gradient)** — importance temporelle via le gradient de la loss sur les features log-Mel  
2. **Confiance par token** — probabilités softmax ; confiance globale ~0,84 ; zones d’incertitude souvent liées aux répétitions  
3. **Occlusion** — segments de 0,5 s remplacés par du silence ; impact mesuré par le nombre de mots modifiés

### 10. Intégration LLM

Pipeline final :

```text
Audio ? Whisper fine-tuné ? nettoyage ? LLM ? rapport / résumé
```

La transcription peut être envoyée à un LLM (compatible API OpenAI) pour produire un rapport structuré en français et/ou un résumé en dialecte tunisien.

---

## Prérequis pour relancer le notebook

1. Compte **Google Colab** avec GPU (T4 ou mieux)
2. Archives de données :
   - `TunSwitchTO.zip`
   - `test_wavs.zip`
3. Dépendances principales (déjà dans le notebook) :
   - `transformers`, `datasets`, `accelerate`, `evaluate`
   - `librosa`, `soundfile`, `jiwer`, `sentencepiece`
   - `torch` (GPU)

### Lancer sur Colab

1. Ouvre `TnASR.ipynb` dans Colab  
2. Active un runtime GPU  
3. Place / monte les archives aux chemins attendus (`/content/...`)  
4. Exécute les cellules dans l’ordre

---

## Structure des données après nettoyage

```text
TunSwitchTO/
??? train_normalized_clean_v2.csv
??? dev_normalized_clean_v2.csv
??? test_normalized_clean_v2.csv
??? *.wav                    # audios train / dev

test_wavs/
??? *.wav                    # audios test
```

Exemple de ligne CSV :

| wrd | duration | wav_normalized |
|-----|----------|----------------|
| transcription en tunisien | 4.2 | 10_20_45_i09.wav |

---

## Limites et pistes d’amélioration

- **Surapprentissage** : corpus relativement petit (~2 128 exemples train) ; activer une vraie évaluation périodique (`eval_strategy="steps"`, early stopping)
- **Validation** : seulement 67 exemples ? suivi peu stable
- **Génération** : utiliser `max_new_tokens`, `no_repeat_ngram_size` ou beam search ; normaliser le texte avant WER
- **Modèle** : essayer Whisper-medium/large, LoRA, SpecAugment / augmentation audio
- **Code-switching** : mieux traiter l’alternance arabe tunisien / français propre à TunSwitch
- **Sécurité** : ne jamais committer de clés API ; utiliser les secrets Colab ou des variables d’environnement

---

## Conclusion

Le notebook couvre le cycle complet d’un projet ASR dialectal :

1. Diagnostic et réparation des données  
2. Fine-tuning de Whisper-small  
3. Évaluation et analyse du décodeur  
4. Explicabilité  
5. Valorisation de la transcription via un LLM  

Le point le plus important à consolider est la **fiabilité de la mesure de performance** (contrôle des répétitions à la génération) et le **suivi de validation** pour limiter le surapprentissage.

---

## Auteur / dépôt

- Notebook : `TnASR.ipynb`
- Dépôt : [ymen200/tunisian-asr](https://github.com/ymen200/tunisian-asr)
