# Chef anti-gaspi

Assistant de cuisine anti-gaspi (parcours Texte, thème « chef anti-gaspillage », projet
IA générative 2026, groupe 03, Margaux Varet et Gabrielle Dolbeau). 
Dis à notre IA ce qu'il te reste dans le frigo, il te propose une recette du livre de cuisine Wikilivres, cite sa source, prépare la liste de courses pour la recette choisie, et attend ta validation avant d'envoyer.

Quatre niveaux sont comparés sur **le même protocole de test** (48 cas, `tests.jsonl`) :

| Niveau | Description | Fichier | État |
|---|---|---|---|
| 0 | LLM seul (référence) | `src/level0.py` | fait |
| 1 | RAG sur recettes Wikilivres (BM25 + embeddings + RRF, citations, abstention) | `src/level1.py` | fait |
| 2 | Agent outillé (Open Food Facts, conversion d'unités, liste de courses à valider) | `src/level2.py` | fait |
| 3 | Extension « suggestion à partir des restes » (TF-IDF sur les ingrédients, délègue au niveau 2 pour tout le reste) | `src/level3.py` | fait |

Action à valider par l'utilisateur : l'envoi de la liste de courses (rien n'est envoyé sans confirmation explicite,
cliquer sur **Valider l'envoi** ou répondre « oui »).

## Installation

Pré-requis : **Python 3.11**.

Windows (PowerShell) :

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env      ```

Linux / macOS :

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env             
```

Aucune clé d'API n'est dans le dépôt : `.env` est ignoré par git, seul `.env.example` est versionné.

### Modèle local avec Ollama (développement)

```bash
ollama pull qwen2.5:3b        # ou un autre petit modèle gérant les appels d'outils
ollama pull bge-m3            # modèle d'embeddings multilingue (niveau 1)
ollama serve                  # si pas déjà lancé
```

Le code parle le protocole OpenAI-compatible (`src/llm.py`). Pour utiliser l'API partagée du prof, changer
`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` dans `.env`, rien d'autre.

> **Règle d'équité :** les résultats finaux des niveaux 0 à 3 doivent venir du **même modèle**.
> Ne comparez pas un niveau local à un niveau API.

Test sans modèle ni réseau (vérifie seulement que le code tourne) : `LLM_MODEL=mock` et `EMBED_MODEL=mock`
(PowerShell : `$env:LLM_MODEL="mock"; $env:EMBED_MODEL="mock"`).

## Utilisation (interface Streamlit)

```bash
streamlit run app.py
```

Puis dans le navigateur, pose des questions comme :

- « Il me reste des aubergines et des tomates, qu'est-ce que je peux cuisiner ? » (extension niveau 3)
- « Combien de temps faut-il cuire la moussaka ? » (question dans le livre, niveau 1)
- « Prépare la liste de courses de la pipérade pour 4 personnes. » puis **Valider l'envoi** (niveau 2)

L'assistant utilise le niveau 3 par défaut, qui délègue au niveau 2 pour tout ce qui n'est pas une demande de restes, qui lui-même route les questions simples vers le RAG du niveau 1. Un mode « Avancé »
(barre latérale) permet de forcer le niveau 0, 1, 2 ou 3 et d'afficher la trace brute : utile pour la vidéo de démonstration et pour comparer les niveaux.

## Données

- **Recettes** : documents de Wikilivres (« Livre de cuisine »), dans `data/corpus/`, licence CC BY-SA
  (titre, URL et licence conservés dans chaque document).
  Reconstruction : `python scripts/fetch_wikibooks.py --category "Catégorie:..." --limit 150`
  (voir l'en-tête du script ; il espace ses requêtes pour respecter les limites de Wikilivres).
- **Produits** : Open Food Facts (données ODbL), interrogé en direct par `src/tools.py`.

## Reproduire le tableau de résultats

```bash
python eval.py                                 # tous les niveaux sur les 48 cas
python eval.py --levels 1                      # un seul niveau
python eval.py --levels 2 3 --trials 3         # pass^3 sur tâches et extension
python eval.py --only multi_step               # un seul type de cas
python eval.py --only restes                   # les 8 cas de l'extension niveau 3
```

Résultats bruts et traces : `runs/*.jsonl` (un fichier par exécution, par niveau). Tableau agrégé :
`runs/results.md`. Le premier lancement du niveau 1 calcule les embeddings (cache dans `data/index/`,
non versionné).

Variantes du RAG : `RAG_MODE=bm25`, `RAG_MODE=dense` ou `RAG_MODE=hybrid` (voir l'en-tête de
`src/level1.py` pour tous les réglages). Comparaison des trois variantes sur les 25 questions « dans
les documents » : voir `NOTES.md`.

Pour une évaluation sans réseau côté Open Food Facts : `OFF_OFFLINE=1` (n'utilise que
`data/off_cache.json`, versionné pour que le tableau soit reproductible).

### Résultats

Le tableau complet des 4 niveaux sur les 48 cas est dans `runs/results.md`, régénéré à chaque exécution d'`eval.py`. Pour une nouvelle mesure complète : `python eval.py --levels 0 1 2 3 --trials 3`.

## Outils de l'agent (`src/tools.py`)

- `convertir_unites(valeur, de, vers)` : masses, volumes, cuillères, températures et thermostat.
- `chercher_produit(nom)` : recherche Open Food Facts (Search-a-licious, avec repli sur l'API v1), espacée pour respecter la limite de 10 recherches par minute, réponses mises en cache.

Chaque outil renvoie toujours un dictionnaire (`{"ok": True, ...}` ou `{"ok": False, "erreur": "..."}`) et ne lève jamais d'exception, pour que l'agent puisse renvoyer l'erreur au modèle.

Tests des outils (sans réseau) : `python -m unittest test_tools -v`.

## Protocole de test

`tests.jsonl` : **48 cas** (20 dans les documents, 5 hors documents, 10 multi-étapes, 5 ambigus, 8 restes).
Le format est documenté en tête du fichier. **On ne modifie pas le protocole sans prévenir l'autre membre du groupe.**

Métriques : Recall@5 et MRR (recherche), exactitude et source citée (réponses), abstention et demande de clarification, succès des tâches multi-étapes (état final de la liste de courses), suggestion pertinente pour les restes, pass^k, tokens et latence.
