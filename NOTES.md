# Échecs observés et choix mesurés

Modèle : `qwen2.5:3b` (local). Les diagnostics sont reproductibles avec
`python scripts/diagnostic_echecs.py` et `python scripts/comparer_variantes.py`.

## Niveau 1 : 4 échecs sur 20 questions « dans les documents » (exactitude 0,80)

Dans les 4 cas, le mot attendu est dans les passages envoyés au modèle : la recherche
est bonne, c'est la génération qui échoue. Diagnostic : voir `scripts/diagnostic_echecs.py`.

### doc-12 (goulash) : faux refus
- Question : « Quel légume de la famille des choux est ajouté dans le goulash ? » (attendu : navet)
- Réponse : « Je ne trouve pas la réponse dans les documents. » alors que « navet » est dans les passages.
- Cause : le petit modèle ne fait pas le lien entre la description (« famille des choux ») et le mot de la recette.
- Suite : limite assumée ; piste : consigne d'abstention moins stricte.

### doc-14 (harira) : faux refus
- Question : « Quelle matière grasse particulière met-on dans la harira ? » (attendu : smen)
- Réponse : même refus, alors que « smen » est dans les passages.
- Cause : question indirecte + mot rare.
- Suite : idem.

### doc-15 (pan bagnat) : citation confondue avec la quantité
- Question : « Combien de févettes faut-il pour 4 pains ronds dans la recette du pan bagnat ? » (attendu : 16)
- Réponse : « … il est indiqué de mettre [2] févettes … » : aucun nombre, le numéro de citation [2] prend sa place.
- Cause probable : confusion du petit modèle entre marqueur de citation et quantité.
- Suite : piste : changer le format des citations.

### doc-01 (feuilles de vigne) : panne d'infrastructure
- Question : « Combien de temps faut-il blanchir les feuilles de vigne dans l'eau bouillante avant de les farcir ? » (attendu : 35)
- Erreur : le serveur d'embeddings d'Ollama a renvoyé une erreur 500 ; le code n'a pas de repli.
- Cause : panne ponctuelle, pas un défaut du RAG (le passage utile est trouvé quand on relance la recherche).
- Suite : repli sur BM25 si les embeddings échouent ; relancer le cas pour confirmer.

## Niveau 1 : comparaison des trois variantes de recherche

Mêmes 25 questions « dans les documents ». Variable `RAG_MODE`.

| Variante | Exactitude | Abstention | Tokens/requête | Latence (s) |
|---|---|---|---|---|
| bm25 | 0,60 | 0,20 | 1 049 | 34,9 |
| dense | 0,64 | 0,20 | 1 079 | 31,7 |
| hybrid (BM25 + dense + RRF) | **0,68** | 0,20 | 1 068 | **52,1** |

Lecture : hybride gagne 4 à 8 points d'exactitude, pour environ 50 % de latence en plus. Les abstentions sont identiques, donc les cas ratés sont des cas où le bon chunk n'arrivait pas assez en tête, pas des cas sans réponse. Choix retenu : **hybride**, parce que l'exactitude compte plus que la latence sur ce projet et que la différence tient surtout au coût du calcul des deux ensembles de scores.

## Niveau 2

À compléter avec Gabrielle après la mesure finale : au moins un échec caractéristique (par exemple clarification à 0,00 sur les cas ambigus, ou une des tâches multi-étapes ratée).

## Niveau 3 (extension « suggestion à partir des restes »)

Les 8 cas « restes » (`rest-01` à `rest-08`) obtiennent **suggestion pertinente 1,00 et source citée 1,00**.
Deux problèmes observés et corrigés en cours d'implémentation.

### Le petit modèle inventait des faits sur les recettes (corrigé)
Première version : le LLM recevait les 3 recettes classées et devait écrire la liste. Il se trompait sur les ingrédients : pour rest-03 (thon + œufs) il écrivait « le Pan bagnat ne nécessite pas d'œufs » alors que la recette en contient. Il mélangeait aussi les numéros de citation (« [B1] », « [T[1]] ») et recopiait la recette entière (Pad Thai complet).

Correction : le **code** construit la liste des recettes (titres, ingrédients utilisés, ingrédients non utilisés), à partir du corpus. Le LLM n'écrit plus qu'un « Conseil du chef» de deux phrases pour choisir une recette, écarté s'il ne nomme aucune des recettes proposées. Gain : les faits affichés sont exacts même si le modèle se trompe, et la latence passe de 54 s à environ 19 s (moins de tokens envoyés au modèle).

### Le modèle débordait sur le conseil (corrigé)
Deuxième version : le modèle enchaînait plusieurs recettes ou répétait la même phrase. Correction :
`_nettoyer_conseil` garde au plus deux phrases distinctes.

### Limite restante (modèle, pas l'extension)
Les conseils du modèle restent parfois creux (« exactement les ingrédients que vous avez ») ou discutables (« fait uniquement avec du thon et des œufs »). Les faits de la liste restent justes.