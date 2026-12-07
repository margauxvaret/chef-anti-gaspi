# Échecs observés

Modèle : `qwen2.5:3b` (local). Niveau 1 : exactitude 0,80 sur 20 questions « dans les documents »,
soit 4 échecs. Diagnostic : `python scripts/diagnostic_echecs.py` (le mot attendu est dans les 4 passages
envoyés au modèle pour les 4 cas).

## Niveau 1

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
- Réponse : « ... il est indiqué de mettre [2] févettes ... » : aucun nombre, le numéro de citation [2] prend sa place.
- Cause probable : confusion du petit modèle entre marqueur de citation et quantité.
- Suite : piste : changer le format des citations.

### doc-01 (feuilles de vigne) : panne d'infrastructure
- Question : « Combien de temps faut-il blanchir les feuilles de vigne dans l'eau bouillante avant de les farcir ? » (attendu : 35)
- Erreur : le serveur d'embeddings d'Ollama a renvoyé une erreur 500 ; le code n'a pas de repli.
- Cause : panne ponctuelle, pas un défaut du RAG (le passage utile est trouvé quand on relance la recherche).
- Suite : repli sur BM25 si les embeddings échouent ; relancer le cas pour confirmer.

## Niveau 2

À compléter avec Gabrielle : au moins un échec (par exemple clarification à 0,00 sur les cas ambigus,
ou une des tâches multi-étapes ratées).
