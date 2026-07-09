# Système d'analyse de risque client bancaire

Application de bureau (Tkinter) qui utilise un neurone artificiel (régression logistique implémentée "from scratch" avec NumPy) pour prédire si un client bancaire est un **bon payeur** ou un **client à risque**, à partir de son revenu mensuel et du montant du prêt demandé.

## Fonctionnalités

- **Entraînement d'un modèle de régression logistique** (descente de gradient, 1000 itérations) sur un jeu de données simulé généré avec `make_blobs` (200 clients répartis en 2 groupes).
- **Interface graphique Tkinter** permettant de saisir le revenu mensuel et le montant du prêt d'un nouveau client, puis d'obtenir une prédiction instantanée.
- **Visualisations Matplotlib** accessibles via des boutons :
  - Distribution des clients (nuage de points revenu / prêt, coloré par classe).
  - Évolution de la fonction de perte (log loss) au fil des itérations.
  - Courbe de la fonction sigmoïde.
  - Animation montrant l'évolution de la frontière de décision au cours de l'entraînement.

## Structure du code

| Fonction | Rôle |
|---|---|
| `initialisation(X)` | Initialise les poids `w` et le biais `b` |
| `modele(X, w, b)` | Calcule la sortie du neurone (sigmoïde de `X·w + b`) |
| `log_loss(A, y)` | Calcule l'erreur (entropie croisée binaire) |
| `gradients(A, X, y)` | Calcule les gradients `dw` et `db` |
| `update(...)` | Met à jour `w` et `b` (descente de gradient) |
| `prediction(X, w, b)` | Retourne la classe prédite (True/False) |
| `neurone_banque(...)` | Boucle d'entraînement complète, avec historique des pertes et des paramètres |
| `afficher_graphique()` | Affiche la distribution des clients |
| `afficher_evolution_modele()` | Affiche la courbe de log loss |
| `afficher_fonction_sigmoide()` | Affiche la fonction sigmoïde |
| `afficher_animation()` | Anime la frontière de décision |
| `predire_client()` | Callback du bouton "Prédire", relié à l'interface |

## Prérequis

```bash
pip install numpy scikit-learn matplotlib
```

`tkinter` est généralement inclus avec Python (sur certaines distributions Linux, il faut l'installer séparément, ex. `sudo apt install python3-tk`).

## Utilisation

```bash
python nom_du_fichier.py
```

1. Une fenêtre s'ouvre avec deux champs : montant demandé et revenu mensuel (en milliers de FCFA).
2. Cliquer sur **"Prédire le profil du client"** pour obtenir le résultat (Bon payeur / Client à risque).
3. Utiliser les autres boutons pour explorer les visualisations du modèle.

## Notes

- Les données sont **entièrement simulées** (via `make_blobs`) et le modèle n'a donc aucune valeur prédictive réelle ; il s'agit d'un projet pédagogique illustrant les bases de la régression logistique.
- Les libellés des champs "Montant demandé" et "Revenu mensuel" dans l'interface sont inversés par rapport à l'ordre des colonnes utilisées à l'entraînement (`(revenu, prêt)` dans `make_blobs`, mais `(revenu, pret) = (entry_revenu, entry_pret)` dans `predire_client`) — à vérifier/corriger selon le comportement attendu.
- `random_state=42` garantit la reproductibilité du jeu de données simulé, mais l'initialisation des poids (`np.random.randn`) n'est pas fixée par une seed, donc l'entraînement peut légèrement varier d'une exécution à l'autre.
