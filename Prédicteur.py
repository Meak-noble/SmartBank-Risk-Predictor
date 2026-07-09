import numpy as np
import tkinter as tk
from tkinter import messagebox
from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# --- Fonctions du modèle ---

def initialisation(X):
    w = np.random.randn(X.shape[1], 1) * 0.01
    b = np.zeros((1,))
    return w, b

def modele(X, w, b):
    Z = X.dot(w) + b
    A = 1 / (1 + np.exp(-Z))
    return A

def log_loss(A, y):
    eps = 1e-15
    return (1 / len(y)) * np.sum(-y * np.log(A + eps) - (1 - y) * np.log(1 - A + eps))

def gradients(A, X, y):
    dw = (1 / len(y)) * np.dot(X.T, A - y)
    db = (1 / len(y)) * np.sum(A - y)
    return dw, db

def update(dw, db, w, b, learning_rate):
    w = w - learning_rate * dw
    b = b - learning_rate * db
    return w, b

def prediction(X, w, b):
    A = modele(X, w, b)
    return A >= 0.5

# --- Entraînement avec historique ---
def neurone_banque(X, y, learning_rate=0.01, n_d_apprentissage=1000):
    w, b = initialisation(X)
    losses = []
    params = []
    for i in range(n_d_apprentissage):
        A = modele(X, w, b)
        loss = log_loss(A, y)
        dw, db = gradients(A, X, y)
        w, b = update(dw, db, w, b, learning_rate)
        losses.append(loss)
        params.append((w.copy(), b.copy()))
    return w, b, losses, params


# --- Jeu de données simulé ---
X, y = make_blobs(
    n_samples=200,
    n_features=2,
    centers=[(400, 800), (200, 1500)],
    cluster_std=80,
    random_state=42
)
y = y.reshape((y.shape[0], 1))
w, b, losses, params = neurone_banque(X, y)


# --- Fonctions d'affichage ---

def afficher_graphique():
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='bwr', alpha=0.7)
    plt.xlabel("Revenu mensuel (en milliers FCFA)")
    plt.ylabel("Montant du prêt (en milliers FCFA)")
    plt.title("Distribution des clients bancaires")
    plt.show()

def afficher_evolution_modele():
    plt.plot(losses, color='purple')
    plt.title("Évolution du modèle (log loss)")
    plt.xlabel("Itérations")
    plt.ylabel("Perte (log loss)")
    plt.grid(True)
    plt.show()

def afficher_fonction_sigmoide():
    z = np.linspace(-10, 10, 200)
    sig = 1 / (1 + np.exp(-z))
    plt.plot(z, sig, color='darkorange')
    plt.title("Fonction Sigmoïde")
    plt.xlabel("z")
    plt.ylabel("σ(z)")
    plt.grid(True)
    plt.show()


def afficher_animation():
    fig, ax = plt.subplots()
    ax.set_title("Évolution de la frontière de décision")
    ax.set_xlabel("Revenu mensuel (en milliers FCFA)")
    ax.set_ylabel("Montant du prêt (en milliers FCFA)")
    scatter = ax.scatter(X[:, 0], X[:, 1], c=y.flatten(), cmap='bwr', alpha=0.7)
    
    line, = ax.plot([], [], 'k-', lw=2)

    x_min, x_max = X[:, 0].min() - 50, X[:, 0].max() + 50
    y_min, y_max = X[:, 1].min() - 50, X[:, 1].max() + 50
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    def init():
        line.set_data([], [])
        return line,

    def update(frame):
        w, b = params[frame]
        x_vals = np.array([x_min, x_max])
        y_vals = -(w[0] * x_vals + b) / w[1]
        line.set_data(x_vals, y_vals)
        ax.set_title(f"Frontière de décision - itération {frame+1}")
        return line,

    anim = FuncAnimation(fig, update, frames=len(params), init_func=init, blit=True, interval=20)
    plt.show()




fenetre = tk.Tk()
fenetre.title("Prédiction bancaire - Bon payeur ou Client à risque")
fenetre.geometry("550x600")
fenetre.config(bg="#f5f5f5")

# Titre
titre = tk.Label(fenetre, text="Système d'analyse de risque client", font=("Arial", 16, "bold"), bg="#f5f5f5", fg="#004080")
titre.pack(pady=20)

# Cadre principal
cadre = tk.Frame(fenetre, bg="#ffffff", bd=2, relief="ridge")
cadre.pack(pady=10, padx=20, fill="both", expand=True)

# Entrée revenu
tk.Label(cadre, text="Montant demandé (en milliers FCFA) :", font=("Arial", 12), bg="#ffffff").pack(pady=5)
entry_revenu = tk.Entry(cadre, font=("Arial", 12), justify="center")
entry_revenu.pack(pady=5)

# Entrée prêt
tk.Label(cadre, text="Revenu mensuel (en milliers FCFA) :", font=("Arial", 12), bg="#ffffff").pack(pady=5)
entry_pret = tk.Entry(cadre, font=("Arial", 12), justify="center")
entry_pret.pack(pady=5)

# Prédiction
def predire_client():
    try:
        revenu = float(entry_revenu.get())
        pret = float(entry_pret.get())

        new_client = np.array([[revenu, pret]])
        resultat = prediction(new_client, w, b)

        if resultat:
            message = "Bon payeur probable\n\nLe client présente un faible risque de non-remboursement."
            color = "green"
        else:
            message = "Client à risque\n\nLe client présente un risque élevé de non-remboursement."
            color = "red"

        label_resultat.config(text=message, fg=color)

    except ValueError:
        messagebox.showerror("Erreur", "Veuillez entrer des valeurs numériques valides.")

# Bouton prédire
bouton_predire = tk.Button(cadre, text="Prédire le profil du client", font=("Arial", 13, "bold"), bg="#004080", fg="white", command=predire_client)
bouton_predire.pack(pady=15)

# Résultat
label_resultat = tk.Label(cadre, text="", font=("Arial", 13, "bold"), bg="#ffffff")
label_resultat.pack(pady=10)

# Boutons graphiques
tk.Button(fenetre, text="Voir la distribution des clients", font=("Arial", 11), bg="#0066cc", fg="white", command=afficher_graphique).pack(pady=5)
tk.Button(fenetre, text="Voir l'évolution du modèle", font=("Arial", 11), bg="#8000ff", fg="white", command=afficher_evolution_modele).pack(pady=5)
tk.Button(fenetre, text="Voir la fonction sigmoïde", font=("Arial", 11), bg="#ff6600", fg="white", command=afficher_fonction_sigmoide).pack(pady=5)
tk.Button(fenetre, text="Voir l'évolution en direct", font=("Arial", 11), bg="#008000", fg="white", command=afficher_animation).pack(pady=5)

# Crédit
tk.Label(fenetre, text="Développé par KAEM_noble", font=("verdana", 9), bg="#f5f5f5", fg="#333333").pack(side="bottom", pady=10)

fenetre.mainloop()
