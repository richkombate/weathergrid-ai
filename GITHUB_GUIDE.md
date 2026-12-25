# 🐙 Publier WeatherGrid AI sur GitHub — guide pas à pas

## 1. Prérequis (une seule fois)

1. Installer Git : https://git-scm.com/downloads
2. Créer un compte sur https://github.com
3. Configurer votre identité :
   ```bash
   git config --global user.name "Gountande KOMBATE"
   git config --global user.email "votre-email@exemple.com"
   git config --global init.defaultBranch main
   ```

## 2. Vérifier le projet en local

Depuis le dossier `weathergrid-ai/` :
```bash
pytest -q                       # tous les tests doivent passer
```
Les dossiers `data/` et `models/` ne sont **pas** versionnés (voir `.gitignore`) : ils sont régénérés par le notebook. Les figures et tableaux de `results/` le sont, pour que les visiteurs voient vos résultats.

> 💡 Conseil : exécutez le notebook en entier **avant** le premier commit, puis enregistrez-le avec ses sorties. GitHub affiche les graphiques directement dans la page du notebook.

## 3. Créer le dépôt sur GitHub

1. https://github.com/new
2. **Repository name** : `weathergrid-ai`
3. **Description** : `Interpolation spatiale météo : IDW, krigeage, Random Forest, LightGBM, MLP — méthodologie TDSP, démonstrateur Streamlit`
4. Visibilité : **Public**
5. ⚠️ Ne cochez **rien** (ni README, ni .gitignore, ni licence) : ils existent déjà dans le projet.
6. Cliquez sur **Create repository**.

## 4. Initialiser et publier

Remplacez `<votre-pseudo>` par votre nom d'utilisateur GitHub :
```bash
cd chemin/vers/weathergrid-ai
git init
git add .
git status                       # vérifier : pas de data/raw, data/processed ni models/*.joblib
git commit -m "Initial commit : WeatherGrid AI (pipeline TDSP, 5 modèles, tests, démonstrateur Streamlit)"
git remote add origin https://github.com/<votre-pseudo>/weathergrid-ai.git
git push -u origin main
```

**Authentification** : GitHub n'accepte plus les mots de passe en ligne de commande. Au moment du `push` :
- **Windows** : une fenêtre de connexion au navigateur s'ouvre (Git Credential Manager) ; validez.
- **Sinon** : créez un *Personal Access Token* (GitHub → Settings → Developer settings → Personal access tokens → *Fine-grained*, droit *Contents: Read and write* sur ce dépôt) et collez-le à la place du mot de passe.

## 5. Soigner la page du dépôt

Sur la page du dépôt → ⚙️ à côté de **About** :
- **Topics** : `machine-learning`, `deep-learning`, `meteorology`, `geostatistics`, `kriging`, `spatial-interpolation`, `lightgbm`, `streamlit`, `data-science`, `python`
- **Website** : lien vers l'app si vous la déployez (étape 7).

Ajoutez dans le README une capture du démonstrateur et une carte du notebook :
```markdown
![Cartes de température](results/figures/03_cartes_temperature.png)
```

## 6. Mettre à jour ensuite

```bash
git add .
git commit -m "Ajout : validation sur données Meteostat"
git push
```
Bonnes pratiques : un commit = une modification cohérente ; messages au présent et explicites.

Pour travailler sur une évolution sans casser `main` :
```bash
git checkout -b feature/gnn
# … modifications …
git add . && git commit -m "Ajout d'un modèle GNN"
git push -u origin feature/gnn       # puis ouvrir une Pull Request sur GitHub
```

## 7. (Optionnel) Déployer le démonstrateur en ligne

Streamlit Community Cloud (gratuit) : https://share.streamlit.io
1. Connectez votre compte GitHub, choisissez le dépôt `weathergrid-ai`, fichier `app.py`.
2. L'app a besoin de `models/` et `data/processed/`. Deux options :
   - retirer ces lignes du `.gitignore` et versionner les artefacts si leur taille totale reste raisonnable (< 100 Mo par fichier, limite GitHub) ;
   - ou utiliser **Git LFS** pour les fichiers `.joblib` :
     ```bash
     git lfs install
     git lfs track "models/**/*.joblib"
     git add .gitattributes models/
     git commit -m "Ajout des modèles via Git LFS" && git push
     ```

## 8. Problèmes fréquents

| Message | Solution |
|---|---|
| `remote origin already exists` | `git remote set-url origin https://github.com/<votre-pseudo>/weathergrid-ai.git` |
| `failed to push some refs` (dépôt créé avec un README) | `git pull origin main --allow-unrelated-histories` puis `git push` |
| `File … exceeds GitHub's file size limit of 100 MB` | Retirer le fichier du commit (`git rm --cached <fichier>`), l'ajouter au `.gitignore` ou utiliser Git LFS |
| `Authentication failed` | Utiliser un Personal Access Token, pas le mot de passe |
