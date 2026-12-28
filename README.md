# Assistant Agentic RAG multi-sources (TunTel, opérateur fictif)

Agent LangGraph qui choisit entre trois sources : documents (Chroma), base SQL (SQLite,
lecture seule) et Web (Tavily). Garde-fou, reflection, mémoire et traçabilité.

## Installation (Windows PowerShell, Python 3.11)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install uv
uv pip install -r requirements.txt
```

Créer un fichier `.env` :

```
GROQ_API_KEY=...
TAVILY_API_KEY=...
```

## Exécution

```powershell
python src/create_db.py    # crée et alimente la base
streamlit run src/app.py   # interface
python src/evaluate.py     # évaluation comparative
```

## Architecture

garde-fou → agent ⇄ outils (documents, SQL, Web) → reflection → réponse

## Données

Toutes les données sont fictives.
