import sqlite3
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.tools import tool

DB = Path(__file__).resolve().parent.parent / "db" / "telecom.db"


@tool
def query_database(sql: str) -> str:
    """Exécute une requête SELECT (SQLite, lecture seule) sur la base clients.

    Tables :
    forfaits(id, nom, prix_dt, data_go) : nom = 'Essentiel', 'Confort' ou 'Illimité' ; data_go NULL = illimité
    clients(id, nom, ville, forfait_id -> forfaits.id)
    tickets(id, client_id -> clients.id, type, statut, date_ouverture 'AAAA-MM-JJ')
    type = 'panne', 'facture' ou 'resiliation' ; statut = 'ouvert', 'en_cours' ou 'resolu'
    """
    if not sql.lstrip().lower().startswith(("select", "with")):
        return "Erreur : seules les requêtes SELECT sont autorisées."
    con = sqlite3.connect(f"{DB.as_uri()}?mode=ro", uri=True)
    try:
        cur = con.execute(sql)
        columns = [c[0] for c in cur.description]
        rows = cur.fetchmany(50)
    except sqlite3.Error as e:
        return f"Erreur SQL : {e}"
    finally:
        con.close()
    if not rows:
        return "Aucun résultat."
    lines = "\n".join(str(dict(zip(columns, r))) for r in rows)
    return f"Requête : {sql}\nRésultat :\n{lines}"


if __name__ == "__main__":
    from langchain_groq import ChatGroq

    load_dotenv(override=True)
    llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
    answer = llm.bind_tools([query_database]).invoke(input("Question : "))
    if not answer.tool_calls:
        print(answer.content)
    for call in answer.tool_calls:
        print(query_database.invoke(call["args"]))