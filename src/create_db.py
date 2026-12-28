import sqlite3
from pathlib import Path

DB = Path(__file__).resolve().parent.parent / "db" / "telecom.db"

SCHEMA = """
DROP TABLE IF EXISTS tickets;
DROP TABLE IF EXISTS clients;
DROP TABLE IF EXISTS forfaits;

CREATE TABLE forfaits (
    id INTEGER PRIMARY KEY,
    nom TEXT NOT NULL,
    prix_dt REAL NOT NULL,
    data_go INTEGER              -- NULL = illimité
);
CREATE TABLE clients (
    id INTEGER PRIMARY KEY,
    nom TEXT NOT NULL,
    ville TEXT NOT NULL,
    forfait_id INTEGER NOT NULL REFERENCES forfaits(id)
);
CREATE TABLE tickets (
    id INTEGER PRIMARY KEY,
    client_id INTEGER NOT NULL REFERENCES clients(id),
    type TEXT NOT NULL,          -- panne, facture, resiliation
    statut TEXT NOT NULL,        -- ouvert, en_cours, resolu
    date_ouverture TEXT NOT NULL -- AAAA-MM-JJ
);
"""

forfaits = [(1, "Essentiel", 25, 20), (2, "Confort", 45, 60), (3, "Illimité", 70, None)]
clients = [
    (1, "Ahmed Ben Ali", "Sousse", 2), (2, "Sarra Trabelsi", "Tunis", 3),
    (3, "Mohamed Gharbi", "Sfax", 1), (4, "Ines Jaziri", "Sousse", 3),
    (5, "Youssef Hamdi", "Kairouan", 1), (6, "Amira Mejri", "Tunis", 2),
    (7, "Karim Saidi", "Sfax", 2), (8, "Nour Chaabane", "Sousse", 1),
]
tickets = [
    (1, 1, "panne", "ouvert", "2026-12-20"), (2, 2, "facture", "resolu", "2026-11-05"),
    (3, 4, "panne", "en_cours", "2026-12-22"), (4, 3, "resiliation", "ouvert", "2026-12-15"),
    (5, 6, "panne", "resolu", "2026-11-28"), (6, 8, "facture", "ouvert", "2026-12-26"),
    (7, 1, "facture", "resolu", "2026-10-10"), (8, 7, "panne", "ouvert", "2026-12-27"),
]

con = sqlite3.connect(DB)
con.execute("PRAGMA foreign_keys = ON")
con.executescript(SCHEMA)
con.executemany("INSERT INTO forfaits VALUES (?, ?, ?, ?)", forfaits)
con.executemany("INSERT INTO clients VALUES (?, ?, ?, ?)", clients)
con.executemany("INSERT INTO tickets VALUES (?, ?, ?, ?, ?)", tickets)
con.commit()
con.close()
print("Base créée :", DB)