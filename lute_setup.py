"""Idempotent LUTE setup for offline Mexican Spanish reading.

* Makes the bridge the first (embedded) Spanish term dictionary:
      http://127.0.0.1:8765/lookup?term=[LUTE]
* Makes the bridge the Spanish sentence/paragraph translator ("t" / "shift+t"):
      http://127.0.0.1:8765/translate?text=[LUTE]
* Deactivates (does not delete) the online Spanish dictionaries, so nothing leaves
  the machine. Re-enable any of them in LUTE: Settings > Languages > Spanish.
* Adds a short sample book ("La tiendita de doña Chuy") for testing, unless present.

Run: .venv/bin/python lute_setup.py [--bridge http://127.0.0.1:8765] [--no-sample]
"""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "lute_config.yml"
SAMPLE_TITLE = "La tiendita de doña Chuy (muestra)"
SAMPLE_TEXT = """El camión de las siete venía lleno, como siempre. Mariana se agarró del tubo y pensó en lo que le había dicho su abuela la noche anterior: «Mija, échale ganas, que la chamba no cae del cielo».

En la esquina de la calle Hidalgo estaba la tiendita de doña Chuy, con sus dulces de tamarindo y su radio vieja tocando boleros. Doña Chuy la vio llegar y sonrió.

—¡Qué padre que viniste! Pásale, mija. Platícame cómo te fue en la entrevista.

—Ni modo, doña Chuy. Me dijeron que ahorita no hay vacantes, que les llame en un mes.

—Ay, esos licenciados. Se me hace que nomás buscan gente fresa, de esas que hablan inglés y traen zapatos caros.

Mariana se rio, pero la verdad le dolía. Llevaba tres meses buscando trabajo y ya casi no le quedaba lana. Doña Chuy sacó un sobre del cajón y quiso dárselo.

—No, doña Chuy, no puedo aceptarlo.

—No seas necia, es para el camión de la semana. Y ahora vámonos, que se nos hace tarde para la misa de doce."""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bridge", default="http://127.0.0.1:8765")
    ap.add_argument("--no-sample", action="store_true")
    args = ap.parse_args()
    term_url = f"{args.bridge}/lookup?term=[LUTE]"
    sent_url = f"{args.bridge}/translate?text=[LUTE]"

    import shutil

    from lute.app_factory import create_app, data_initialization
    from lute.book.model import Book, Repository
    from lute.config.app_config import AppConfig
    from lute.db import db
    from lute.language.service import Service as LanguageService
    from lute.models.language import LanguageDictionary
    from lute.models.repositories import LanguageRepository

    cfg = AppConfig(str(CONFIG))
    db_file = Path(cfg.dbfilename)
    backup = db_file.with_name("lute.db.before-spanish-bridge")
    if db_file.exists() and not backup.exists():
        shutil.copy2(db_file, backup)
        print(f"Backed up LUTE database to {backup}")

    app = create_app(str(CONFIG), output_func=lambda s: None)
    with app.app_context():
        data_initialization(db.session)
        lang = LanguageRepository(db.session).find_by_name("Spanish")
        if lang is None:
            LanguageService(db.session).load_language_def("Spanish")
            lang = LanguageRepository(db.session).find_by_name("Spanish")
            print("Loaded LUTE's predefined Spanish language.")

        def ensure(usefor: str, url: str) -> None:
            found = [d for d in lang.dictionaries if d.usefor == usefor and d.dicturi == url]
            d = found[0] if found else LanguageDictionary()
            if not found:
                d.usefor, d.dicturi = usefor, url
                lang.dictionaries.append(d)
            d.dicttype, d.is_active, d.sort_order = "embeddedhtml", True, 0

        ensure("terms", term_url)
        ensure("sentences", sent_url)
        deactivated = []
        for d in lang.dictionaries:
            if d.dicturi not in (term_url, sent_url):
                if d.is_active:
                    deactivated.append(d.dicturi)
                d.is_active = False
                d.sort_order = max(d.sort_order or 1, 1)
        db.session.add(lang)
        db.session.commit()

        print(f"Spanish (language id {lang.id}) dictionaries:")
        for d in sorted(lang.dictionaries, key=lambda x: (not x.is_active, x.usefor, x.sort_order)):
            print(f"  [{'on ' if d.is_active else 'off'}] {d.usefor:9} {d.dicttype:12} {d.dicturi}")
        if deactivated:
            print(f"Deactivated {len(deactivated)} online dictionaries (kept, re-enable in LUTE settings).")

        if not args.no_sample:
            repo = Repository(db.session)
            book = repo.find_by_title(SAMPLE_TITLE, lang.id)
            if book is None:
                b = Book()
                b.language_id, b.title, b.text = lang.id, SAMPLE_TITLE, SAMPLE_TEXT
                dbbook = repo.add(b)
                repo.commit()
                print(f"Added sample book: {SAMPLE_TITLE} (id {dbbook.id})")
                book = repo.find_by_title(SAMPLE_TITLE, lang.id)
            print(f"Sample book id: {book.id}  ->  http://localhost:5001/read/{book.id}")


if __name__ == "__main__":
    main()
