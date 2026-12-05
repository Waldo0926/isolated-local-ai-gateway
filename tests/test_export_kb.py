import sqlite3
import tempfile
import unittest
from pathlib import Path

from scripts.export_sqlite_kb_to_markdown import export_sqlite_kb


class TestExportSqliteKb(unittest.TestCase):
    def _make_sample_db(self, path: Path) -> None:
        conn = sqlite3.connect(str(path))
        conn.executescript(
            """
            CREATE TABLE qa (id INTEGER PRIMARY KEY, answer TEXT, url TEXT, hits INTEGER);
            CREATE TABLE qa_phrase (id INTEGER PRIMARY KEY, qa_id INTEGER, text TEXT);
            CREATE TABLE article (id INTEGER PRIMARY KEY, title TEXT, url TEXT, digest TEXT, content TEXT, published_at TEXT);
            CREATE TABLE chunk (id INTEGER PRIMARY KEY, source TEXT, ref_id TEXT, part INTEGER, title TEXT, url TEXT, text TEXT);

            INSERT INTO qa VALUES (1, 'Apply before census date.', 'https://example.edu/census', 42);
            INSERT INTO qa_phrase VALUES (1, 1, 'When is census date?');
            INSERT INTO qa_phrase VALUES (2, 1, 'Drop unit deadline');

            INSERT INTO article VALUES (1, 'Campus Starter Guide', 'https://example.edu/guide', 'Digest', 'Full guide content.', '2026-10-01');

            INSERT INTO chunk VALUES (1, 'hub_faq', 'faq-1', 0, 'WAM FAQ', 'https://example.edu/wam', 'Weighted average mark rules.');
            INSERT INTO chunk VALUES (2, 'hub_guide', 'g-my-1', 0, 'Malaysia Visa', 'https://www.monash.edu.my/visa', 'Part A.');
            INSERT INTO chunk VALUES (3, 'hub_guide', 'g-my-1', 1, 'Malaysia Visa', 'https://www.monash.edu.my/visa', 'Part B.');
            INSERT INTO chunk VALUES (4, 'hub_guide', 'g-au-1', 0, 'General Policy', 'https://www.monash.edu/policy', 'Policy body.');
            """
        )
        conn.commit()
        conn.close()

    def test_exports_and_shards_correctly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db_path = root / "kb.sqlite"
            out_dir = root / "out"
            self._make_sample_db(db_path)

            files = export_sqlite_kb(db_path, out_dir, max_part_bytes=10_000)
            names = sorted(p.name for p in files)
            self.assertEqual(
                names,
                [
                    "01_curated_qa.md",
                    "02_articles.md",
                    "03_official_faq.md",
                    "04_guides_primary.md",
                    "05_guides_general.md",
                ],
            )
            qa_text = (out_dir / "01_curated_qa.md").read_text(encoding="utf-8")
            self.assertIn("When is census date?", qa_text)
            self.assertIn("Drop unit deadline", qa_text)

            my_text = (out_dir / "04_guides_primary.md").read_text(encoding="utf-8")
            self.assertIn("Part A.", my_text)
            self.assertIn("Part B.", my_text)

    def test_sharding_splits_large_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db_path = root / "kb.sqlite"
            out_dir = root / "out"
            conn = sqlite3.connect(str(db_path))
            conn.execute("CREATE TABLE qa (id INTEGER PRIMARY KEY, answer TEXT, url TEXT, hits INTEGER)")
            for i in range(1, 12):
                conn.execute("INSERT INTO qa VALUES (?, ?, '', ?)", (i, "X" * 200, i))
            conn.commit()
            conn.close()

            files = export_sqlite_kb(db_path, out_dir, max_part_bytes=500)
            self.assertGreater(len(files), 2)


if __name__ == "__main__":
    unittest.main()
