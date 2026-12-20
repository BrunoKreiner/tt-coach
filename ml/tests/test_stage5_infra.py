"""Automated Stage 5 infrastructure & Lakehouse validation tests (YAML, SQLite DDL, Docker, Terraform, PySpark AST)."""

from __future__ import annotations

import ast
import sqlite3
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


class TestStage5Infrastructure(unittest.TestCase):
    def test_all_yaml_configs_parse_cleanly(self) -> None:
        yaml_files = [
            ROOT / "docker-compose.yml",
            ROOT / ".github" / "workflows" / "ci-cd.yml",
            ROOT / "infra" / "helm" / "tt-sota-api" / "Chart.yaml",
            ROOT / "infra" / "helm" / "tt-sota-api" / "values.yaml",
            ROOT / "databricks" / "databricks.yml",
        ]
        for yf in yaml_files:
            self.assertTrue(yf.exists(), f"Missing {yf}")
            parsed = yaml.safe_load(yf.read_text(encoding="utf-8"))
            self.assertIsInstance(parsed, dict, f"Invalid YAML root in {yf}")

    def test_sql_schema_executes_and_enforces_constraints(self) -> None:
        ddl = (ROOT / "infra" / "sql" / "001_schema.sql").read_text(encoding="utf-8")
        conn = sqlite3.connect(":memory:")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(ddl)

        conn.execute(
            "INSERT INTO matches (match_id, player_name, camera_angle) VALUES (?, ?, ?)",
            ("m1", "Bruno", "40deg_rear_corner"),
        )
        conn.execute(
            "INSERT INTO stroke_events (event_id, match_id, set_number, phase, wing, technique, outcome, source) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("e1", "m1", 1, "third_ball", "forehand", "loop", "won", "conformal_video"),
        )
        # Invalid technique must violate CHECK constraint
        with self.assertRaises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO stroke_events (event_id, match_id, set_number, phase, wing, technique, outcome, source) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                ("e2", "m1", 1, "third_ball", "forehand", "invalid_stroke", "won", "manual"),
            )
        conn.close()

    def test_dockerfile_non_root_and_terraform_scale_to_zero(self) -> None:
        df = (ROOT / "services" / "api" / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("USER appuser", df)
        self.assertIn("HEALTHCHECK", df)
        self.assertIn("uvicorn", df)

        tf_main = (ROOT / "infra" / "terraform" / "main.tf").read_text(encoding="utf-8")
        tf_vars = (ROOT / "infra" / "terraform" / "variables.tf").read_text(encoding="utf-8")
        self.assertIn("min_replicas = 0", tf_main)
        self.assertIn("switzerlandnorth", tf_vars)

    def test_databricks_pyspark_scripts_have_valid_python_syntax(self) -> None:
        for script in ("01_bronze_ingest.py", "02_silver_features_and_epv.py", "03_gold_coaching_marts.py"):
            path = ROOT / "databricks" / "src" / script
            self.assertTrue(path.exists(), f"Missing {path}")
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


if __name__ == "__main__":
    unittest.main()
