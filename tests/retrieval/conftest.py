import os
import subprocess
import sys

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

ADMIN_URL = os.environ.get(
    "CALLRECALL_TEST_ADMIN_URL",
    f"postgresql://callrecall:callrecall@localhost:{os.environ.get('DB_PORT', '5433')}/callrecall",
)
DB_NAME = os.environ.get("CALLRECALL_TEST_DB", "callrecall_test") + "_retrieval"

# (source_path, title, text); each chunk is targeted by one query in the tests
DOCS = [
    ("kb/billing-office-visit.md", "Office visit billing",
     ("CPT 99213 is billed for an established patient office visit with low to moderate "
      "medical decision making.")),
    ("kb/billing-colonoscopy.md", "Colonoscopy billing",
     ("Procedure code 45378 covers a diagnostic colonoscopy, including the flexible scope "
      "examination of the entire colon.")),
    ("kb/lab-prep.md", "Lab preparation",
     ("Do not consume food or caffeinated drinks for eight hours prior to your lipid panel "
      "blood draw. Water is allowed.")),
    ("kb/metformin.md", "Metformin guidance",
     ("Take metformin with meals to reduce stomach upset. Never double a missed dose.")),
    ("kb/clinic-hours.md", "Clinic hours",
     ("The clinic is open Monday through Friday from eight to five. Free parking is available "
      "behind the building.")),
    ("kb/refills.md", "Refill policy",
     ("Prescription refill requests are processed within two business days by the pharmacy team.")),
    ("kb/payment-plan.md", "Payment plan",
     "The patient agreed to a revised payment plan with monthly installments."),
]


def _drop(conn) -> None:
    conn.execute(sql.SQL("drop database if exists {} with (force)").format(sql.Identifier(DB_NAME)))


@pytest.fixture(scope="session")
def retrieval_db_url():
    with psycopg.connect(ADMIN_URL, autocommit=True) as conn:
        _drop(conn)
        conn.execute(sql.SQL("create database {}").format(sql.Identifier(DB_NAME)))
    url = make_conninfo(ADMIN_URL, dbname=DB_NAME)
    env = {**os.environ, "DATABASE_URL": url}

    def run(*args):
        r = subprocess.run([sys.executable, "-m", "callrecall", *args], env=env, check=False,
                           capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=600)
        assert r.returncode == 0, r.stderr
        return r.stdout

    run("migrate")
    with psycopg.connect(url) as conn:
        for path, title, text in DOCS:
            doc_id = conn.execute(
                "insert into documents (source_path, doc_type, title) values (%s, 'kb', %s) "
                "returning id", (path, title)).fetchone()[0]
            conn.execute("insert into chunks (document_id, ord, text, metadata) "
                         "values (%s, 0, %s, '{\"section\": \"main\"}')", (doc_id, text))
    assert f"embedded {len(DOCS)} chunks" in run("embed")
    assert "embedded 0 chunks" in run("embed")  # idempotent
    yield url
    with psycopg.connect(ADMIN_URL, autocommit=True) as conn:
        _drop(conn)
