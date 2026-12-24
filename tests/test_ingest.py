import json
import shutil

import pytest

from rag.cli import main
from rag.index import Index


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "docs"
    shutil.copytree("data/docs", folder)
    return folder


def test_saved_index_records_document_hashes(docs, tmp_path):
    path = tmp_path / "index.json"
    Index.from_folder(docs).save(path)
    payload = json.loads(path.read_text())
    assert payload["version"] == 2
    assert set(payload["documents"]) == {p.name for p in docs.glob("*.md")}
    assert Index.load(path).hashes == payload["documents"]


def test_update_reuses_unchanged_documents(docs):
    previous = Index.from_folder(docs)
    (docs / "leave-policy.md").write_text("# Leave\n\nEveryone gets 40 days of leave.\n")
    (docs / "new-doc.md").write_text("# Parking\n\nParking is free on site.\n")
    (docs / "purchasing.md").unlink()

    index, report = Index.update_from_folder(previous, docs)
    assert report.changed == ["leave-policy.md"]
    assert report.added == ["new-doc.md"]
    assert report.removed == ["purchasing.md"]
    assert "travel-policy.md" in report.unchanged
    assert [c for c in index.chunks if c.source == "travel-policy.md"] == [
        c for c in previous.chunks if c.source == "travel-policy.md"
    ]
    assert index.get("leave-policy.md#0").text == "Everyone gets 40 days of leave."
    assert not any(c.source == "purchasing.md" for c in index.chunks)
    # The incremental result equals a full rebuild.
    assert index.chunks == Index.from_folder(docs).chunks


def test_version_1_index_still_loads_and_updates_fully(docs, tmp_path):
    path = tmp_path / "old.json"
    index = Index.from_folder(docs)
    path.write_text(json.dumps({"version": 1, "chunks": [c.__dict__ for c in index.chunks]}))
    old = Index.load(path)
    assert old.hashes == {}
    _, report = Index.update_from_folder(old, docs)
    assert report.unchanged == [] and len(report.changed) == len(index.sources)


def test_cli_ingest_update(docs, tmp_path, capsys):
    out = tmp_path / "index.json"
    assert main(["--docs", str(docs), "ingest", "--out", str(out)]) == 0
    capsys.readouterr()
    (docs / "remote-work.md").write_text("# Remote\n\nRemote work needs approval.\n")
    assert main(["--docs", str(docs), "ingest", "--out", str(out), "--update"]) == 0
    assert "0 added, 1 changed, 0 removed, 4 unchanged" in capsys.readouterr().out
