import json

from evals.load import main, percentile


def test_percentile_is_nearest_rank():
    values = [float(v) for v in range(1, 101)]
    assert percentile(values, 50) == 50
    assert percentile(values, 95) == 95
    assert percentile(values, 100) == 100
    assert percentile([7.0], 99) == 7.0


def test_load_run_reports_latency_and_cache_hits(tmp_path, capsys, monkeypatch):
    from rag import api

    # main() sets RAG_CACHE_SIZE; register it so monkeypatch restores it, and drop the cache after.
    monkeypatch.setenv("RAG_CACHE_SIZE", "0")
    out = tmp_path / "load.json"
    try:
        _run(out)
    finally:
        api.get_cache.cache_clear()
    assert "| requests |" in capsys.readouterr().out


def _run(out):
    assert main(["--requests", "40", "--concurrency", "4", "--cache", "64", "--json", str(out)]) == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["ok"] == 40 and result["statuses"] == {"200": 40}
    # 33 distinct questions, so at least the repeats are cache hits.
    assert result["cached"] >= 7
    assert result["p50_ms"] <= result["p95_ms"] <= result["p99_ms"] <= result["max_ms"]


def test_rejects_zero_requests(capsys):
    import pytest

    with pytest.raises(SystemExit):
        main(["--requests", "0"])
