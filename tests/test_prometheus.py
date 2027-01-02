from fastapi.testclient import TestClient

from rag import api
from rag.prometheus import Histogram, escape, metric

client = TestClient(api.app)


def test_histogram_buckets_are_cumulative():
    hist = Histogram(buckets=(0.1, 1.0))
    for value in (0.05, 0.5, 0.5, 3.0):
        hist.observe(value, "/ask")
    lines = hist.render("lat", "help", "path")
    assert 'lat_bucket{path="/ask",le="0.1"} 1' in lines
    assert 'lat_bucket{path="/ask",le="1.0"} 3' in lines
    assert 'lat_bucket{path="/ask",le="+Inf"} 4' in lines
    assert 'lat_count{path="/ask"} 4' in lines
    assert 'lat_sum{path="/ask"} 4.050000' in lines


def test_value_on_a_bucket_bound_counts_in_that_bucket():
    hist = Histogram(buckets=(0.1,))
    hist.observe(0.1, "/x")
    assert 'h_bucket{path="/x",le="0.1"} 1' in hist.render("h", "help", "path")


def test_label_values_are_escaped():
    assert escape('a"b\\c') == 'a\\"b\\\\c'


def test_metric_lines_have_help_and_type():
    lines = metric("x_total", "counter", "Things.", 3)
    assert lines == ["# HELP x_total Things.", "# TYPE x_total counter", "x_total 3"]


def test_metrics_endpoint_serves_prometheus_text():
    client.post("/ask", json={"question": "How fast must a stolen laptop be reported?"})
    response = client.get("/metrics", params={"format": "prometheus"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain; version=0.0.4")
    text = response.text
    assert "# TYPE rag_answers_total counter" in text
    assert 'rag_feedback_total{rating="down"}' in text
    assert 'rag_request_duration_seconds_count{path="/ask"}' in text


def test_metrics_json_stays_the_default():
    assert "answers" in client.get("/metrics").json()
    assert client.get("/metrics", params={"format": "xml"}).status_code == 422
