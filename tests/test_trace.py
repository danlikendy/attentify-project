from fastapi.testclient import TestClient

from app.main import app
from scripts.trace import render


def test_trace_and_lab():
    html = render()
    assert html.count("<table>") == 3
    assert html.count('class="zero"') == 9
    client = TestClient(app)
    assert 'href="lab.html"' in client.get("/study").text
    assert "function attention(" in client.get("/lab.html").text
