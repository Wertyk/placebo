from http import HTTPStatus

import pytest
from fastapi.testclient import TestClient

from placebo.interfaces.http.app import create_app


@pytest.mark.parametrize(
    ("path", "cache_control"),
    [
        ("/vendor/fonts/inter/inter-latin-400-normal.woff2", "public, max-age=604800"),
        ("/assets/coingecko-api-logo-on-dark.svg", "public, max-age=604800"),
        ("/", "no-cache"),
        ("/spike/", "no-cache"),
        ("/app.js", "no-cache"),
        ("/app.css", "no-cache"),
        ("/spike/demo-payload.json", "no-cache"),
        ("/vendor/fonts/inter/LICENSE", "no-cache"),
        ("/assets/README.md", "no-cache"),
        ("/assets/%2e%2e/app.js", "no-cache"),
    ],
)
def test_static_cache_policy_survives_etag_revalidation(path: str, cache_control: str) -> None:
    client = TestClient(create_app())
    response = client.get(path)

    assert response.status_code == HTTPStatus.OK
    assert response.headers["cache-control"] == cache_control
    assert response.headers["last-modified"]

    etag = response.headers["etag"]
    not_modified = client.get(path, headers={"If-None-Match": etag})

    assert not_modified.status_code == HTTPStatus.NOT_MODIFIED
    assert not_modified.content == b""
    assert not_modified.headers["cache-control"] == cache_control
    assert not_modified.headers["etag"] == etag
    assert not_modified.headers["content-security-policy"] == response.headers["content-security-policy"]
    assert not_modified.headers["x-content-type-options"] == "nosniff"
    assert not_modified.headers["referrer-policy"] == "no-referrer"


def test_static_file_revalidates_with_last_modified() -> None:
    client = TestClient(create_app())
    response = client.get("/app.css")

    not_modified = client.get("/app.css", headers={"If-Modified-Since": response.headers["last-modified"]})

    assert not_modified.status_code == HTTPStatus.NOT_MODIFIED
    assert not_modified.headers["cache-control"] == "no-cache"


@pytest.mark.parametrize(
    ("path", "status"),
    [
        ("/api/spec/examples", HTTPStatus.OK),
        ("/api", HTTPStatus.NOT_FOUND),
        ("/api/missing", HTTPStatus.NOT_FOUND),
    ],
)
def test_api_responses_keep_no_store(path: str, status: HTTPStatus) -> None:
    response = TestClient(create_app()).get(path, headers={"If-None-Match": "*"})

    assert response.status_code == status
    assert response.headers["cache-control"] == "no-store"
    assert "etag" not in response.headers
