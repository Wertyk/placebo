import re
from hashlib import sha256
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

import pytest

WEB = Path(__file__).resolve().parents[4] / "web"
ATTRIBUTE = re.compile(r"""\s+([^\s=/>]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+)))?""")
EXTERNAL = re.compile(r"""(?:https?://|(?<![:\w/])//)[^\s'"<>()`]+""", re.I)
CREDIT_AND_EXPLORER_HOSTS = {"www.coingecko.com", "www.geckoterminal.com", "solscan.io"}


def test_vendor_hashes_match_readme() -> None:
    vendor = WEB / "vendor"
    directory = ""
    described = set()
    for line in (vendor / "README.md").read_text().splitlines():
        if header := re.match(r"\| File under `([^`]+)`", line):
            directory = header[1]
        elif row := re.match(r"\| `([^`]+)` \| .* \| `([0-9a-f]{64})` \|", line):
            filename = vendor / directory / row[1]
            assert sha256(filename.read_bytes()).hexdigest() == row[2], filename
            described.add(filename)
    assert described == set(vendor.rglob("*")) - {p for p in vendor.rglob("*") if p.is_dir()} - {vendor / "README.md"}


@pytest.mark.parametrize(
    "filename",
    [
        "index.html",
        "app.js",
        "app.css",
        "registration.js",
        "wallet.js",
        "registry.html",
        "registry.js",
        "registry-core.js",
    ],
)
def test_web_assets_are_same_origin(filename: str) -> None:
    source = (WEB / filename).read_text()
    _assert_same_origin(source, html=filename.endswith(".html"))
    assert not re.search(r"x-html|innerHTML|\b(?:alert|confirm|prompt)\s*\(", source)
    if filename.endswith(".html"):
        scripts = re.findall(r"<script\b([^>]*)>(.*?)</script>", source, re.I | re.S)
        assert all(re.search(r'\bsrc="/[^/][^"]*"', attrs) and not body.strip() for attrs, body in scripts)


class _AnchorLinks(HTMLParser):
    def __init__(self, source: str) -> None:
        super().__init__()
        self.line_offsets = [0, *(match.end() for match in re.finditer("\n", source))]
        self.allowed_urls: list[tuple[int, int]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "a" or not any(name in {"href", "x-bind:href"} for name, _ in attrs):
            return
        markup = self.get_starttag_text() or ""
        line, column = self.getpos()
        offset = self.line_offsets[line - 1] + column
        for attr in ATTRIBUTE.finditer(markup):
            name = attr[1].lower()
            if name not in {"href", "x-bind:href"}:
                continue
            for value_group in (2, 3, 4):
                if attr[value_group] is not None:
                    url = unescape(attr[value_group]).strip()
                    if name == "x-bind:href":
                        dynamic = re.fullmatch(
                            r"'(https://solscan\.io/(?:tx|account)/)' \+ "
                            r"(?:registrationSignature|row\.signature|row\.payer)",
                            url,
                        )
                        if dynamic:
                            assert set((dict(attrs).get("rel") or "").split()) >= {"noopener", "noreferrer"}
                            url = dynamic[1]
                    if EXTERNAL.fullmatch(url):
                        assert urlsplit(url).hostname in CREDIT_AND_EXPLORER_HOSTS, url
                        start, end = attr.span(value_group)
                        self.allowed_urls.append((offset + start, offset + end))
                    break


def _assert_same_origin(source: str, *, html: bool) -> None:
    if html:
        parser = _AnchorLinks(source)
        parser.feed(source)
        parser.close()
        for start, end in reversed(parser.allowed_urls):
            source = source[:start] + " " + source[end:]
        source = unescape(source)
    assert not (urls := EXTERNAL.findall(source)), urls


@pytest.mark.parametrize(
    ("source", "html"),
    [
        ('fetch("https://www.coingecko.com/en/api")', False),
        ('background: url("//www.geckoterminal.com/image.png")', False),
        ('import "https://solscan.io/library.js"', False),
        ('<script src="https://solscan.io/library.js"></script>', True),
        ('<script src="&#47;&#47;solscan.io/library.js"></script>', True),
        ('<link href="https://www.coingecko.com/style.css" rel="stylesheet">', True),
        ('<a data-href="https://www.coingecko.com/en/api">Credit</a>', True),
        ("<a title='href=\"https://www.coingecko.com/en/api\"'>Credit</a>", True),
        ('<!-- <a href="https://www.coingecko.com/en/api">Credit</a> -->', True),
        ('<a href="https://www.geckoterminal.com" ping="https://solscan.io">Credit</a>', True),
        ('<a href="https://example.com">Other site</a>', True),
    ],
)
def test_same_origin_check_rejects_urls_outside_allowed_anchor_links(source: str, html: bool) -> None:
    with pytest.raises(AssertionError):
        _assert_same_origin(source, html=html)


def test_same_origin_check_allows_outbound_credit_and_explorer_anchors() -> None:
    _assert_same_origin(
        '<A HREF="https://www.coingecko.com/en/api">Credit</A> <a href=//solscan.io/tx/signature>Receipt</a>',
        html=True,
    )


def test_evidence_panel_credits_metrics_and_market_data() -> None:
    html = (WEB / "index.html").read_text()
    evidence = html.split('<section class="panel" aria-labelledby="evidence-title">')[1].split("</section>")[0]
    assert evidence.count('class="credit"') == 1
    assert 'x-show="isSynthetic">Synthetic data generated by Placebo — not market data' in evidence
    assert "Metrics computed by Placebo from data powered by" in evidence
    for label, url in (
        ("CoinGecko API", "https://www.coingecko.com/en/api"),
        ("On-chain data provided by GeckoTerminal", "https://www.geckoterminal.com"),
    ):
        assert f'<a href="{url}" target="_blank" rel="noopener noreferrer">{label}</a>' in evidence


def test_synthetic_watermark_and_optional_logo_markup() -> None:
    html = (WEB / "index.html").read_text()
    js = (WEB / "app.js").read_text()
    css = (WEB / "app.css").read_text()
    assert 'x-bind:class="resultClass"' in html
    assert "synthetic-watermark" in js
    assert 'content: "SYNTHETIC — NOT MARKET DATA"' in css
    assert "recorded-watermark" in js
    assert 'content: "RECORDED DEMO"' in css
    for logo, link in (
        ("coingecko-api-logo.svg", "https://www.coingecko.com/en/api"),
        ("geckoterminal-logo.svg", "https://www.geckoterminal.com"),
    ):
        assert (WEB / "assets" / logo).is_file()
        assert re.search(rf'<a href="{re.escape(link)}"[^>]*><img src="/assets/{re.escape(logo)}"', html)
    assert "x-html" not in html
    assert "innerHTML" not in js
