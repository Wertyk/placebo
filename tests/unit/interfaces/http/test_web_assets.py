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
POLICY_LINKS = {"https://github.com/Wertyk/placebo", "https://landing.coingecko.com/excluded-countries/"}


def vendor_manifest() -> dict[Path, str]:
    vendor = WEB / "vendor"
    directory = ""
    described = {}
    for line in (vendor / "README.md").read_text().splitlines():
        if header := re.match(r"\| File under `([^`]+)`", line):
            directory = header[1]
        elif row := re.match(r"\| `([^`]+)` \| .* \| `([0-9a-f]{64})` \|", line):
            described[vendor / directory / row[1]] = row[2]
    return described


def test_vendor_hashes_match_readme() -> None:
    vendor = WEB / "vendor"
    described = vendor_manifest()
    assert set(described) == {path for path in vendor.rglob("*") if path.is_file()} - {vendor / "README.md"}
    for path, digest in described.items():
        if path.suffix != ".woff2":
            assert sha256(path.read_bytes()).hexdigest() == digest, path


PAGES = ("index.html", "lab.html", "search.html", "registry.html")


@pytest.mark.parametrize(
    "filename", sorted(path.name for path in WEB.iterdir() if path.suffix in {".html", ".js", ".css"})
)
def test_web_assets_are_same_origin(filename: str) -> None:
    source = (WEB / filename).read_text()
    _assert_same_origin(source, html=filename.endswith(".html"))
    assert not re.search(r"x-html|innerHTML|\b(?:alert|confirm|prompt)\s*\(", source)
    if filename.endswith(".html"):
        assert not re.search(r"<style\b|\s(?:x-bind:)?style\s*=|\son[a-z]+\s*=", source, re.I)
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
                            r"(?:registrationSignature|registration\.signature|row\.signature|row\.payer)"
                            r"|'(https://www\.geckoterminal\.com/solana/pools/)' \+ trade\.linkPool",
                            url,
                        )
                        if dynamic:
                            assert set((dict(attrs).get("rel") or "").split()) >= {"noopener", "noreferrer"}
                            url = dynamic[1] or dynamic[2]
                    if EXTERNAL.fullmatch(url):
                        assert urlsplit(url).hostname in CREDIT_AND_EXPLORER_HOSTS or (
                            name == "href" and url in POLICY_LINKS
                        ), url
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
        ('<script src="https://landing.coingecko.com/excluded-countries/"></script>', True),
        ('<script src="&#47;&#47;solscan.io/library.js"></script>', True),
        ('<link href="https://www.coingecko.com/style.css" rel="stylesheet">', True),
        ('<a data-href="https://www.coingecko.com/en/api">Credit</a>', True),
        ("<a title='href=\"https://www.coingecko.com/en/api\"'>Credit</a>", True),
        ('<!-- <a href="https://www.coingecko.com/en/api">Credit</a> -->', True),
        ('<a href="https://www.geckoterminal.com" ping="https://solscan.io">Credit</a>', True),
        ('<a href="https://example.com">Other site</a>', True),
        ('<a href="https://landing.coingecko.com/other/">Other CoinGecko page</a>', True),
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


def test_dark_asset_hashes_match_brand_kit() -> None:
    logos = {
        "coingecko-api-logo-on-dark.svg": "be12825ed7491411768ef01b8c1d64d67ec5cb49a8e23e4ec6bfcb3f05038bbe",
        "geckoterminal-logo-on-dark.svg": "42a58eba3fe903e58a16a5ffba15bc3fdda8d1e0aa686a8d5f55628975f26dc8",
    }
    readme = (WEB / "assets/README.md").read_text()
    for logo, digest in logos.items():
        assert sha256((WEB / "assets" / logo).read_bytes()).hexdigest() == digest
        assert re.search(rf"\| `{logo}` \| .* \| `{digest}` \|", readme)


def test_self_hosted_fonts_have_licenses_hashes_and_stylesheets() -> None:
    css = (WEB / "app.css").read_text()
    fonts = WEB / "vendor/fonts"
    declared = set(re.findall(r"url\(/vendor/(fonts/[^)]+\.woff2)\)", css))
    assert declared == {file.relative_to(WEB / "vendor").as_posix() for file in fonts.rglob("*.woff2")}
    manifest = vendor_manifest()
    for path in fonts.rglob("*.woff2"):
        assert sha256(path.read_bytes()).hexdigest() == manifest[path], path
    assert css.count("font-display: swap") == len(declared)
    assert {file.parent.name for file in fonts.rglob("LICENSE")} == {"inter", "space-grotesk", "jetbrains-mono"}


def test_font_hash_check_rejects_modified_woff2(monkeypatch: pytest.MonkeyPatch) -> None:
    read_bytes = Path.read_bytes

    def corrupt_font(path: Path) -> bytes:
        if path.name == "inter-latin-400-normal.woff2":
            return b""
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", corrupt_font)
    with pytest.raises(AssertionError, match=r"inter-latin-400-normal\.woff2"):
        test_self_hosted_fonts_have_licenses_hashes_and_stylesheets()


@pytest.mark.parametrize("filename", PAGES)
def test_every_page_has_disclaimer_and_attribution_logos(filename: str) -> None:
    html = (WEB / filename).read_text()
    assert "Research tool. Not financial advice." in html
    for logo, link in (
        ("coingecko-api-logo-on-dark.svg", "https://www.coingecko.com/en/api"),
        ("geckoterminal-logo-on-dark.svg", "https://www.geckoterminal.com"),
    ):
        assert re.search(rf'<a href="{re.escape(link)}"[^>]*><img src="/assets/{re.escape(logo)}"', html)


@pytest.mark.parametrize(
    ("filename", "n_figures"), [("index.html", 1), ("lab.html", 3), ("search.html", 1), ("registry.html", 1)]
)
def test_market_figures_credit_both_sources(filename: str, n_figures: int) -> None:
    html = (WEB / filename).read_text()
    figures = re.findall(r"<figcaption.*?</figcaption>", html, re.S)
    assert len(figures) == n_figures
    if filename == "search.html":
        assert 'x-for="family in batch.families"' in html
        family = html.split('<div class="heat-family">', 1)[1].split("</figcaption>", 1)[0]
        family_captions = re.findall(r'<p class="credit">.*?</p>', family, re.S)
        winner = html.split('<section class="panel winner"', 1)[1].split("</section>", 1)[0]
        winner_captions = re.findall(r'<p class="credit">.*?</p>', winner, re.S)
        assert len(family_captions) == len(winner_captions) == 1
        figures.extend([*family_captions, *winner_captions])
    for credit in figures:
        for logo, link in (
            ("coingecko-api-logo-on-dark.svg", "https://www.coingecko.com/en/api"),
            ("geckoterminal-logo-on-dark.svg", "https://www.geckoterminal.com"),
        ):
            assert re.search(rf'<a href="{re.escape(link)}"[^>]*><img src="/assets/{re.escape(logo)}"', credit)
        assert "Metrics computed by Placebo" in credit


def test_synthetic_and_recorded_watermarks() -> None:
    html = (WEB / "lab.html").read_text()
    js = (WEB / "app.js").read_text()
    css = (WEB / "app.css").read_text()
    assert 'x-bind:class="resultClass"' in html
    assert "synthetic-watermark" in js
    assert 'content: "SYNTHETIC — NOT MARKET DATA"' in css
    assert "recorded-watermark" in js
    assert 'content: "RECORDED DEMO"' in css
    assert "Synthetic data generated by Placebo — not market data" in html
