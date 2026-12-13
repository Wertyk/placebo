import json
import posixpath
import re
from functools import cache
from html.parser import HTMLParser
from pathlib import Path
from shutil import which
from subprocess import run
from urllib.parse import unquote, urlsplit

import pytest
from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[4]
WEB = ROOT / "web"
PAGES = sorted(WEB.rglob("*.html"))
POLICIES = ("TERMS.md", "PRIVACY.md")
DOCUMENTS = ("README.md", *POLICIES, "registry/README.md")
PRIVATE_TEXT = re.compile(
    r"\bdocs/|\bTASK-\d+\b|[\w.%+\-]+@[\w.\-]+\.[a-z]{2,}|\b(?:claude|anthropic|codex|(?:chat)?gpt)(?![a-z])",
    re.I,
)
GIT_HEX = re.compile(r"\b[0-9a-f]{7,40}\b", re.I)
GIT_SHA_LENGTH = 40
GIT_CONTEXT = re.compile(
    r"(?:\bcommit\s+|--commit[=\s]+|/commit/|\bgit (?:rev-parse|show|checkout)\s+)[`'\"]?([0-9a-f]{7,40})\b",
    re.I,
)
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_TEXT_CHUNKS = {b"tEXt", b"iTXt", b"zTXt"}
ALLOWLIST = "ops/public-export.allowlist"


def _git(*args: str, optional: bool = False) -> bytes:
    git = which("git")
    assert git is not None
    result = run([git, *args], cwd=ROOT, capture_output=True, check=not optional)  # noqa: S603
    return result.stdout


@cache
def _head_files() -> set[str]:
    records = _git("ls-tree", "-r", "-z", "--full-tree", "HEAD").decode("utf-8").split("\0")
    return {record.split("\t", 1)[1] for record in records if record.startswith(("100644 ", "100755 "))}


@cache
def _export_files() -> set[str]:
    files = _head_files()
    if ALLOWLIST not in files:
        # A checkout of the public repository already contains just the exported tree.
        return files
    lines = _git("show", f"HEAD:{ALLOWLIST}").decode().splitlines()
    allowlist = [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]
    return {
        path
        for path in files
        if any(path == item or (item.endswith("/") and path.startswith(item)) for item in allowlist)
    }


def _missing_export_links(filename: str, source: str, export: set[str]) -> set[str]:
    env = {}
    tokens = MarkdownIt().parse(source, env)
    destinations = {ref["href"] for ref in env.get("references", {}).values()}
    for token in tokens:
        for child in token.children or ():
            if child.type in {"link_open", "image"}:
                destinations.add(child.attrs["href" if child.type == "link_open" else "src"])
    missing = set()
    for destination in destinations:
        target = urlsplit(destination)
        if target.scheme or target.netloc or not target.path:
            continue
        path = unquote(target.path)
        if posixpath.normpath(posixpath.join(posixpath.dirname(filename), path)) not in export:
            missing.add(path)
    return missing


def _commit_ids(source: str) -> set[str]:
    explicit = {value.lower() for value in GIT_CONTEXT.findall(source)}
    for match in GIT_HEX.finditer(source):
        digest = match[0].lower()
        # Slots and statistics are decimal. Shortened non-Git hashes are marked with an ellipsis.
        if len(digest) == GIT_SHA_LENGTH or (
            not digest.isdecimal() and not source.startswith(("…", "..."), match.end())
        ):
            explicit.add(digest)
    return explicit


@cache
def _published_commit_ids() -> set[str]:
    published = _commit_ids(_git("show", "HEAD:registry/README.md").decode())
    # Use the already-published README so a proposed README edit cannot approve its own Git IDs.
    published.update(_commit_ids(_git("show", "refs/remotes/public/main:README.md", optional=True).decode()))
    for path in _head_files():
        if posixpath.dirname(path) == "registry" and path.endswith(".json"):
            payload = json.loads(_git("show", f"HEAD:{path}"))
            if isinstance(commit := payload.get("git_commit"), str):
                published.add(commit)
    return published


def _private_commit_ids(source: str, published: set[str]) -> set[str]:
    return {digest for digest in _commit_ids(source) if not any(approved.startswith(digest) for approved in published)}


def _png_text_chunks(data: bytes) -> set[bytes]:
    assert data.startswith(PNG_SIGNATURE)
    pos = len(PNG_SIGNATURE)
    text_chunks = set()
    while pos + 12 <= len(data):
        size = int.from_bytes(data[pos : pos + 4], "big")
        kind = data[pos + 4 : pos + 8]
        pos += size + 12
        assert pos <= len(data), "Truncated PNG chunk"
        if kind in PNG_TEXT_CHUNKS:
            text_chunks.add(kind)
        if kind == b"IEND":
            assert pos == len(data), "Unexpected bytes after PNG end"
            return text_chunks
    pytest.fail("PNG has no end chunk")


CREDITS = (
    "Powered by [CoinGecko](https://www.coingecko.com/en/api) · On-chain data provided by "
    "[GeckoTerminal](https://www.geckoterminal.com)"
)


@pytest.mark.parametrize(
    ("filename", "phrases"),
    [
        (
            "TERMS.md",
            (
                "binding agreement",
                "CoinGecko API is the property of CoinGecko",
                "no less protective",
                "disclaim all liability of CoinGecko",
                "full responsibility and liability",
                "collection, storage, use, processing, disclosure and transfer",
                "solely responsible for all disclosures, disclaimers and warnings",
                "volatility and risks",
                "financial decisions or outcomes",
                "general informational purposes only",
                "discrepancies, delays or inaccuracies",
                "https://landing.coingecko.com/excluded-countries/",
                "no endorsement by CoinGecko is implied",
            ),
        ),
        (
            "PRIVACY.md",
            (
                "public default example spec",
                "run ID automatically",
                "expired local cohort archive",
                "lock file",
                "payers, signatures, memo hashes, slots and block times",
                "replaced by a successful refresh",
                "1,024",
                "when the index includes them",
                "least recently used",
                "128",
                "restart clears",
                "request deletion",
            ),
        ),
        ("web/index.html", ("CoinGecko data older than 24 hours is never used", "placebo cache purge")),
    ],
)
def test_audit_policy_and_cache_disclosures(filename: str, phrases: tuple[str, ...]) -> None:
    source = " ".join((ROOT / filename).read_text().lower().split())
    for phrase in phrases:
        assert phrase.lower() in source


def test_readme_describes_the_recorded_demo_and_forward_commitment() -> None:
    readme = " ".join((ROOT / "README.md").read_text().split())
    demo = json.loads((ROOT / "demo/recorded-run.json").read_bytes())["placebo"]
    assert "adjusts for every variant recorded in the trial journal" in readme
    assert f"adjusted p = {demo['adjusted_p_value']:.3f} (N = {demo['n_trials']})" in readme
    methodology, results = readme.split("## Results so far", 1)
    commitment = "every completed forward evaluation of a registered batch"
    assert commitment in methodology.lower()
    assert commitment in results.lower()
    assert "`placebo forward` prints" in readme
    assert "`--publish` writes" in readme
    for phrase in ("with zero latency", "`close[t]`", "later tradeable bars"):
        assert phrase in readme
    assert CREDITS in methodology
    assert CREDITS in results


def test_readme_describes_registration_purge_and_historical_examples() -> None:
    readme = " ".join((ROOT / "README.md").read_text().split())
    for heading in ("How Solana is used", "Register a strategy from the browser"):
        section = readme.split(f"## {heading}", 1)[1].split("## ", 1)[0]
        assert "`registry/journals/<journal_head>.json`" in section
    assert "HTTP 409" in readme
    assert "a `confirmed` blockhash" in readme
    assert "`verified_n_trials` only for forward evaluations" in readme
    assert "Volume-spike panel from the 54-variant batch-2 search" in readme
    assert "development started on 2 December" in readme
    assert "The first public snapshot is dated 2 December 2026" in readme
    assert "34 seconds" not in readme
    for phrase in ("placebo cache purge --all", "encrypted volume", "every five minutes"):
        assert phrase in readme
    assert "CoinGecko data older than 24 hours is never used" in readme


def test_export_link_check_handles_markdown_destinations(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    file = tmp_path / "media" / "untracked.png"
    file.parent.mkdir()
    file.touch()
    source = """
[file](<registered note.md> 'single-quoted title')
[nested parenthesis](details(v1).md "double-quoted title")
[hidden](<docs/private note.md> (parenthesized title))
![working copy](media/untracked.png "not in HEAD")
[ref][ref-note]

[ref-note]: <docs/reference note.md> "reference title"

```markdown
[example](media/inside-fence.png)
```
"""
    export = _export_files() | {"registered note.md", "details(v1).md"}
    assert "media/landing.png" in export
    assert ALLOWLIST not in export
    assert _missing_export_links("README.md", source, export) == {
        "docs/private note.md",
        "media/untracked.png",
        "docs/reference note.md",
    }


@pytest.mark.parametrize(
    "source", ["docs/private.md", "https://example.test/docs/", "Claude", "Anthropic", "Codex", "GPT-6"]
)
def test_private_text_check_covers_paths_and_tool_names(source: str) -> None:
    assert PRIVATE_TEXT.search(source)


def test_commit_check_rejects_an_unpublished_git_id() -> None:
    published = _published_commit_ids()
    unpublished = "deadbeef" * 5
    assert _private_commit_ids(f"Git commit `{unpublished}` or `deadbeef`.", published) == {unpublished, "deadbeef"}
    assert not _private_commit_ids("4ffd49fcda385557286ca9adb0409cabf230bee3 (`4ffd49f`)", published)


@pytest.mark.parametrize("chunk", [b"tEXt", b"iTXt", b"zTXt"])
def test_png_metadata_check_detects_text_chunks(chunk: bytes) -> None:
    # Insert a chunk with an empty body and CRC placeholder. Detection needs only chunk boundaries.
    png = b"\x89PNG\r\n\x1a\n" + b"\0" * 4 + chunk + b"\0" * 4 + b"\0\0\0\0IEND\xaeB`\x82"
    assert _png_text_chunks(png) == {chunk}


class PageText(HTMLParser):
    def __init__(self, source: str) -> None:
        super().__init__()
        self.in_main = False
        self.in_footer = False
        self.main: list[str] = []
        self.footer_links: set[str] = set()
        self.feed(source)
        self.close()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "main":
            self.in_main = True
        elif tag == "footer":
            self.in_footer = True
        elif self.in_footer and tag == "a" and (href := dict(attrs).get("href")):
            self.footer_links.add(href)

    def handle_endtag(self, tag: str) -> None:
        if tag == "main":
            self.in_main = False
        elif tag == "footer":
            self.in_footer = False

    def handle_data(self, data: str) -> None:
        if self.in_main:
            self.main.append(data)


@pytest.mark.parametrize("filename", DOCUMENTS)
def test_relative_document_links_resolve_in_the_public_export(filename: str) -> None:
    assert not _missing_export_links(filename, (ROOT / filename).read_text(), _export_files())


@pytest.mark.parametrize("page", PAGES, ids=lambda path: path.relative_to(WEB).as_posix())
def test_footer_links_to_terms_and_privacy(page: Path) -> None:
    parsed = PageText(page.read_text())
    assert {"/terms.html", "/privacy.html"} <= parsed.footer_links


@pytest.mark.parametrize("filename", POLICIES)
def test_policy_html_matches_markdown(filename: str) -> None:
    markdown = (ROOT / filename).read_text()
    text = re.sub(r"^#{1,6} +", "", markdown, flags=re.M)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text).replace("`", "")
    html = (WEB / filename.replace(".md", ".html").lower()).read_text()
    assert " ".join("".join(PageText(html).main).split()) == " ".join(text.split())


@pytest.mark.parametrize(
    "page", [*(ROOT / filename for filename in DOCUMENTS), *PAGES], ids=lambda path: path.relative_to(ROOT).as_posix()
)
def test_public_copy_has_no_private_references(page: Path) -> None:
    source = page.read_text()
    assert not (match := PRIVATE_TEXT.search(unquote(source))), match
    assert not _private_commit_ids(source, _published_commit_ids())


@pytest.mark.parametrize("image", sorted((ROOT / "media").glob("*.png")), ids=lambda path: path.name)
def test_public_pngs_have_no_text_metadata(image: Path) -> None:
    assert not _png_text_chunks(image.read_bytes())
