"""Lexical evidence for the source audits. Never execute or import a project."""

from __future__ import annotations

from html.parser import HTMLParser
import re


_MARKUP = {".html", ".htm", ".vue", ".svelte", ".astro", ".svg"}
_SCRIPTS = {".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".gd", ".py", ".cs", ".rs"}
_GODOT_RESOURCES = {".tres", ".tscn"}


class _Scripts(HTMLParser):
    """Keep inline code, not prose, HTML comments, CSS, or data scripts."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.parts: list[str] = []
        self.active = False
        self.inert = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("template", "noscript", "textarea"):
            self.inert += 1
        if tag == "script" and not self.inert:
            values = dict(attrs)
            mime = (values.get("type") or "").partition(";")[0].strip().lower()
            self.active = "src" not in values and mime in (
                "", "module", "text/javascript", "application/javascript",
                "text/ecmascript", "application/ecmascript", "text/typescript",
            )

    def handle_endtag(self, tag):
        if tag in ("template", "noscript", "textarea"):
            self.inert = max(0, self.inert - 1)
        if tag == "script":
            self.active = False

    def handle_data(self, data):
        if self.active:
            self.parts.append(data)


# Consume quoted tokens first, so a URL, an escaped quote, or a color such
# as Color("#abcdef") cannot be mistaken for the beginning of a comment.
_STRINGS = r'''(?P<quoted>"""[\s\S]*?(?:"""|\Z)|\x27{3}[\s\S]*?(?:\x27{3}|\Z)|"(?:\\[\s\S]|[^"\\])*"?|'(?:\\[\s\S]|[^'\\])*'?|`(?:\\[\s\S]|[^`\\])*`?)'''
_BLOCK = r"/\*[\s\S]*?(?:\*/|\Z)"
_HTML_COMMENT = re.compile(r"<!--[\s\S]*?(?:-->|\Z)")
_C = re.compile(_STRINGS + r"|//[^\r\n]*|" + _BLOCK + "|" + _HTML_COMMENT.pattern)
_HASH = re.compile(_STRINGS + r"|#[^\r\n]*")
_INI = re.compile(_STRINGS + r"|;[^\r\n]*")
_CSS = re.compile(_STRINGS + "|" + _BLOCK)
_RESOURCE_TYPE = re.compile(r'^\s*\[(?:node|sub_resource|gd_resource)\b[^\]\n]*?\btype="(\w+)"', re.M)


def _blank(match: re.Match[str]) -> str:
    return " " + "\n" * match[0].count("\n")


def source_evidence(text: str, suffix: str, *, colors: bool = False) -> str:
    """Exclude inert text from density estimates; retain color strings and line numbers for OKLab."""
    suffix = suffix.lower()
    if suffix in _MARKUP:
        if colors:
            text = _HTML_COMMENT.sub(_blank, text)
        else:
            scripts = _Scripts()
            scripts.feed(text)
            scripts.close()
            text = "\n".join(scripts.parts)
    elif suffix in _GODOT_RESOURCES and not colors:
        # Declarative resource types are live even though Godot quotes them.
        types = _RESOURCE_TYPE.findall(text)
        return _INI.sub(_blank, text) + "\n" + "\n".join(t + "()" for t in types)
    elif not colors and suffix not in _SCRIPTS:
        return ""

    if suffix in (".gd", ".py", ".yaml", ".yml", ".toml"):
        tokens = _HASH
    elif suffix in _GODOT_RESOURCES or suffix == ".godot":
        tokens = _INI
    elif suffix == ".css":
        tokens = _CSS
    else:
        tokens = _C
    if colors:
        return tokens.sub(lambda m: m[0] if m.lastgroup == "quoted" else _blank(m), text)
    return tokens.sub(_blank, text)
