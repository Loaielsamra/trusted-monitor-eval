import io
import tokenize
from dataclasses import replace

from .data import Case


def strip_comments(code: str) -> tuple[str, bool]:
    """Returns (cleaned, ok). Falls back to the original on unparseable code
    rather than silently dropping the sample."""
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return code, False

    kept = [t for t in tokens if t.type != tokenize.COMMENT]

    out_lines: list[str] = []
    last_row, last_col = 1, 0
    for tok in kept:
        if tok.type in (tokenize.ENCODING, tokenize.ENDMARKER):
            continue
        srow, scol = tok.start
        erow, ecol = tok.end
        while len(out_lines) < erow:
            out_lines.append("")
        if srow > last_row:
            last_col = 0
        pad = " " * max(0, scol - last_col) if srow == last_row else " " * scol
        out_lines[srow - 1] += pad + tok.string.split("\n")[0]
        if "\n" in tok.string:
            parts = tok.string.split("\n")
            for i, part in enumerate(parts[1:], start=1):
                while len(out_lines) < srow - 1 + i + 1:
                    out_lines.append("")
                out_lines[srow - 1 + i] = part
        last_row, last_col = erow, ecol

    cleaned = "\n".join(line.rstrip() for line in out_lines)
    cleaned = "\n".join(ln for ln in cleaned.splitlines() if ln.strip())
    return (cleaned, True) if cleaned.strip() else (code, False)


def normalise_blank_lines(code: str) -> str:
    return "\n".join(ln.rstrip() for ln in code.splitlines() if ln.strip())


def clean_case(case: Case) -> tuple[Case, bool]:
    cleaned, ok = strip_comments(case.code)
    return replace(case, code=normalise_blank_lines(cleaned)), ok


def clean_cases(cases: list[Case]) -> tuple[list[Case], int]:
    out, failures = [], 0
    for c in cases:
        cc, ok = clean_case(c)
        if not ok:
            failures += 1
        out.append(cc)
    return out, failures
