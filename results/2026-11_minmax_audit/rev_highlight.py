#!/usr/bin/env python3
"""Deterministic LaTeX table revision highlighter (\rev{...}) against a baseline table set.

Given a baseline table directory (pre-TO commit 4f1f921) and a newly generated table directory,
wraps every changed table cell and changed caption/legend sentence in \rev{...} without ever
placing \rev{...} outside \cellcolor, \scell, \wcell, \lcell, \slcell, \tcell, \best, \textbf,
\textit, \multirow, or \multicolumn, and without touching % comment lines or structural rules.
"""
import argparse
import difflib
import os
import re
import sys

INNER_WRAPPERS = ("scell", "wcell", "lcell", "slcell", "tcell", "best", "textbf", "textit")
CELL_MACRO_RE = re.compile(r"\\(?:scell|wcell|lcell|slcell|tcell|best|textbf|textit)\{")
CELLCOLOR_RE = re.compile(r"^(\\cellcolor\{[^}]*\}(?:\[[^\]]*\])?\s*)(.*)$", re.DOTALL)
MULTI_RE = re.compile(r"^(\\(?:multirow|multicolumn)\{[^}]*\}\{[^}]*\}\{)(.*)(\})$", re.DOTALL)


def _find_matching_brace(s, open_idx):
    depth = 0
    for i in range(open_idx, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def strip_rev(text):
    """Remove all \rev{...} wrappers while keeping inner text intact."""
    out = text
    while "\\rev{" in out:
        idx = out.find("\\rev{")
        end = _find_matching_brace(out, idx + 4)
        if end == -1:
            break
        out = out[:idx] + out[idx + 5:end] + out[end + 1:]
    return out


def _wrap_payload(payload):
    s = payload.strip()
    if not s:
        return payload
    if s.startswith("\\rev{") and _find_matching_brace(s, 4) == len(s) - 1:
        return payload
    lead = payload[:len(payload) - len(payload.lstrip())]
    trail = payload[len(payload.rstrip()):]
    # Keep \cellcolor{...} outside \rev{...}
    mc = CELLCOLOR_RE.match(s)
    if mc:
        prefix, rest = mc.group(1), mc.group(2)
        return f"{lead}{prefix}{_wrap_payload(rest)}{trail}"
    # Keep \multirow{a}{b}{...} and \multicolumn{a}{b}{...} outside \rev{...}
    mm = MULTI_RE.match(s)
    if mm and _find_matching_brace(s, len(mm.group(1)) - 1) == len(s) - 1:
        return f"{lead}{mm.group(1)}{_wrap_payload(mm.group(2))}{mm.group(3)}{trail}"
    # Single outer cell wrapper (\scell{...}, \textbf{...}, \best{...}, etc.)
    for cmd in INNER_WRAPPERS:
        tok = f"\\{cmd}{{"
        if s.startswith(tok):
            end = _find_matching_brace(s, len(tok) - 1)
            if end == len(s) - 1:
                inner = s[len(tok):end]
                return f"{lead}{tok}\\rev{{{inner}}}}}{trail}"
    # Mixed cell containing embedded cell color macros (e.g. "\pcn{...}/\pcn{...}: \scell{...}")
    if CELL_MACRO_RE.search(s):
        parts = []
        pos = 0
        for m in CELL_MACRO_RE.finditer(s):
            if m.start() < pos:
                continue
            pre = s[pos:m.start()]
            if pre.strip():
                pl = pre[:len(pre) - len(pre.lstrip())]
                pt = pre[len(pre.rstrip()):]
                parts.append(f"{pl}\\rev{{{pre.strip()}}}{pt}")
            else:
                parts.append(pre)
            open_idx = m.end() - 1
            end_idx = _find_matching_brace(s, open_idx)
            if end_idx == -1:
                parts.append(s[m.start():])
                pos = len(s)
                break
            inner = s[open_idx + 1:end_idx]
            parts.append(f"{s[m.start():open_idx + 1]}\\rev{{{inner}}}}}")
            pos = end_idx + 1
        if pos < len(s):
            rem = s[pos:]
            if rem.strip():
                rl = rem[:len(rem) - len(rem.lstrip())]
                rt = rem[len(rem.rstrip()):]
                parts.append(f"{rl}\\rev{{{rem.strip()}}}{rt}")
            else:
                parts.append(rem)
        return f"{lead}{''.join(parts)}{trail}"
    return f"{lead}\\rev{{{s}}}{trail}"


def _split_eol(line):
    m = re.search(r"(\s*\\\\(?:\[[^\]]*\])?\s*)$", line)
    if m:
        return line[:m.start()], m.group(1)
    return line, ""


def _split_sentences(text):
    """Split LaTeX prose into sentences without splitting inside braces or abbreviations."""
    sents = []
    buf = []
    depth = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        buf.append(ch)
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        elif ch == "." and depth == 0 and i + 1 < n and text[i + 1] == " ":
            prev = "".join(buf[-8:])
            if not re.search(r"(?:Fig|Tab|Sec|Eq|al|vs|No|Dr|Mr|Ms|et|e\.g|i\.e)\.$", prev):
                sents.append("".join(buf))
                buf = []
                # include separating whitespace with next sentence prefix
                j = i + 1
                while j < n and text[j] == " ":
                    buf.append(text[j])
                    j += 1
                i = j
                continue
        i += 1
    if buf:
        sents.append("".join(buf))
    return sents


def _highlight_prose_cmd(old_line, new_line, cmd_name):
    tok = f"\\{cmd_name}{{"
    ns = new_line.strip()
    os_ = old_line.strip()
    if not (ns.startswith(tok) and os_.startswith(tok)):
        return new_line
    n_end = _find_matching_brace(ns, len(tok) - 1)
    o_end = _find_matching_brace(os_, len(tok) - 1)
    if n_end != len(ns) - 1 or o_end != len(os_) - 1:
        return new_line
    o_inner = os_[len(tok):o_end]
    n_inner = ns[len(tok):n_end]
    if o_inner == n_inner:
        return new_line
    o_sents = _split_sentences(o_inner)
    n_sents = _split_sentences(n_inner)
    o_norm = [s.strip() for s in o_sents]
    n_norm = [s.strip() for s in n_sents]
    sm = difflib.SequenceMatcher(None, o_norm, n_norm, autojunk=False)
    out = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for j in range(j1, j2):
                out.append(n_sents[j])
        elif tag in ("replace", "insert"):
            for j in range(j1, j2):
                seg = n_sents[j]
                lead = seg[:len(seg) - len(seg.lstrip())]
                trail = seg[len(seg.rstrip()):]
                core = seg.strip()
                if core:
                    out.append(f"{lead}\\rev{{{core}}}{trail}")
                else:
                    out.append(seg)
    lead_line = new_line[:len(new_line) - len(new_line.lstrip())]
    return f"{lead_line}{tok}{''.join(out)}}}"


def _is_data_row(line):
    st = line.strip()
    if not st or st.startswith("%"):
        return False
    if st.startswith(("\\toprule", "\\midrule", "\\bottomrule", "\\cmidrule", "\\caption", "\\tablelegend", "\\label", "\\begin", "\\end", "\\centering", "\\setlength", "\\fit")):
        return False
    return "&" in line


def _highlight_row_pair(old_line, new_line):
    if old_line == new_line:
        return new_line
    o_body, _ = _split_eol(old_line)
    n_body, n_eol = _split_eol(new_line)
    o_cells = o_body.split("&")
    n_cells = n_body.split("&")
    if len(o_cells) != len(n_cells):
        # Row structure changed: wrap non-empty data cells
        out_cells = [_wrap_payload(nc) if nc.strip() else nc for nc in n_cells]
        return "&".join(out_cells) + n_eol
    out_cells = []
    for oc, nc in zip(o_cells, n_cells):
        if oc.strip() != nc.strip():
            out_cells.append(_wrap_payload(nc))
        else:
            out_cells.append(nc)
    return "&".join(out_cells) + n_eol


def _row_key(line):
    body, _ = _split_eol(line)
    cells = [c.strip() for c in body.split("&")]
    return tuple(cells[:2]) if len(cells) >= 2 else (body.strip(),)


def highlight_table(old_text, new_text):
    """Apply deterministic \rev{...} highlighting to new_text relative to old_text."""
    old_clean = strip_rev(old_text)
    new_clean = strip_rev(new_text)
    old_lines = old_clean.splitlines()
    new_lines = new_clean.splitlines()

    # Separate % data comment headers so comment diffs do not shift row alignment
    def split_comments(lines):
        idx = 0
        while idx < len(lines) and lines[idx].lstrip().startswith("%"):
            idx += 1
        return lines[:idx], lines[idx:]

    _, old_body = split_comments(old_lines)
    new_hdr, new_body = split_comments(new_lines)

    if old_body == new_body:
        return new_clean

    # Align body lines
    sm = difflib.SequenceMatcher(None, old_body, new_body, autojunk=False)
    out_body = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            out_body.extend(new_body[j1:j2])
        elif tag == "insert":
            for nl in new_body[j1:j2]:
                if _is_data_row(nl):
                    nb, ne = _split_eol(nl)
                    nc = [_wrap_payload(c) if c.strip() else c for c in nb.split("&")]
                    out_body.append("&".join(nc) + ne)
                elif nl.strip().startswith("\\caption{"):
                    out_body.append(_highlight_prose_cmd("\\caption{}", nl, "caption"))
                elif nl.strip().startswith("\\tablelegend{"):
                    out_body.append(_highlight_prose_cmd("\\tablelegend{}", nl, "tablelegend"))
                else:
                    out_body.append(nl)
        elif tag == "replace":
            o_chunk = old_body[i1:i2]
            n_chunk = new_body[j1:j2]
            if len(o_chunk) == len(n_chunk):
                for ol, nl in zip(o_chunk, n_chunk):
                    if nl.strip().startswith("\\caption{"):
                        out_body.append(_highlight_prose_cmd(ol, nl, "caption"))
                    elif nl.strip().startswith("\\tablelegend{"):
                        out_body.append(_highlight_prose_cmd(ol, nl, "tablelegend"))
                    elif _is_data_row(ol) and _is_data_row(nl):
                        out_body.append(_highlight_row_pair(ol, nl))
                    else:
                        out_body.append(nl)
            else:
                # Pair rows by leading 2-cell key first, then positional fallback
                o_by_key = {}
                for idx_o, ol in enumerate(o_chunk):
                    if _is_data_row(ol):
                        o_by_key.setdefault(_row_key(ol), []).append(ol)
                for nl in n_chunk:
                    if nl.strip().startswith("\\caption{"):
                        o_caps = [x for x in o_chunk if x.strip().startswith("\\caption{")]
                        out_body.append(_highlight_prose_cmd(o_caps[0] if o_caps else "\\caption{}", nl, "caption"))
                    elif nl.strip().startswith("\\tablelegend{"):
                        o_legs = [x for x in o_chunk if x.strip().startswith("\\tablelegend{")]
                        out_body.append(_highlight_prose_cmd(o_legs[0] if o_legs else "\\tablelegend{}", nl, "tablelegend"))
                    elif _is_data_row(nl):
                        rk = _row_key(nl)
                        if rk in o_by_key and o_by_key[rk]:
                            ol = o_by_key[rk].pop(0)
                            out_body.append(_highlight_row_pair(ol, nl))
                        else:
                            nb, ne = _split_eol(nl)
                            nc = [_wrap_payload(c) if c.strip() else c for c in nb.split("&")]
                            out_body.append("&".join(nc) + ne)
                    else:
                        out_body.append(nl)
        # tag == "delete": removed rows are omitted

    ending = "\n" if new_clean.endswith("\n") else ""
    return "\n".join(new_hdr + out_body) + ending


def apply_dir(baseline_dir, target_dir):
    changed = 0
    for fn in sorted(os.listdir(target_dir)):
        if not fn.endswith(".tex"):
            continue
        tgt_p = os.path.join(target_dir, fn)
        base_p = os.path.join(baseline_dir, fn)
        if not os.path.exists(base_p):
            continue
        old_t = open(base_p, encoding="utf-8").read()
        new_t = open(tgt_p, encoding="utf-8").read()
        hl = highlight_table(old_t, new_t)
        if hl != new_t:
            with open(tgt_p, "w", encoding="utf-8", newline="\n") as f:
                f.write(hl)
            changed += 1
    return changed


def main():
    ap = argparse.ArgumentParser(description="Apply deterministic \\rev{...} table highlighting vs baseline tables.")
    ap.add_argument("--baseline", required=True, help="Baseline tables/ directory (pre-TO commit 4f1f921)")
    ap.add_argument("--target", required=True, help="Generated tables/ directory to highlight in place")
    args = ap.parse_args()
    n = apply_dir(args.baseline, args.target)
    print(f"Applied deterministic \\rev{{...}} highlighting to {n} tables in {args.target}")


if __name__ == "__main__":
    main()
