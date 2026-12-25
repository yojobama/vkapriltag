#!/usr/bin/env python3
"""Checks the C++ and shader sources: function comments that name every parameter, names, British spelling.

usage: style_lint.py [FILE...]   (default: all of the project's sources)

The comment stands above the declaration, or above the definition if there is no other declaration:
what the function does, then one line `// Name: meaning.` per parameter. Names are in Pascal case with the
prefixes m_, g_, s_ and p; short names and the formula symbols in FORMULA are free.
"""
import collections
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SKIP = ("stb_image.h", "library/src/families/")
SUFFIXES = {".h", ".cpp", ".inc", ".comp", ".glsl"}
KEYWORDS = {"if", "for", "while", "switch", "return", "catch", "sizeof", "decltype", "alignas", "noexcept", "layout",
            "defined", "static_assert", "alignof", "__attribute__", "__declspec", "void"}
TYPE_WORDS = {"const", "unsigned", "int", "char", "float", "double", "bool", "void", "long", "short", "auto", "uint",
              "in", "out", "inout"}

# Names from formulas, and those that other programs or libraries give.
FORMULA = set("""
a_idx apriltag_detector_destroy b_idx bit_x bit_y c1_idx c2_idx d_ref decision_margin decode_sharpening
decode_vectors dt_abs dt_rel dx_old f_max f_min h_out inv_det inv_map inv_s inv_su inv_sv local_size_x local_size_y
local_size_y_id local_size_z_id n_max p_der p_res quad_decimate r_out refine_edges reversed_border sum_b sum_ds
sum_dt sum_du sum_dv td_ref total_width u_end w_sum width_at_border
""".split())
AMERICAN = re.compile(r"\b\w*(?:[Gg]ray(?!code)|[Cc]olor|[Cc]enter|[Nn]ormaliz|[Oo]ptimiz|[Ss]pecializ|[Ii]nitializ|[Rr]ecogniz|"
                      r"[Mm]inimiz|[Mm]aximiz|[Ss]ynchroniz|[Ss]erializ|[Uu]tiliz|[Aa]nalyz|[Nn]eighbor|[Bb]ehavior|"
                      r"[Ll]abeling|[Ll]abeled|\b[Hh]onor|[Aa]rtifact|[Rr]asteriz|[Qq]uantiz|[Vv]isualiz)\w*")
OUTSIDE = re.compile(r"\b(?:VK_\w+|Vk\w+|p?SpecializationInfo|unnormalizedCoordinates|IMREAD_\w+|initializer_list|\w*COLOR\w*)\b")

Function = collections.namedtuple("Function", "file line key params names commented")


def mask(text):
    """The text with comments, literals and preprocessor lines blanked, newlines kept."""
    blank = lambda m: re.sub(r"[^\n]", " ", m.group(0))
    pattern = (r'R"(\w*)\((?:.|\n)*?\)\1"|//[^\n]*|/\*(?:.|\n)*?\*/|"(?:\\.|[^"\\\n])*"|'
               r"(?<![0-9A-Fa-f])'(?:\\.|[^'\\\n])+'")
    text = re.sub(pattern, blank, text)
    return re.sub(r"^[ \t]*#(?:[^\n]*\\\n)*[^\n]*", blank, text, flags=re.M)


def split_parameters(text):
    """The names of the parameters in a parameter list; unnamed ones are left out. Also their count."""
    parts, depth, part = [], 0, ""
    for c in text:
        depth += (c in "(<[{") - (c in ")>]}")
        if c == "," and depth == 0:
            parts.append(part)
            part = ""
        else:
            part += c
    parts = [p.strip() for p in parts + [part] if p.strip() and p.strip() not in ("void", "...")]
    names = []
    for p in parts:
        p = re.split(r"=", p, maxsplit=1)[0]
        inner = re.search(r"\(\s*(?:\w+::)*[&*]+\s*(\w+)\s*(?:\[[^\]]*\]\s*)*\)", p)
        if inner:
            names.append(inner.group(1))
            continue
        p = re.sub(r"\[[^\]]*\]", "", p).strip()
        m = re.search(r"(?:^|[\s&*>])(\w+)$", p)
        if m and m.start(1) > 0 and m.group(1) not in TYPE_WORDS and not re.fullmatch(r"(const|struct)\s+\w+", p):
            names.append(m.group(1))
    return names, len(parts)


def comment_above(lines, line):
    """The comment lines directly above a line, without their slashes."""
    block = []
    line -= 1
    while line >= 0 and re.match(r"\s*//", lines[line]):
        block.insert(0, re.sub(r"^\s*//+ ?", "", lines[line]).rstrip())
        line -= 1
    return block


def described(block):
    """Whether a comment says what the function does, and the names it explains."""
    names = set()
    for text in block:
        m = re.match(r"(\w+(?:(?:, | and )\w+)*): \S", text)
        if m:
            names.update(re.split(r", | and ", m.group(1)))
    first = block[0] if block else ""
    return bool(first) and not re.match(r"\w+: ", first), names


def functions(path, text):
    """All functions declared or defined at namespace or class scope, and all function-like macros."""
    lines, code, name = text.split("\n"), mask(text), path.as_posix()
    line_at = [0]
    for c in code:
        line_at.append(line_at[-1] + (c == "\n"))
    result = []
    for m in re.finditer(r"^[ \t]*#[ \t]*define[ \t]+(\w+)\(([^)]*)\)", text, flags=re.M):
        block = comment_above(lines, line_at[m.start() + len(m.group(0)) - len(m.group(0).lstrip())])
        params = [p.strip() for p in m.group(2).split(",") if p.strip() and p.strip() != "..."]
        ok, names = described(block)
        result.append(Function(name, line_at[m.start()] + 1, "#" + m.group(1), params, names, ok))
    stack, start, i = [], None, 0
    while i < len(code):
        c = code[i]
        if start is None:
            if c.isspace() or c == ";":
                i += 1
                continue
            if c == "}":
                if stack:
                    stack.pop()
                i += 1
                continue
            label = re.compile(r"(public|private|protected)\s*:").match(code, i)
            if label:
                i = label.end()
                continue
            start, parens, initialisers = i, 0, False
        if c in "([":
            parens += 1
        elif c in ")]":
            parens -= 1
        elif parens == 0 and c == ":" and code[i - 1] != ":" and code[i + 1] != ":":
            initialisers = initialisers or re.search(r"\)\s*(noexcept\s*)?$", code[start:i]) is not None
        elif parens == 0 and c in ";{":
            if c == "{" and initialisers and re.match(r"\w", code[i - 1]):
                i = close(code, i)
                continue
            statement = code[start:i]
            entry = parse(statement, stack)
            if entry:
                block = comment_above(lines, line_at[start])
                ok, names = described(block)
                key, params, count = entry
                result.append(Function(name, line_at[start] + 1, f"{key}/{count}", params, names, ok))
            if c == "{":
                scope = re.search(r"\b(namespace|class|struct|union|extern)\b(?![^<]*>)", statement)
                if scope and not entry and "=" not in statement and not re.match(r"\s*enum\b", statement):
                    head = re.sub(r"\s*:(?!:).*", "", statement, flags=re.S)
                    names = re.findall(r"\w+", re.sub(r"alignas\s*\([^)]*\)|\bfinal\b", "", head))
                    stack.append(names[-1] if scope.group(1) in ("class", "struct", "union") else None)
                    i += 1
                else:
                    i = close(code, i)
            else:
                i += 1
            start = None
            continue
        i += 1
    return result


def close(code, i):
    """The position after the bracket that closes the one at position i."""
    depth = 0
    while i < len(code):
        depth += (code[i] == "{") - (code[i] == "}")
        i += 1
        if depth == 0:
            break
    return i


def parse(statement, stack):
    """The key, the parameter names and the parameter count of a function's head; None for anything else."""
    text = re.sub(r"\s+", " ", statement).strip()
    if re.search(r"=\s*(default|delete)$", text) or re.match(r"(using|typedef|friend|static_assert|template class)\b", text):
        return None
    text = re.sub(r"^template ?<(?:[^<>]|<[^<>]*>)*> ?", "", text)
    text = re.sub(r"\[\[[^\]]*\]\] ?|__attribute__ ?\(\(.*?\)\) ?(?=\w)|alignas ?\([^)]*\) ?", "", text)
    text = re.sub(r"\[[^\[\]]*\]", "[]", text)
    m = re.search(r"(operator ?\(\)|operator ?[^\s\w(]+|operator [\w: *&]+|~?\w+) ?\(", text)
    if not m or "=" in re.sub(r"operator ?[^\s\w(]+", "", text[:m.start()]) or m.group(1) in KEYWORDS:
        return None
    before = text[:m.start()].strip()
    owner = re.search(r"((?:\w+::)+)$", before)
    classes = [s for s in stack if s]
    if owner:
        classes = owner.group(1).strip(":").split("::")
        before = before[:owner.start()].strip()
    if not before and not classes:
        return None  # a macro call
    if not before and not classes[-1:] == [m.group(1).lstrip("~")] and "operator" not in m.group(1):
        return None
    depth, i = 0, m.end() - 1
    first = i + 1
    while i < len(text):
        depth += (text[i] == "(") - (text[i] == ")")
        i += 1
        if depth == 0:
            break
    inside = text[first:i - 1]
    if re.fullmatch(r"[\d.\"'\s]+", inside):
        return None  # a variable with an initial value
    params, count = split_parameters(inside)
    return "::".join(classes[-1:] + [m.group(1).replace(" ", "")]), params, count


def check(paths):
    """The problems of the files, as texts."""
    groups = collections.defaultdict(list)
    for path in paths:
        relative = path.resolve().relative_to(ROOT)
        for f in functions(relative, path.read_text(encoding="utf-8").replace("\r\n", "\n")):
            shader = relative.suffix in (".comp", ".glsl")
            groups[(f.file if shader or f.key.startswith("#") else "", f.key)].append(f)
    problems = []
    for (_, key), group in groups.items():
        name = key.split("/")[0].lstrip("#")
        in_headers = [f for f in group if f.commented and f.file.endswith(".h")]
        for file in dict.fromkeys(f.file for f in group):
            here = [f for f in group if f.file == file]
            commented = [f for f in here if f.commented] or in_headers
            if not commented:
                problems.append(f"{file}:{here[0].line}: {name} has no comment")
                continue
            best = max(commented, key=lambda f: len(f.names))
            missing = [p for p in best.params if p not in best.names]
            if missing and best.file == file:
                problems.append(f"{file}:{best.line}: the comment of {name} does not explain {', '.join(missing)}")
    return problems


def check_words(paths):
    """The American spellings and snake_case names of the files, as texts."""
    problems = []
    for path in paths:
        name, text = path.relative_to(ROOT).as_posix(), path.read_text(encoding="utf-8").replace("\r\n", "\n")
        for number, line in enumerate(text.split("\n"), 1):
            for word in AMERICAN.findall(OUTSIDE.sub("", line)):
                problems.append(f"{name}:{number}: American spelling: {word}")
        seen = set()
        for number, line in enumerate(mask(text).split("\n"), 1):
            for m in re.finditer(r"(?:[\w>\]*&] ?[*&]*|, ?)\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+)_?\b(?= ?(?:=|;|,|\)|\[|\{))", line):
                word = m.group(1)
                long_parts = [p for p in word.split("_") if len(p) > 2]
                if long_parts and word not in FORMULA and word not in seen and not word.endswith("_t"):
                    seen.add(word)
                    problems.append(f"{name}:{number}: snake_case name: {word}")
    return problems


def main():
    """Checks the files given on the command line, or all of them."""
    every = [p for d in ("library", "apps", "bindings", "tests", "tools") for p in sorted((ROOT / d).rglob("*"))
             if p.suffix in SUFFIXES and not any(s in p.as_posix() for s in SKIP)]
    problems = check(every) + check_words(every)
    if len(sys.argv) > 1:
        chosen = {pathlib.Path(a).resolve().relative_to(ROOT).as_posix() for a in sys.argv[1:]}
        problems = [p for p in problems if p.split(":")[0] in chosen]
    print("\n".join(problems))
    print(f"{len(problems)} problems in {len(every)} files")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
