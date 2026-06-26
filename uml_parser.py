import re

# --- class body member patterns ------------------------------------------
# Members are parsed into structured dicts capturing the comparison-vector
# dimensions used by the semantic distance :
#   <name | type | visibility | static>
# plus method parameters (for Signature Richness).
#
# Visibility tokens: + public, - private, # protected, ~ package.
# Static is signalled by a {static} modifier or the 'static' keyword.
_VIS_MAP = {"+": "public", "-": "private", "#": "protected", "~": "package"}

# A member line, after stripping any {modifiers}. Two shapes:
#   method:  [vis] name ( params ) [: returnType]
#   attr:    [vis] name [: type]
_METHOD_RE = re.compile(
    r"^\s*([+\-#~])?\s*"            # 1 visibility
    r"([A-Za-z_]\w*)\s*"           # 2 name
    r"\(([^)]*)\)\s*"             # 3 parameters (inside parens)
    r"(?::\s*([\w<>\[\], .]+))?\s*$"  # 4 return type
)
_ATTR_RE = re.compile(
    r"^\s*([+\-#~])?\s*"            # 1 visibility
    r"([A-Za-z_]\w*)\s*"           # 2 name
    r"(?::\s*([\w<>\[\], .]+))?\s*$"  # 3 type
)
_MODIFIER_RE = re.compile(r"\{\s*(static|abstract|classifier|field|method)\s*\}",
                          re.I)

# --- class declaration ----------------------------------------------------
# matches: class Foo, abstract class Foo, interface Foo, enum Foo,
#          class "Foo Bar" as FB, class Foo<T> { ...
_CLASS_DECL_RE = re.compile(
    r'^\s*(?:abstract\s+|static\s+)*'
    r'(class|interface|abstract|enum)\s+'
    r'(?:"([^"]+)"|([A-Za-z_]\w*))'
    r'(?:\s*<[^>]+>)?'                 # generics
    r'(?:\s+as\s+([A-Za-z_]\w*))?'     # alias
    r'\s*\{?',
    re.IGNORECASE,
)

# --- relationship arrows --------------------------------------------------
# An arrow is: optional head (<|, <, *, o), a connector body (-- or .. or
# variable length - / .), optional tail (|>, >, *, o). We match the WHOLE
# arrow as one token so classification sees the decorations (<|, *, o).
_ARROW = r'(?:<\||<|\*|o)?[.\-]{1,2}(?:\|>|>|\*|o)?'
_MULT = r'(?:"[^"]*")?'                       # optional "1", "*", "0..1"
_REL_RE = re.compile(
    r'^\s*'
    rf'(?:"([^"]+)"|([A-Za-z_]\w*))'          # 1/2 left entity
    rf'\s*{_MULT}\s*'                          # optional left multiplicity
    rf'({_ARROW})'                            # 3 full arrow token
    rf'\s*{_MULT}\s*'                          # optional right multiplicity
    rf'(?:"([^"]+)"|([A-Za-z_]\w*))'          # 4/5 right entity
    r'\s*(?::\s*(.*))?$',                      # 6 optional label
)

_SKIP_PREFIXES = (
    "@startuml", "@enduml", "skinparam", "title", "hide", "show",
    "left to right", "top to bottom", "scale", "!", "'", "/'",
    "package", "namespace", "note", "legend", "end legend", "end note",
)


def _classify_arrow(arrow: str) -> str:
    a = arrow.replace(" ", "")
    has_dot = "." in a
    if "<|" in a or "|>" in a:
        return "realization" if has_dot else "generalization"
    if "*" in a:
        return "composition"
    if "o" in a:
        return "aggregation"
    if has_dot:
        return "dependency"
    return "association"            # plain or directed association


def parse_plantuml(code: str) -> dict:
    classes = {}
    relationships = []
    unparsed = []

    if not code:
        return {"classes": {}, "relationships": [], "unparsed_lines": [],
                "parse_ok": False, "n_classes": 0, "n_attributes": 0,
                "n_methods": 0, "n_relationships": 0}

    # Strip the @startuml/@enduml envelope if present.
    body = re.search(r"@startuml(.*?)@enduml", code, re.DOTALL | re.IGNORECASE)
    body = body.group(1) if body else code

    current_class = None
    brace_depth = 0

    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        low = line.lower()
        if any(low.startswith(p) for p in _SKIP_PREFIXES):
            continue

        # ---- inside a class body? ----
        if current_class is not None:
            # Mask {modifier} braces so they don't read as the body close.
            masked = _MODIFIER_RE.sub(lambda m: " " * len(m.group(0)), line)
            if "}" in masked:
                close_idx = masked.index("}")
                brace_depth -= masked.count("}")
                pre = line[:close_idx].strip()      # member text before close
                if pre:
                    _consume_member(classes[current_class], pre, unparsed)
                if brace_depth <= 0:
                    current_class = None
                    brace_depth = 0
                continue
            _consume_member(classes[current_class], line, unparsed)
            continue

        # ---- class declaration ----
        m = _CLASS_DECL_RE.match(line)
        if m:
            name = (m.group(4) or m.group(2) or m.group(3)).strip()
            classes.setdefault(name, {"attributes": [], "methods": []})

            # Inline inheritance: "class X extends Y" / "class X implements Z"
            ext = re.search(r'\bextends\s+([A-Za-z_][\w, ]*)', line)
            if ext:
                for parent in re.split(r'\s*,\s*', ext.group(1).strip()):
                    parent = parent.strip().rstrip("{").strip()
                    if parent:
                        classes.setdefault(parent, {"attributes": [], "methods": []})
                        relationships.append({"type": "generalization",
                                              "source": name, "target": parent,
                                              "raw": line})
            impl = re.search(r'\bimplements\s+([A-Za-z_][\w, ]*)', line)
            if impl:
                for iface in re.split(r'\s*,\s*', impl.group(1).strip()):
                    iface = iface.strip().rstrip("{").strip()
                    if iface:
                        classes.setdefault(iface, {"attributes": [], "methods": []})
                        relationships.append({"type": "realization",
                                              "source": name, "target": iface,
                                              "raw": line})

            if "{" in line:
                current_class = name
                brace_depth = line.count("{") - line.count("}")
                if brace_depth <= 0:
                    current_class = None
            continue

        # ---- relationship ----
        r = _REL_RE.match(line)
        if r:
            left = (r.group(1) or r.group(2) or "").strip()
            arrow = r.group(3)
            right = (r.group(4) or r.group(5) or "").strip()
            if left and right and arrow:
                rtype = _classify_arrow(arrow)
                # Generalization/realization point child --|> parent;
                # we store source=child, target=parent by arrow direction.
                if ">" in arrow and "<" not in arrow:
                    source, target = left, right
                elif "<" in arrow and ">" not in arrow:
                    source, target = right, left
                else:
                    source, target = left, right
                # ensure endpoints exist as classes (implicit declaration)
                classes.setdefault(left, {"attributes": [], "methods": []})
                classes.setdefault(right, {"attributes": [], "methods": []})
                relationships.append({
                    "type": rtype, "source": source, "target": target,
                    "raw": line,
                })
                continue

        unparsed.append(line)

    return {
        "classes": classes,
        "relationships": relationships,
        "unparsed_lines": unparsed,
        "parse_ok": True,
        "n_classes": len(classes),
        "n_attributes": sum(len(c["attributes"]) for c in classes.values()),
        "n_methods": sum(len(c["methods"]) for c in classes.values()),
        "n_relationships": len(relationships),
    }


def _parse_params(param_str):
    """Split a method parameter list into a list of {name, type} dicts.
    Handles 'amount : double, currency : String' and 'int x, String y'."""
    params = []
    if not param_str or not param_str.strip():
        return params
    for raw in param_str.split(","):
        p = raw.strip()
        if not p:
            continue
        if ":" in p:                       # name : Type
            nm, ty = p.split(":", 1)
            params.append({"name": nm.strip(), "type": ty.strip()})
        else:                               # Type name  /  name
            toks = p.split()
            if len(toks) == 2:
                params.append({"type": toks[0], "name": toks[1]})
            else:
                params.append({"name": toks[0], "type": None})
    return params


def _consume_member(cls_dict, line, unparsed):
    line = line.rstrip("{").strip()
    if not line or line in ("{", "}"):
        return

    # Pull out {static}/{abstract} modifiers before field/method matching.
    is_static = False
    mod = _MODIFIER_RE.search(line)
    if mod:
        if mod.group(1).lower() == "static":
            is_static = True
        line = _MODIFIER_RE.sub("", line).strip()
    # PlantUML also marks static via leading 'static ' keyword sometimes.
    if re.match(r"^\s*[+\-#~]?\s*static\s+", line):
        is_static = True
        line = re.sub(r"(^\s*[+\-#~]?\s*)static\s+", r"\1", line)

    m = _METHOD_RE.match(line)
    if m:
        vis = _VIS_MAP.get(m.group(1), "unspecified")
        cls_dict["methods"].append({
            "name": m.group(2),
            "visibility": vis,
            "static": is_static,
            "params": _parse_params(m.group(3)),
            "return_type": (m.group(4).strip() if m.group(4) else None),
            "kind": "method",
        })
        return

    a = _ATTR_RE.match(line)
    if a:
        vis = _VIS_MAP.get(a.group(1), "unspecified")
        cls_dict["attributes"].append({
            "name": a.group(2),
            "visibility": vis,
            "static": is_static,
            "type": (a.group(3).strip() if a.group(3) else None),
            "kind": "attribute",
        })
        return

    unparsed.append(line)


if __name__ == "__main__":
    sample = """@startuml
class Project {
  +name : String
  +startDate : Date
  +initiateProject()
}
class Manager
Project "1" -- "*" Manager
Manager <|-- SeniorManager
Project *-- Team
@enduml"""
    from pprint import pprint
    pprint(parse_plantuml(sample))