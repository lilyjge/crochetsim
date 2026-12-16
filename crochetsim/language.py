"""Native crochet programs. Compilation has no geometry or numerical dependencies."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Literal, NoReturn

Mode = Literal["flat", "joined", "spiral"]
CourseKind = Literal["chain", "mr", "row", "round", "oval", "fold"]
StitchKind = str
IssueKind = Literal["syntax", "semantic", "unsupported", "limit"]
MAX_STITCHES = 200_000
MAX_DEPTH = 32

# Number of input and output loops per operation.
POSTS = ("sc", "hdc", "dc", "tr", "slst")
_SHAPE = re.compile(r"(?:(sc|hdc|dc|tr)_)?(inc|dec)([1-9][0-9]{0,8})?")


def arity(kind: str) -> tuple[int, int]:
    if kind in ("mr", "chain", "oval"):
        return 0, 1
    if kind in POSTS:
        return 1, 1
    match = _SHAPE.fullmatch(kind)
    if not match or match[3] == "1":
        raise ValueError(kind)
    n = int(match[3] or 2)
    return (1, n) if match[2] == "inc" else (n, 1)


def post_type(kind):
    if kind in POSTS:
        return kind
    return kind.split("_")[0] if "_" in kind else "sc"


@dataclass(frozen=True, slots=True)
class Issue:
    kind: IssueKind
    message: str
    line: int
    column: int


class PatternError(ValueError):
    def __init__(self, issue: Issue):
        self.issue = issue
        super().__init__(f"{issue.line}:{issue.column} {issue.kind}: {issue.message}")


def _fail(kind: IssueKind, message: str, line: int, column: int = 1) -> NoReturn:
    raise PatternError(Issue(kind, message, line, column))


@dataclass(frozen=True, slots=True)
class StitchOp:
    kind: StitchKind
    count: int = 1
    line: int = 1
    column: int = 1
    end_column: int | None = None
    color: str | None = None


@dataclass(frozen=True, slots=True)
class Repeat:
    body: tuple[StitchOp | Repeat, ...]
    count: int
    line: int = 1
    column: int = 1
    end_column: int | None = None


@dataclass(frozen=True, slots=True)
class CourseSpec:
    kind: CourseKind
    operations: tuple[StitchOp | Repeat, ...]
    expected: int | None = None
    line: int = 1
    loop: str = "both"
    foundation: str = "sc"
    turn: bool = False


@dataclass(frozen=True, slots=True)
class PartSpec:
    name: str
    mode: Mode
    courses: tuple[CourseSpec, ...]
    cinched: bool = False
    line: int = 1
    end_line: int | None = None


@dataclass(frozen=True, slots=True)
class Span:
    part: str
    course: int
    first: int
    last: int
    column: int = 1


@dataclass(frozen=True, slots=True)
class Sew:
    left: Span
    right: Span
    line: int = 1
    internal: bool = False
    angle: int | None = None


@dataclass(frozen=True, slots=True)
class Program:
    parts: tuple[PartSpec, ...]
    seams: tuple[Sew, ...] = ()


@dataclass(frozen=True, slots=True)
class Stitch:
    """One produced top loop. Both outputs of an increase reference the same op."""

    id: int
    part: str
    course: int
    index: int
    kind: StitchKind
    parents: tuple[int, ...]
    previous: int | None
    line: int
    column: int
    end_column: int | None = None
    repeat_path: tuple[int, ...] = ()
    post: str = "sc"
    loop: str = "both"
    color: str | None = None


@dataclass(frozen=True, slots=True)
class Course:
    index: int
    kind: CourseKind
    ids: tuple[int, ...]
    direction: int
    line: int


@dataclass(frozen=True, slots=True)
class Part:
    name: str
    mode: Mode
    courses: tuple[Course, ...]
    cinched: bool


@dataclass(frozen=True, slots=True)
class Seam:
    pairs: tuple[tuple[int, int], ...]
    line: int
    angle: int | None = None


@dataclass(frozen=True, slots=True)
class Topology:
    parts: tuple[Part, ...]
    stitches: tuple[Stitch, ...]
    seams: tuple[Seam, ...]

    def prefix(self, n: int) -> Topology:
        """Inspect the first n complete courses in creation order. Sewing comes last."""
        total = sum(len(p.courses) for p in self.parts)
        if not 0 <= n <= total:
            raise ValueError(f"expected 0 to {total} courses")
        if n == total:
            return self
        parts: list[Part] = []
        for part in self.parts:
            if n == 0:
                break
            count = len(part.courses)
            parts.append(
                part
                if n >= count
                else replace(part, courses=part.courses[:n], cinched=False)
            )
            n -= min(n, count)
        end = parts[-1].courses[-1].ids[-1] + 1 if parts else 0
        return Topology(tuple(parts), self.stitches[:end], ())


@dataclass(frozen=True, slots=True)
class Validation:
    issues: tuple[Issue, ...]
    topology: Topology | None = None

    @property
    def ok(self) -> bool:
        return not self.issues


_NAME = re.compile(r"[a-zA-Z_][a-zA-Z_0-9]*")
_TOKEN = re.compile(r"@[a-fA-F0-9]{6}|[a-zA-Z_][a-zA-Z_0-9]*|[0-9]+|\.\.|\S")


class _Line:
    """A one-token lookahead cursor. Newlines delimit statements."""

    def __init__(self, text: str, number: int):
        self.number = number
        self.end = len(text) + 1
        self.tokens = _TOKEN.finditer(text)
        self.token = next(self.tokens)

    @property
    def column(self) -> int:
        return self.token.start() + 1 if self.token else self.end

    @property
    def word(self) -> str:
        return self.token[0] if self.token else ""

    def fail(self, message: str, kind: IssueKind = "syntax") -> NoReturn:
        _fail(kind, message, self.number, self.column)

    def take(self, expected: str | None = None) -> str:
        value = self.word
        if not value or expected is not None and value != expected:
            self.fail(f"expected {expected or 'a token'}")
        self.last_end = self.token.end() + 1
        self.token = next(self.tokens, None)
        return value

    def name(self) -> str:
        if not _NAME.fullmatch(self.word):
            self.fail("expected a part name")
        return self.take()

    def count(self) -> int:
        if not self.word.isascii() or not self.word.isdigit():
            self.fail("expected a positive integer")
        digits = self.word.lstrip("0")
        if not digits:
            self.fail("counts and indices start at 1", "semantic")
        if len(digits) > 9:
            self.fail("integer exceeds nine digits", "limit")
        self.take()
        return int(digits)

    def check_end(self) -> None:
        if self.word:
            self.fail(f"unexpected token {self.word!r}")

    def color(self):
        if self.word.startswith("@"):
            if len(self.word) != 7:
                self.fail("expected @ followed by six hexadecimal digits")
            return self.take()[1:]
        return None

    def operations(self, depth: int = 0) -> tuple[StitchOp | Repeat, ...]:
        if depth > MAX_DEPTH:
            self.fail("repeat nesting too deep", "limit")
        ops: list[StitchOp | Repeat] = []
        while self.word and self.word not in (")", "=", "blo", "flo", "turn"):
            col = self.column
            if self.word == "(":
                self.take()
                body = self.operations(depth + 1)
                self.take(")")
                self.take("*")
                count = self.count()
                ops.append(Repeat(body, count, self.number, col, self.last_end))
                continue
            prefix = self.count() if self.word.isdigit() else None
            if not _NAME.fullmatch(self.word):
                self.fail("expected a stitch or a repeat group")
            try:
                inputs, _ = arity(self.word)
                if inputs == 0:
                    raise ValueError
            except ValueError:
                self.fail(f"unsupported stitch {self.word!r}", "unsupported")
            kind = self.take()
            count = prefix or 1
            if prefix is None and self.word == "*":
                self.take()
                count = self.count()
            color = self.color()
            ops.append(StitchOp(kind, count, self.number, col, self.last_end, color))
        if not ops:
            self.fail("empty stitch sequence")
        return tuple(ops)

    def course(self) -> CourseSpec:
        col = self.column
        kind = self.take()
        foundation = "sc"
        if kind in ("mr", "chain", "oval"):
            count = self.count()
            if kind == "mr" and self.word in POSTS:
                foundation = self.take()
            color = self.color()
            ops = (StitchOp(kind, count, self.number, col, self.last_end, color),)
        else:
            ops = self.operations()
        loop = self.take() if self.word in ("blo", "flo") else "both"
        turn = self.word == "turn"
        if turn:
            self.take()
        expected = None
        if self.word == "=":
            self.take()
            expected = self.count()
        return CourseSpec(kind, ops, expected, self.number, loop, foundation, turn)

    def span(self) -> Span:
        column = self.column
        name = self.name()
        self.take("[")
        course = self.count()
        self.take(",")
        first = last = self.count()
        if self.word == "..":
            self.take()
            last = self.count()
        self.take("]")
        return Span(name, course, first, last, column)


def parse(text: str) -> Program:
    """Parse text without expanding repeats or resolving cross-references."""
    parts: list[PartSpec] = []
    seams: list[Sew] = []
    courses: list[CourseSpec] = []
    header: tuple[str, Mode, int] | None = None
    for number, raw in enumerate(text.splitlines(), 1):
        source = raw.partition("#")[0].rstrip()
        if not source:
            continue
        line = _Line(source, number)
        command = line.word
        if header and command in ("part", "sew", "tie", "finish", "cinch"):
            name, mode, start = header
            parts.append(
                PartSpec(name, mode, tuple(courses), command == "cinch", start, number)
            )
            header = None
            courses = []
            if command in ("finish", "cinch"):
                line.take()
                line.check_end()
                continue
        if command == "part":
            if seams:
                line.fail("all parts must precede sewing", "semantic")
            line.take()
            name = line.name()
            if not line.word:
                line.fail("expected a part mode")
            if line.word not in ("spiral", "joined", "flat"):
                line.fail(f"unsupported part mode {line.word!r}", "unsupported")
            header = (name, line.take(), number)
        elif command in ("sew", "tie"):
            line.take()
            left = line.span()
            line.take("to")
            right = line.span()
            angle = None
            if command == "sew" and line.word == "angle":
                line.take()
                sign = line.take() if line.word in ("+", "-") else ""
                if not re.fullmatch("[0-9]{1,3}", line.word):
                    line.fail("expected integer angle in degrees")
                angle = int(sign + line.take())
            seams.append(Sew(left, right, number, command == "tie", angle))
        elif command in (
            "mr",
            "chain",
            "oval",
            "fold",
            "round",
            "row",
            "finish",
            "cinch",
        ):
            if not header:
                line.fail(
                    "expected a part declaration before this statement", "semantic"
                )
            courses.append(line.course())
        else:
            line.fail(f"unknown statement {command!r}")
        line.check_end()
    if header:
        name, mode, start = header
        parts.append(PartSpec(name, mode, tuple(courses), False, start))
    return Program(tuple(parts), tuple(seams))


def _counts(
    ops: tuple[StitchOp | Repeat, ...], allowed: tuple[str, ...], depth: int = 0
) -> tuple[int, int]:
    """Count before expansion, including for untrusted patterns with nested products."""
    consumed = produced = 0
    for op in ops:
        if type(op.count) is not int or op.count <= 0:
            _fail("semantic", "count must be a positive integer", op.line, op.column)
        if isinstance(op, Repeat):
            if depth >= MAX_DEPTH:
                _fail("limit", "repeat nesting too deep", op.line, op.column)
            if not op.body:
                _fail("syntax", "empty repeat group", op.line, op.column)
            take, make = _counts(op.body, allowed, depth + 1)
        else:
            if op.color is not None and not re.fullmatch("[a-fA-F0-9]{6}", op.color):
                _fail("syntax", "invalid yarn color", op.line, op.column)
            try:
                take, make = arity(op.kind)
            except ValueError:
                _fail(
                    "unsupported", f"unsupported stitch {op.kind!r}", op.line, op.column
                )
            if (allowed and op.kind not in allowed) or (not allowed and not take):
                _fail(
                    "unsupported", f"unsupported stitch {op.kind!r}", op.line, op.column
                )
        consumed += take * op.count
        produced += make * op.count
    return consumed, produced


def _expand(
    ops: tuple[StitchOp | Repeat, ...], path: tuple[int, ...] = ()
) -> Iterator[tuple[StitchOp, tuple[int, ...]]]:
    for op in ops:
        for occurrence in range(1, op.count + 1):
            current = (*path, occurrence)
            if isinstance(op, Repeat):
                yield from _expand(op.body, current)
            else:
                yield op, current


def _resolve(span: Span, parts: dict[str, Part], line: int) -> tuple[int, ...]:
    part = parts.get(span.part)
    if not part:
        _fail("semantic", f"unknown part {span.part!r}", line, span.column)
    if not 1 <= span.course <= len(part.courses):
        _fail("semantic", f"course out of range in {span.part}", line, span.column)
    ids = part.courses[span.course - 1].ids
    if not (1 <= span.first <= len(ids) and 1 <= span.last <= len(ids)):
        _fail("semantic", f"stitch out of range in {span.part}", line, span.column)
    step = 1 if span.last >= span.first else -1
    return tuple(ids[i - 1] for i in range(span.first, span.last + step, step))


def compile(program: Program | str, *, max_stitches: int = MAX_STITCHES) -> Topology:
    """Execute a complete pattern. IDs are dense, while course and stitch indices start at 1."""
    if isinstance(program, str):
        program = parse(program)
    if not program.parts:
        _fail("semantic", "a pattern must contain a part", 1)
    parts: dict[str, Part] = {}
    stitches: list[Stitch] = []
    for part in program.parts:
        if not _NAME.fullmatch(part.name) or part.name in parts:
            _fail(
                "semantic", f"invalid or duplicate part name {part.name!r}", part.line
            )
        if part.mode not in ("spiral", "joined", "flat"):
            _fail("unsupported", f"unsupported part mode {part.mode!r}", part.line)
        if not part.courses:
            _fail("semantic", f"empty part {part.name!r}", part.line)
        flat = part.mode == "flat"
        if flat and part.cinched:
            _fail(
                "semantic", "only round work can be cinched", part.end_line or part.line
            )
        courses: list[Course] = []
        previous = None
        for index, course in enumerate(part.courses, 1):
            if index == 1:
                required = (
                    "chain" if flat else ("oval" if course.kind == "oval" else "mr")
                )
                allowed = (required,)
            else:
                required = "row" if flat else "round"
                allowed = ()
                if (
                    course.kind == "fold"
                    and not flat
                    and index == len(part.courses)
                    and not part.cinched
                ):
                    required = "fold"
            if course.kind != required:
                _fail(
                    "semantic",
                    f"expected {required} for course {index} in {part.mode} work",
                    course.line,
                )
            if course.turn and (part.mode != "joined" or course.kind != "round"):
                _fail("semantic", "turn requires a joined round", course.line)
            if course.loop not in ("both", "blo", "flo") or (
                index == 1 and course.loop != "both"
            ):
                _fail("semantic", "invalid loop selection", course.line)
            if course.foundation not in POSTS or (
                course.kind != "mr" and course.foundation != "sc"
            ):
                _fail("semantic", "invalid foundation stitch", course.line)
            consumed, produced = _counts(course.operations, allowed)
            if course.kind == "oval" and (produced < 8 or produced % 2):
                _fail(
                    "semantic",
                    "oval needs an even perimeter of at least 8",
                    course.line,
                )
            if produced + len(stitches) > max_stitches:
                _fail("limit", f"pattern exceeds {max_stitches} stitches", course.line)
            if course.kind == "fold":
                if consumed != produced or any(
                    arity(op.kind) != (1, 1) for op, _ in _expand(course.operations)
                ):
                    _fail("semantic", "fold requires ordinary posts", course.line)
                consumed *= 2
            if not produced:
                _fail("semantic", "empty course", course.line)
            parents = courses[-1].ids if courses else ()
            if consumed != len(parents):
                _fail(
                    "semantic",
                    f"course consumes {consumed} stitches but {len(parents)} available",
                    course.line,
                )
            if course.expected is not None and produced != course.expected:
                _fail(
                    "semantic",
                    f"declared {course.expected} stitches but produced {produced}",
                    course.line,
                )
            direction = courses[-1].direction if courses else 1
            if courses and (flat or course.turn):
                parents = parents[::-1]
                direction = -direction
            start = len(stitches)
            cursor = 0
            for op, path in _expand(course.operations):
                width, outputs = arity(op.kind)
                targets = parents[cursor : cursor + width]
                if course.kind == "fold":
                    targets = (*targets, parents[-1 - cursor])
                cursor += width
                for _ in range(outputs):
                    sid = len(stitches)
                    stitches.append(
                        Stitch(
                            sid,
                            part.name,
                            index,
                            sid - start + 1,
                            op.kind,
                            targets,
                            previous,
                            op.line,
                            op.column,
                            op.end_column,
                            path,
                            course.foundation if index == 1 else post_type(op.kind),
                            course.loop,
                            op.color,
                        )
                    )
                    previous = sid
            courses.append(
                Course(
                    index,
                    course.kind,
                    tuple(range(start, len(stitches))),
                    direction,
                    course.line,
                )
            )
        parts[part.name] = Part(part.name, part.mode, tuple(courses), part.cinched)

    seen: set[tuple[int, int]] = set()
    seams: list[Seam] = []
    for sewing in program.seams:
        left = _resolve(sewing.left, parts, sewing.line)
        right = _resolve(sewing.right, parts, sewing.line)
        if sewing.internal:
            if sewing.left.part != sewing.right.part or set(left) & set(right):
                _fail(
                    "semantic", "tie requires disjoint spans on one piece", sewing.line
                )
        elif sewing.left.part == sewing.right.part:
            _fail("semantic", "sew requires two different parts", sewing.line)
        if len(left) != len(right):
            _fail("semantic", "sewn spans must have equal lengths", sewing.line)
        pairs = tuple(zip(left, right))
        for a, b in pairs:
            pair = (min(a, b), max(a, b))
            if pair in seen:
                _fail("semantic", "duplicate sewn pair", sewing.line)
            seen.add(pair)
        if sewing.angle is not None and (
            sewing.internal or type(sewing.angle) is not int or abs(sewing.angle) > 180
        ):
            _fail(
                "semantic", "sew angle must be an integer from -180 to 180", sewing.line
            )
        seams.append(Seam(pairs, sewing.line, sewing.angle))
    return Topology(tuple(parts.values()), tuple(stitches), tuple(seams))


def validate(text: str, *, max_stitches: int = MAX_STITCHES) -> Validation:
    """Return a first-error report without solving, loading materials, or rendering."""
    try:
        return Validation((), compile(text, max_stitches=max_stitches))
    except PatternError as error:
        return Validation((error.issue,))
