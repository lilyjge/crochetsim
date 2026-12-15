# Executing crochet programs

A program describes how to make one or more pieces and optionally sew them together. Each line is a statement. Blank lines and text after `#` are ignored. Keywords are lowercase. Part names start with an ASCII letter or underscore, followed by letters, digits, or underscores. Names are case sensitive and unique.

```text
part body spiral
mr 6
round inc*6 = 12
round (sc inc)*6 = 18
round 18sc
round (sc dec)*6 = 12
round dec*6 = 6
cinch

part ear flat
chain 4
row 4sc
row sc dec sc = 3
finish

sew ear[1,1..4] to body[3,8..5]
```

## Courses and loops

Course 1 is the foundation. Each later course must consume **all** top loops of its predecessor exactly once, in order. An increase uses its one input once and creates two new loops. A decrease takes two consecutive inputs in working order. The optional `= N` checks the number of output loops.

| Statement or operation | Inputs | Outputs | Meaning |
| --- | ---: | ---: | --- |
| `mr N` | 0 | N | Work N single crochets into one magic ring. The ring itself has no stitch ID. |
| `chain N` | 0 | N | Make N usable foundation chains. |
| `sc` | 1 | 1 | Single crochet. |
| `inc` | 1 | 2 | Work two single crochets in one loop. |
| `dec` | 2 | 1 | Single crochet two together. |

- `part name flat` starts with `chain N`, followed by `row` statements. Each row turns, starting at the previous course's last loop. Any extra chain used for turning is implicit and has no ID. A chain of eight supports a first row of eight single crochets.
- `part name spiral` starts with `mr N`, followed by `round` statements. Round boundaries are counting markers on one continuous path.
- `part name joined` uses the same count rules. Each course closes back on its first loop before beginning the next round. Joining and lifting motions are implicit. They produce no active loops. The mesh distinguishes joined rings from a continuous spiral.
- `finish` leaves the last course open, as does starting the next part or reaching the end of the program. `cinch` closes the final boundary of a spiral or joined piece. The closure has no extra stitch ID.

Use `3sc` or `sc*3` for three single crochets and `(sc inc)*3` for the six operations in three repeats. Groups can nest. For example, `((sc inc)*2 2sc)*3` consumes 18 loops and produces 24. Multipliers are positive integers. Each group needs a postfix multiplier. A repeat stays within one course. Each loop is addressed in the order it was made, even when the next row turns.

Sewing follows all part declarations. Each endpoint uses `name[course,first..last]` or `name[course,index]`. Course and stitch indices start at one. Ranges are inclusive and reversible, with no wrapping. The two lists must have equal length, on different pieces. The first stitch on the left is paired with the first on the right and so on. Repeating a pair, even in reverse, is an error. For automatic initial placement the left piece is the child and the right is its support. Sewing connects existing loops without changing their IDs or parent links.

## Python and source correspondence

```python
from dataclasses import replace
from crochetsim.language import compile, parse, validate

text = "part band flat\nchain 4\nrow sc dec inc = 4"
report = validate(text)
assert report.ok
topology = report.topology
assert topology.stitches[5].parents == (2, 1)
assert topology.parts[0].courses[1].ids == (4, 5, 6, 7)
assert len(topology.prefix(1).stitches) == 4

# Duplicate the last row as a complete operation sequence.
program = parse(text)
band = program.parts[0]
longer = replace(band, courses=band.courses + (band.courses[-1],))
edited = compile(replace(program, parts=(longer,)))
assert len(edited.stitches) == 12
```

`parse` constructs immutable `Program`, `PartSpec`, `CourseSpec`, `StitchOp`, `Repeat`, `Sew` and `Span` values. For typed edits, a foundation uses one `StitchOp("mr", N)` or `StitchOp("chain", N)` inside its matching course. Source locations follow the operations that were copied. Reparse edited text to get new line numbers.

`compile` accepts source text or a parsed program. The result has ordered parts, a dense zero-based tuple of stitches, and resolved seam pairs. A stitch's `previous` is the previous produced loop in that part, including across courses. Its `parents` are the input loops. Both outputs of each increase share a source location, kind, and parent. Repeats reuse their source line and column. Use `id` to distinguish occurrences in one compilation and `part`, `course`, `index` to locate each in the pattern. Edits that change counts can renumber downstream IDs.

Parsed operations and their stitches carry a one-based, exclusive `end_column`. Recover a stitch's exact source with `text.splitlines()[s.line - 1][s.column - 1 : s.end_column - 1]`. Manually constructed operations default to `end_column=None`. A stitch's `repeat_path` gives the one-based occurrence of each enclosing group, outermost first, followed by the occurrence of the operation itself. In `(sc inc*3)*2`, both loops from the last increase share `(2, 3)`.

`topology.prefix(n)` returns the first n complete courses in program order, retaining IDs. A partially included part loses its cinch. Sewing appears only once all courses are present. This inspects already compiled topology and does not mutate the original or advance a physical simulation.

## Diagnostics and limits

`validate(text)` returns a report with `ok`, `issues`, and the topology on success. `parse` and `compile` raise `PatternError` on failure. Its `issue` contains one-based line and column, a message, and a kind. Validation stops at the first detected failure. Course accounting errors point to the course line.

| Kind | Example |
| --- | --- |
| `syntax` | Missing parenthesis or incomplete count |
| `semantic` | Unconsumed loops, an invalid seam, or a count assertion that disagrees |
| `unsupported` | A stitch or construction mode outside this language |
| `limit` | Excessive nesting, integer length, or expanded output size |

Repeats are counted before expansion. The default limit is 200,000 output stitches across all pieces. Set `max_stitches` on `validate` or `compile` to change it. Nesting is limited to 32 groups and integers to nine significant digits. No expressions or external code are evaluated.

Executable validity covers the construction rules above. A valid prefix can have no surface yet, for example a foundation chain alone. The shell can also reject short rings or incompatible dimensions. Geometry, solver convergence, and real-world feasibility require separate checks. This language omits short rows, explicit turning chains, arbitrary attachment jumps, and loop-only or taller stitches.
