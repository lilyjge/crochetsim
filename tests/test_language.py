from dataclasses import replace

import pytest

from crochetsim.language import (
    CourseSpec,
    PartSpec,
    PatternError,
    Program,
    StitchOp,
    compile,
    parse,
    validate,
)


def test_top_loop_accounting_and_source_mapping():
    text = """# increase at the first stitch, decrease over the next two
part top spiral
mr 4
  round inc dec sc = 4 # one course
round 4sc
cinch
"""
    topo = compile(text)
    assert topo == compile(parse(text)) == validate(text).topology
    assert topo.parts[0].cinched
    assert [s.id for s in topo.stitches] == list(range(12))
    group = topo.stitches[4:8]
    assert [s.parents for s in group] == [(0,), (0,), (1, 2), (3,)]
    assert [s.index for s in group] == [1, 2, 3, 4]
    assert [s.kind for s in group] == ["inc", "inc", "dec", "sc"]
    assert [(s.line, s.column) for s in group] == [(4, 9), (4, 9), (4, 13), (4, 17)]
    assert [s.previous for s in topo.stitches] == [None] + list(range(11))
    assert [s.parents for s in topo.stitches[8:]] == [(4,), (5,), (6,), (7,)]


def test_nested_repeats_and_working_order():
    topo = compile("part t joined\nmr 18\nround ((sc inc)*2 2sc)*3 = 24\nfinish")
    assert topo.parts[0].mode == "joined"
    assert not topo.parts[0].cinched
    assert [s.parents[0] for s in topo.stitches[18:]] == [
        i + shift for shift in (0, 6, 12) for i in (0, 1, 1, 2, 3, 3, 4, 5)
    ]


def test_nested_source_spans_and_repeat_paths():
    text = "part a spiral\n  mr 24   = 24\n round ((2sc  inc*3)*2 dec)*2 = 34  # check"
    program = parse(text)
    foundation, round_spec = program.parts[0].courses
    outer = round_spec.operations[0]
    inner, decrease = outer.body

    def source(item):
        return text.splitlines()[item.line - 1][item.column - 1 : item.end_column - 1]

    assert source(foundation.operations[0]) == "mr 24"
    assert source(outer) == "((2sc  inc*3)*2 dec)*2"
    assert source(inner) == "(2sc  inc*3)*2"
    assert source(decrease) == "dec"
    stitches = compile(program).stitches
    assert stitches[23].repeat_path == (24,)
    row = stitches[24:]
    assert source(row[0]) == "2sc"
    assert source(row[7]) == "inc*3"
    assert [s.repeat_path for s in row[:8]] == [
        (1, 1, i) for i in (1, 2, 1, 1, 2, 2, 3, 3)
    ]
    assert row[-2].repeat_path == (2, 2, 3)
    assert row[-1].repeat_path == (2, 1)


def test_turn_every_flat_row_and_preserve_chain_count():
    topo = compile("part strip flat\nchain 4 = 4\nrow sc dec inc\nrow 4sc")
    assert [c.direction for c in topo.parts[0].courses] == [1, -1, 1]
    assert [s.parents for s in topo.stitches] == [
        (),
        (),
        (),
        (),
        (3,),
        (2, 1),
        (0,),
        (0,),
        (7,),
        (6,),
        (5,),
        (4,),
    ]


def test_typed_edit_keeps_original_program():
    program = Program(
        (
            PartSpec(
                "s",
                "flat",
                (
                    CourseSpec("chain", (StitchOp("chain", 4),)),
                    CourseSpec("row", (StitchOp("sc", 4),)),
                ),
            ),
        )
    )
    part = program.parts[0]
    edit = replace(
        part, courses=part.courses[:1] + (CourseSpec("row", (StitchOp("inc", 4),)),)
    )
    assert len(compile(program).stitches) == 8
    assert compile(program).stitches[-1].end_column is None
    assert len(compile(replace(program, parts=(edit,))).stitches) == 12


PAIR = """part body spiral
mr 6
round 6sc
cinch
part ear flat
chain 3
row 3sc
finish
"""


def test_seams_and_prefixes():
    topo = compile(PAIR + "sew ear[2,1..3] to body[2,4..2]\nsew body[1,6] to ear[1,2]")
    assert topo.seams[0].pairs == ((15, 9), (16, 8), (17, 7))
    assert topo.seams[1].pairs == ((5, 13),)
    assert topo.stitches[12].previous is None
    assert topo.prefix(0).stitches == ()
    assert not topo.prefix(1).parts[0].cinched
    assert topo.prefix(2).parts[0].cinched
    assert topo.prefix(3).stitches == topo.stitches[:15]
    assert not topo.prefix(3).seams
    assert topo.prefix(4) == topo
    with pytest.raises(ValueError):
        topo.prefix(5)


@pytest.mark.parametrize(
    "sew",
    [
        "sew bad[2,1] to ear[1,2]",
        "sew ear[2,1] to ear[1,2]",
        "sew ear[3,1] to body[1,2]",
        "sew ear[2,1..4] to body[1,1..4]",
        "sew ear[1,1] to body[1,1..3]",
        "sew ear[1,1] to body[1,1]\nsew body[1,1] to ear[1,1]",
        "sew ear[2,0] to body[1,2]",
    ],
)
def test_invalid_seams(sew):
    issue = validate(PAIR + sew).issues[0]
    assert issue.kind == "semantic"
    assert issue.line >= 9


@pytest.mark.parametrize(
    "text,kind,line",
    [
        ("", "semantic", 1),
        ("mr 6", "semantic", 1),
        ("part a flat\nmr 6", "semantic", 2),
        ("part a joined\nmr 5\nrow 5sc", "semantic", 3),
        ("part a flat\nchain 6\ncinch", "semantic", 3),
        ("part a flat\nchain 6\nrow 5sc", "semantic", 3),
        ("part a spiral\nmr 6\nround 4dec", "semantic", 3),
        ("part a spiral\nmr 6\nround 6inc = 6", "semantic", 3),
        ("part a spiral\nmr 6\npart a flat\nchain 6", "semantic", 3),
        ("part a spiral\nmr 0", "semantic", 2),
        ("part a flat\nchain 1\nfinish\nrow sc", "semantic", 4),
        ("part a spiral\nmr 6\nround (sc inc*3", "syntax", 3),
        ("part a spiral\nmr 6\nround ()*5", "syntax", 3),
        ("part a spiral\nmr 6\nround 3sc*2", "syntax", 3),
        ("part a spiral\nmr 6\nround 6bobble", "unsupported", 3),
        ("part a filet", "unsupported", 1),
        ("part a spiral\nmr 6\nround ((sc)*10000)*10000", "limit", 3),
        ("part a spiral\nmr 6\nround " + "(" * 33 + "6sc" + ")*1" * 33, "limit", 3),
        ("part a spiral\nmr " + "9" * 5000, "limit", 2),
    ],
)
def test_issue_location_and_exception_parity(text, kind, line):
    report = validate(text)
    assert not report.ok and report.topology is None
    with pytest.raises(PatternError) as exc:
        compile(text)
    issue = exc.value.issue
    assert report.issues == (issue,)
    assert issue.kind == kind and issue.line == line
    assert issue.column > 0


def test_custom_expansion_budget_counts_outputs_across_parts():
    assert validate(PAIR, max_stitches=18).ok
    assert validate(PAIR, max_stitches=17).issues[0].kind == "limit"
