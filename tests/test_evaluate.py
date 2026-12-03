from src.evaluate import Example, evaluate, format_report, load_examples, node_files


class FakeNode:
    def __init__(self, file_name):
        self.metadata = {"file_name": file_name}


class FakeScoredNode:
    def __init__(self, file_name):
        self.node = FakeNode(file_name)


def test_node_files_reads_wrapped_and_unwrapped_nodes():
    assert node_files(FakeNode("a.md")) == {"a.md"}
    assert node_files(FakeScoredNode("a.md")) == {"a.md"}
    assert node_files(FakeNode("/tmp/docs/a.md")) == {"a.md"}


def test_evaluate_rewards_early_hits_and_misses():
    examples = [
        Example(question="hit first", relevant_files=frozenset({"a.md"})),
        Example(question="hit second", relevant_files=frozenset({"b.md"})),
        Example(question="miss", relevant_files=frozenset({"c.md"})),
    ]
    results = {
        "hit first": [FakeNode("a.md"), FakeNode("x.md")],
        "hit second": [FakeNode("x.md"), FakeNode("b.md")],
        "miss": [FakeNode("x.md"), FakeNode("y.md")],
    }

    report = evaluate(examples, lambda question: results[question], k=2)

    assert [row.first_hit_rank for row in report.rows] == [1, 2, None]
    assert report.hit_rate == 2 / 3
    assert report.recall == 2 / 3
    assert report.mrr == (1 + 0.5 + 0) / 3
    assert "hit@2=0.667" in format_report(report)


def test_evaluate_recall_counts_distinct_files():
    example = Example(
        question="two sources",
        relevant_files=frozenset({"a.md", "b.md"}),
    )

    report = evaluate(
        [example],
        lambda _: [FakeNode("a.md"), FakeNode("a.md"), FakeNode("b.md")],
        k=5,
    )

    assert report.rows[0].recall == 1.0
    assert report.rows[0].first_hit_rank == 1


def test_evaluate_respects_cutoff():
    example = Example(question="late hit", relevant_files=frozenset({"b.md"}))
    report = evaluate([example], lambda _: [FakeNode("a.md"), FakeNode("b.md")], k=1)
    assert report.rows[0].hit is False


def test_load_examples_accepts_aliases_and_normalizes_paths(tmp_path):
    path = tmp_path / "questions.jsonl"
    path.write_text(
        '{"question": "q1", "relevant_files": ["docs/a.md"]}\n'
        '{"question": "q2", "relevant_sources": ["b.md"]}\n',
        encoding="utf-8",
    )

    examples = load_examples(path)

    assert [example.question for example in examples] == ["q1", "q2"]
    assert examples[0].relevant_files == frozenset({"a.md"})


def test_load_examples_rejects_missing_labels(tmp_path):
    path = tmp_path / "questions.jsonl"
    path.write_text('{"question": "q"}\n', encoding="utf-8")

    try:
        load_examples(path)
    except ValueError as exc:
        assert "relevant_files" in str(exc)
    else:
        raise AssertionError("expected ValueError")
