from sepia.eval.corpus import load_passages
from sepia.eval.qa import QAItem, parse_qa_response


def test_加载语料并过滤长度(tmp_path):
    f = tmp_path / "c.txt"
    f.write_text("短\n---\n" + "长" * 2000, encoding="utf-8")
    passages = load_passages(str(f), min_chars=100, max_chars=5000)
    assert len(passages) == 1


def test_解析问答响应():
    raw = '[{"question":"谁去了?","answer":"张三","kind":"fact"}]'
    items = parse_qa_response(raw)
    assert items == [QAItem(question="谁去了?", answer="张三", kind="fact")]


def test_解析容忍代码块包裹():
    raw = '```json\n[{"question":"q","answer":"a","kind":"gist"}]\n```'
    items = parse_qa_response(raw)
    assert len(items) == 1
