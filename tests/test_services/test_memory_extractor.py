"""Verification tests for RuleBasedMemoryExtractor (improvement plan G5.2).

P5's missing piece: something must propose memories from finished turns.
The anti-scope forbids a free agent, so proposals are deterministic pattern
matches on the user's own words — and every proposal stays status='proposed'
until a human confirms it in the UI:

- task phrasing ("todo", "lần sau", "ghi nhớ", …)      -> task proposal;
- scope phrasing ("phạm vi nghiên cứu", …)             -> research_scope;
- an unanswered question                                -> open_question;
- an answered question produces nothing (silence is honest);
- proposals are capped and carry turn provenance.
"""

from __future__ import annotations

from src.services.memory import ConversationTurn, RuleBasedMemoryExtractor


def _turn(seq: int, role: str, text: str) -> ConversationTurn:
    return ConversationTurn(seq=seq, role=role, text=text)


def test_task_phrasing_becomes_a_task_proposal():
    turns = [_turn(1, "user", "Lần sau nhớ giúp mình ưu tiên dataset y tế công khai.")]
    proposals = RuleBasedMemoryExtractor().extract(turns)
    assert [p.memory_type for p in proposals] == ["task"]
    assert proposals[0].scope == "project"
    assert proposals[0].content["text"].startswith("Lần sau")


def test_scope_phrasing_becomes_research_scope_proposal():
    turns = [_turn(4, "user", "Phạm vi nghiên cứu của dự án là AI trong chẩn đoán hình ảnh.")]
    proposals = RuleBasedMemoryExtractor().extract(turns)
    assert [p.memory_type for p in proposals] == ["research_scope"]


def test_unanswered_question_becomes_open_question():
    turns = [
        _turn(7, "user", "Vậy benchmark nào đang là chuẩn cho 3D segmentation?"),
        _turn(8, "assistant", ""),
    ]
    proposals = RuleBasedMemoryExtractor().extract(turns)
    assert [p.memory_type for p in proposals] == ["open_question"]


def test_answered_question_is_not_a_memory():
    turns = [
        _turn(9, "user", "Benchmark nào đang là chuẩn cho 3D segmentation?"),
        _turn(10, "assistant", "Hiện tại là TotalSegmentator theo corpus của dự án."),
    ]
    assert RuleBasedMemoryExtractor().extract(turns) == []


def test_plain_chat_produces_nothing():
    turns = [
        _turn(11, "user", "Cảm ơn bạn nhé"),
        _turn(12, "assistant", "Không có gì!"),
    ]
    assert RuleBasedMemoryExtractor().extract(turns) == []


def test_proposals_are_capped_and_carry_provenance():
    extractor = RuleBasedMemoryExtractor(max_proposals=2)
    turns = [
        _turn(1, "user", "Todo: tổng hợp lại phần method."),
        _turn(2, "user", "Ghi nhớ: reviewer muốn thêm baseline."),
        _turn(3, "user", "Next time: kiểm tra DOI trước khi trình bày."),
    ]
    proposals = extractor.extract(turns)
    assert len(proposals) == 2
    for proposal in proposals:
        assert proposal.evidence_ids and proposal.evidence_ids[0].startswith("seq:")
        assert proposal.source_message_id == proposal.evidence_ids[0]


def test_expanded_task_markers_are_recognized():
    extractor = RuleBasedMemoryExtractor()
    cases = [
        ("nhớ là mình cần thêm ablation study", "task"),
        ("cần làm phần so sánh với SOTA", "task"),
        ("tiếp theo hãy tìm thêm paper về federated learning", "task"),
        ("make sure to include the ethics section", "task"),
        ("don't forget to update the figure captions", "task"),
        ("hãy nhớ kiểm tra lại reference format", "task"),
        ("cần nhớ rằng deadline là thứ Sáu", "task"),
        ("nhớ rằng reviewer 2 không đồng ý với approach", "task"),
    ]
    for text, expected_type in cases:
        proposals = extractor.extract([_turn(1, "user", text)])
        assert proposals, f"expected proposal for {text!r}"
        assert proposals[0].memory_type == expected_type, f"{text!r} -> {proposals[0].memory_type}"
