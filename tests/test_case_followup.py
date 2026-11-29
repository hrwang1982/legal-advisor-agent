"""问答案件上下文和版本冲突的争点分流回归。"""
from unittest.mock import patch

import pytest

from app.config import settings
from app.graph import route_after_extract_facts
from app.models import Citation
from app.nodes import decompose, extract_facts_node, rewrite, rules_node, synthesize


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(settings, "mock", True)


def turn(state, text, **fields):
    state.update(query=text, turn_facts=fields)
    state.update(extract_facts_node(state))
    return state["fact_summary"]


def test_correction_and_separate_events():
    state = {}
    turn(state, "公司在2024年6月1日通知我解除劳动合同。")
    turn(state, "我是2020年3月1日入职的。")
    assert state["act_date"] == "2024-06-01"
    turn(state, "更正，解除通知日是2025年6月1日。")
    dates = state["case_memory"]["dates"]
    assert dates["入职日"]["value"] == "2020-03-01"
    assert dates["解除通知日"]["turn"] == 3
    assert state["act_date"] == "2025-06-01"
    assert "更新" in state["case_notice"]
    state.update(decompose(state))
    assert "2024" not in str(rewrite(state))
    turn(state, "日期是2023年6月1日")
    assert route_after_extract_facts(state) == "synthesize"
    assert "哪个事件" in synthesize(state)["final_output"].answer
    turn(state, "是入职日")
    assert state["case_memory"]["dates"]["入职日"]["value"] == "2023-06-01"
    assert state["act_date"] == "2025-06-01"
    assert not state["date_question"]


def test_history_context_and_switch():
    state = {"history": [
        {"role": "user", "content": "公司口头通知我明天不用来了，我只有微信聊天记录，电话13812345678。"},
        {"role": "assistant", "content": "公司已经承认违法解除。"},
    ]}
    turn(state, "那我还要留哪些证据？")
    state.update(decompose(state))
    queries = rewrite(state)["rewritten_queries"]
    assert any("哪些证据" in q and "微信" in q and "不用来了" in q for q in queries)
    assert "13812345678" not in str(queries) and "已经承认" not in str(queries)
    assert state["fact_summary"]["act_date_source"] == "assumed_today"
    turn(state, "换个案子，我买到假货能退货吗？")
    assert "微信" not in state["case_query"]
    assert "不用来了" not in str(state["case_memory"])


def test_assumed_date_does_not_become_explicit():
    state = {}
    turn(state, "劳动合同被解除")
    state["act_date"] = state["fact_summary"]["act_date"]  # 规则节点的输出
    summary = turn(state, "我还要留证据吗？")
    assert summary["act_date_source"] == "assumed_today"
    assert not state["case_memory"]["dates"]
    turn(state, "解除日期是2024年3月")
    assert state["fact_summary"]["date_granularity"] == "month"


def run_conflict(question, overlap):
    labor = Citation(law_name="中华人民共和国劳动合同法", article="第87条", hierarchy="法律",
                     content="本条规定违法解除的赔偿金。", effective_date="2013-07-01", category="劳动")
    company = Citation(law_name="中华人民共和国公司法", article="第1条", hierarchy="法律",
                       content="公司股东的出资。", effective_date="2013-07-01", category="公司")
    laws = {c.law_name: [{"version": "甲版", "effective_from": "2013-07-01"}] for c in (labor, company)}
    laws[overlap].append({"version": "乙版", "effective_from": "2020-01-01"})
    state = {}
    turn(state, question, act_date="2025-05-01")
    state["ranked"] = [labor, company]
    with patch("app.nodes.build_version_timelines", return_value=laws), patch("app.nodes.audit_store.record_rule_gap"):
        state.update(rules_node(state))
    with patch("app.nodes.generate_answer", side_effect=AssertionError("冲突时不可调用模型")):
        answer = synthesize(state)["final_output"].answer
    assert "甲版" in answer and "乙版" in answer and "2025-05-01" in answer
    return state, answer


def test_only_peripheral_law_conflicts():
    state, answer = run_conflict("被公司辞退的赔偿金怎么算？", "中华人民共和国公司法")
    assert not state["rule_plan"]["version_issues"][0]["blocked"]
    assert "第87条" in answer and "【待人工核验】" not in answer


def test_only_affected_issue_is_held():
    state, answer = run_conflict("被辞退的赔偿金怎么算？现有微信记录怎么保存？", "中华人民共和国劳动合同法")
    assert "【待人工核验】" in answer and "【材料保存】" in answer
    assert "原设备" in answer and "第87条：" not in answer
    assert state["rule_plan"]["review"] == "immediate"


def test_shared_dependency_holds_all():
    state, answer = run_conflict("如果解除通知有效，赔偿金怎么算？如果此前提成立，证据怎么保存？", "中华人民共和国劳动合同法")
    assert all(i["blocked"] for i in state["rule_plan"]["version_issues"])
    assert "【材料保存】" not in answer


def test_evidence_question_equivalent_to_single_turn():
    one = {}
    facts = "公司口头通知我明天不用来了，我只有微信聊天记录。"
    followup = "我还要留哪些证据？"
    turn(one, facts + followup)
    multi = {}
    turn(multi, facts)
    turn(multi, followup)
    for state in (one, multi):
        state.update(decompose(state))
        query_text = str(rewrite(state)["rewritten_queries"])
        assert all(term in query_text for term in ("微信", "口头通知", "证据"))
        state.update(ranked=[Citation(law_name="测试法规", article="第1条", content="测试条文")])
        answer = synthesize(state)["final_output"].answer
        assert "通知的发送人" in answer and "原设备" in answer


def test_ambiguous_short_date_then_two_clarifications():
    state = {}
    turn(state, "解除通知日是2024年6月1日")
    turn(state, "我是2020年3月1日入职的")
    turn(state, "日期是6月2日")
    assert "哪个事件" in state["date_question"]
    turn(state, "是解除通知日")
    assert "完整年月日" in state["date_question"]
    turn(state, "2025年6月2日")
    assert state["act_date"] == "2025-06-02" and not state["date_question"]


def test_non_date_correction_keeps_other_facts():
    state = {}
    turn(state, "公司辞退了我，我有微信聊天记录。")
    turn(state, "更正，我手上只有录音。")
    turn(state, "那我还要留哪些证据？")
    assert "录音" in state["case_query"] and "微信" not in state["case_query"]
    assert "辞退" in state["case_query"]
