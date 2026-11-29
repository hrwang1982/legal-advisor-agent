"""按用户陈述整理当前案件。只保存脱敏摘录，日期按事件独立更新。"""
from __future__ import annotations

import re
from copy import deepcopy

from app.compliance import mask_pii
from app.facts import extract_dates_from_text, extract_region

NEW_CASE = re.compile(r"^\s*(?:换(?:一?个|一宗|一起|一件)(?:新)?(?:案子|案件)|另(?:一|有一)(?:个|起|件)(?:案子|案件)|新案件)[，,。；;：:\s]*")
DATE = re.compile(r"(?:19|20)\d{2}(?:年(?:\d{1,2}月(?:\d{1,2}[日号]?)?)?|[-/]\d{1,2}[-/]\d{1,2})")
SHORT_DATE = re.compile(r"(?<!\d)\d{1,2}月\d{1,2}[日号]?")
EVENTS = {
    "解除通知日": r"解除(?:劳动合同|合同|通知|日期)?|辞退|解雇|不用(?:来|上班)",
    "入职日": r"入职|开始用工",
    "签约日": r"签订|签约|签署",
    "履行期限": r"履行期限|交付期限|到期",
    "付款日": r"付款|支付货款",
    "事故日": r"事故|被撞",
    "购买日": r"购买|下单",
    "送达日": r"送达",
    "受伤日": r"受伤|工伤发生",
    "离职日": r"离职",
    "起诉日": r"起诉|立案",
    "到货日": r"到货|收货",
    "违约日": r"违约日|开始违约",

}
CORRECTION = re.compile(r"更正|纠正|说错|记错|改为|改成|应为|应该是|实际是|不是.+而是")
DEFAULT_EVENT = "行为发生日"


def event_in(text):
    names = [name for name, pattern in EVENTS.items() if re.search(pattern, text)]
    if len(names) == 1:
        return names[0]
    if not names:
        named = re.search(r"([\u4e00-\u9fff]{2,6})(?:日期|发生日)(?:期)?(?:是|为|在|改为|$)", text)
        if named:
            return named[1] + "日"
    return ""


def advance(previous, query, fields):
    memory = deepcopy(previous)
    turn = memory.get("turn", 0) + 1
    memory["turn"] = turn
    dates = memory.setdefault("dates", {})
    notes = []
    pending = memory.pop("pending", None)
    prior = list(memory.get("statements", []))
    updates = []
    # “不是旧日期，而是新日期”只采纳肯定的后半句。
    date_text = re.sub(r"不是[^，,。；;]*[，,]?\s*(?:而是|应该是|应为|是)", "", query)
    for clause in re.split(r"[，,。；;？！?！\n]|和(?=(?:19|20)\d{2})", date_text):
        label = event_in(clause)
        hits = list(DATE.finditer(clause))
        if hits:
            for hit in hits:
                updates.append((label, hit.group()))
        elif SHORT_DATE.search(clause):
            updates.append((label, SHORT_DATE.search(clause).group()))
    if len(updates) == 1 and not updates[0][0]:
        updates[0] = (event_in(query) or memory.get("pending_label", ""), updates[0][1])
    if pending and not updates and event_in(query):
        updates.append((event_in(query), pending))
    if not updates and pending and not fields.get("act_date"):
        memory["pending"] = pending

    clarification = ""
    focus = memory.get("focus", "")
    for label, raw in updates:
        if not label and not dates:
            label = DEFAULT_EVENT
        elif not label and len(dates) == 1 and (CORRECTION.search(query) or "日期是" in query):
            label = next(iter(dates))
        if not label or not DATE.fullmatch(raw):
            memory["pending"] = raw
            memory["pending_label"] = label
            break
        value, _, source, precision, _ = extract_dates_from_text(raw.replace("号", "日"))
        if source == "assumed_today":
            memory["pending"] = raw
            memory["pending_label"] = label
            break
        old = dates.get(label, {})
        dates[label] = dict(value=value, display=raw, source="extracted", precision=precision, turn=turn)
        if old and old["turn"] != turn and old["value"] != value:
            notes.append(f"已将{label}更新为{raw}。")
        if not focus or label == "解除通知日" and focus == "入职日":
            focus = label

    if fields.get("act_date"):
        focus = event_in(query) or focus or DEFAULT_EVENT
        raw = fields["act_date"]
        dates[focus] = dict(value=raw, display=raw, source="explicit", precision="day", turn=turn)
        memory.pop("pending", None)
    if "pending" not in memory:
        memory.pop("pending_label", None)
    if "pending" in memory:
        choices = "、".join(dates)
        raw = memory["pending"]
        if memory.get("pending_label") and not DATE.fullmatch(raw):
            clarification = f"请确认{memory['pending_label']}“{raw}”对应的完整年月日。"
        else:
            options = f"（{choices}，或另一个事件）" if choices else ""
            clarification = f"您提到的“{raw}”对应哪个事件{options}？"
    memory["focus"] = focus
    memory["region"] = fields.get("region") or extract_region(query) or memory.get("region", "")
    if fields.get("act_end_date"):
        memory["end"] = fields["act_end_date"]
    elif updates and not clarification:
        # 只有同一事件的持续期间才使用结束日。
        _, end, _, _, continuous = extract_dates_from_text(query)
        same_event = all((label or focus) == focus for label, _ in updates)
        if continuous and same_event and not CORRECTION.search(query):
            start, _, _, precision, _ = extract_dates_from_text(query)
            if focus in dates and not fields.get("act_date"):
                if len(updates) > 1:
                    dates[focus].update(value=start, display=updates[0][1], precision=precision)
            memory["end"] = end
        elif any((label or focus) == focus for label, _ in updates):
            memory.pop("end", None)

    # 保存案情原话中的事实片段。日期统一从事件表渲染，避免重放已更正的年份。
    corrections = bool(CORRECTION.search(query))
    statements = list(prior)
    for clause in re.split(r"[，,。；;？！?！\n]", query):
        clause = clause.strip()
        if not clause or re.search(r"怎么|如何|哪些|能否|是否|多少|怎么办|[吗呢]$", clause):
            continue
        if DATE.search(clause) or SHORT_DATE.search(clause):
            if not event_in(clause):
                continue
            clause = DATE.sub("", clause)
        topic = ""
        if re.search(r"证据|凭证|记录|录音|截图|原件", clause):
            topic = "材料"
        elif extract_region(clause):
            topic = "地点"
        if corrections and topic:
            prior = [entry for entry in prior if entry["topic"] != topic]
            statements = [entry for entry in statements if entry["topic"] != topic or entry["turn"] == turn]
        clause = re.sub(r"^(?:更正(?:一下)?|纠正|其实|实际是)[：:\s]*", "", clause)
        if len(clause) >= 4 and not any(entry["text"] == clause for entry in statements):
            statements.append({"text": clause[:400], "turn": turn, "topic": topic})
    memory["statements"] = statements[:1] + statements[1:][-7:]
    if turn == 1:
        memory["subject"] = DATE.sub("", query)[:400]
    background = [entry["text"] for entry in prior]
    if not background and previous.get("subject") and not corrections and not previous.get("statements"):
        background = [previous["subject"]]
    if previous or len(dates) > 1:
        background.extend(f"{label}为{item['display']}" for label, item in dates.items())
    effective = query
    if background:
        effective = "本轮问题：" + query + "\n相关案情：" + "；".join(background)
    return memory, effective, "".join(notes), clarification


def prepare_case(state, masked):
    previous = state.get("case_memory") or {}
    history = [message for message in state.get("history") or [] if message.get("role") == "user"]
    if not NEW_CASE.match(masked):
        for message in history[previous.get("history_seen", 0):]:
            text = mask_pii(str(message.get("content") or ""))[0]
            if NEW_CASE.match(text):
                previous = {}
            previous, *_ = advance(previous, NEW_CASE.sub("", text), {})
    if NEW_CASE.match(masked):
        previous = {}
    fields = state.get("turn_facts")
    if fields is None:
        fields = {key: state.get(key) for key in ("act_date", "act_end_date", "region") if not previous}
    memory, effective, notice, question = advance(previous, NEW_CASE.sub("", masked), fields)
    memory["history_seen"] = max(previous.get("history_seen", 0), len(history)) + 1
    return memory, effective, notice, question
