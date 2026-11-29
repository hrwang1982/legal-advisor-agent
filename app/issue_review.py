"""将可定位的版本重叠关联到本轮争点；独立答复只使用已通过核验的依据。"""
from __future__ import annotations

import re

# 对无法识别的法规及共同前提保持整单复核。适用范围使用法规全称，
# 避免仅凭同一词出现在司法解释标题中就判定独立。
DOMAINS = {
    "劳动合同法": ("劳动合同", "解除通知", "辞退", "解雇", "入职", "经济补偿", "不用上班", "不用来了"),
    "民法典": ("违约金", "继续履行", "交货", "民事合同"),
    "公司法": ("股东", "出资", "公司章程", "分红"),
    "消费者权益保护法": ("消费者", "假货", "商家", "退一赔三"),
    "数据安全法": ("数据安全", "数据处理", "数据出境"),
}
PRESERVE = re.compile(r"(?:保存|保留|留存|收集|留|备份).{0,10}(?:证据|材料|凭证|记录)|(?:证据|材料|凭证|记录).{0,8}(?:保存|保留|备份)")
DEPENDENCY = re.compile(r"如果|假如|假设|只有在|一旦|前提|取决于|能否作为|是否合法|是否合法取得|能否采信|保密|个人信息|商业秘密|销毁|删除")
ISSUE_TERMS = ("赔偿金", "经济补偿", "赔偿", "出资", "分红", "欺诈", "退货", "违约金", "继续履行", "损失")


def domestic(name):
    return name.removeprefix("中华人民共和国")


def version_review(query, background, overlaps, approved, candidates):
    """返回供复核及确定性展示的争点。无法证明独立时仍阻断。"""
    parts = re.split(r"[？?；;。\n]|以及|同时|(?:，|,)?另外|(?<=算)和|[，,](?=[^，,。？]{0,12}(?:怎么|如何|哪些))", query)
    queries = [part.strip(" ，,") for part in parts if part.strip(" ，,")]
    issues = []
    for question in queries:
        preservation = bool(PRESERVE.search(question))
        domains = {law for law, words in DOMAINS.items() if law in question or any(w in question for w in words)}
        if not domains:
            domains = {law for law, words in DOMAINS.items() if law in background or any(w in background for w in words)}
        # 资料留存可独立于实体金额计算；涉及收集合法性等问题时保留共同复核。
        terms = [w for w in ISSUE_TERMS if w in question]
        preserve_only = preservation and not terms
        blocked = []
        for law in overlaps:
            name = domestic(law)
            explicit = name in question or any(c.host_law == law and domestic(c.law_name) in question for c in candidates)
            if (DEPENDENCY.search(background) or explicit or name not in DOMAINS or name == "民法典" or
                    not preserve_only and (not domains or name in domains) or
                    preserve_only and name == "数据安全法"):
                blocked.append(law)
        issue = {"question": question, "blocked": blocked, "basis": []}
        if not blocked and preserve_only:
            issue["guidance"] = "先保留您已持有材料的原件、完整记录和取得时间，另存备份。"
            if "微信" in background:
                issue["guidance"] += "微信记录可用于核对通知人、原话及时间，请保留原设备和完整上下文，另行整理能印证发送人身份的材料。"
        elif not blocked:
            # 仅摘录该争点直接命中且版本、条文、地域均已核验的依据。
            for c in approved:
                if (domestic(c.law_name) in domains and any(w in c.content for w in terms)
                        and c.host_law not in overlaps and not c.note.startswith("［引致关联")):
                    issue["basis"].append([c.law_name, c.article, c.paragraph])
            if not issue["basis"]:
                issue["blocked"] = list(overlaps)
        issues.append(issue)
    return issues


def review_text(issues, overlaps, citations):
    lines = []
    for issue in issues:
        if issue["blocked"]:
            laws = "、".join(f"《{law}》" for law in issue["blocked"])
            lines.append(f"【待人工核验】{issue['question']}：请先核对{laws}的适用版本，再判断此项。")
        elif issue.get("guidance"):
            lines.append(f"【材料保存】{issue['guidance']}")
        else:
            basis = [c for c in citations if [c.law_name, c.article, c.paragraph] in issue["basis"]]
            if not basis:
                lines.append(f"【待人工核验】{issue['question']}：请重新核对此项的条文依据。")
                continue
            lines.append(f"【可独立核对的依据】{issue['question']}")
            lines.extend(f"《{c.law_name}》{c.article}{c.paragraph}：{c.content}" for c in basis)
    return "\n".join(lines + list(overlaps.values()))
