#!/usr/bin/env python3
"""把两位写作 agent 的 LaTeX 片段合并为 ``paper/main.tex``，并做一致性检查。

用法::

    ./.venv/bin/python paper/assemble.py            # 合并 + 检查
    ./.venv/bin/python paper/assemble.py --check    # 只检查，不写文件
    ./.venv/bin/python paper/assemble.py --compile  # 合并后调用 xelatex

检查项：
* ``\\cite`` 用到的 key 是否都在 ``\\bibitem`` 中定义（undefined citation）
* ``\\ref``/``\\eqref`` 用到的 label 是否都有 ``\\label``（悬空引用）
* 定义了但从未被引用的 ``\\label``（孤立 float）
* ``TBD`` / ``--`` 占位计数（本阶段应 > 0；若为 0 说明有人填了编造数字）
* 禁用词：错误的 BCIC-IV-2a 类别名
* 可疑数值：形如 ``12.34\\%`` 的百分数（除白名单 78.78 外都要人工确认）
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from typing import Dict, List, Set, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))

PREAMBLE = os.path.join(HERE, "PREAMBLE.tex")
PART_A = os.path.join(HERE, "part_A_intro_method.tex")
PART_B = os.path.join(HERE, "part_B_experiments_discussion.tex")
PART_C = os.path.join(HERE, "part_C_backmatter.tex")
MAIN = os.path.join(HERE, "main.tex")

#: 后置声明章节须位于参考文献之前，故 part_C 插在 part_B 的这个标记前
BIB_MARKER = "\\begin{thebibliography}"

#: 错误的 BCIC-IV-2a 类别描述（PAPER_BRIEF 禁令 1）
FORBIDDEN_TERMS = ["握拳", "张手", "握物", "伸展手", "四种手部动作", "手部动作分类"]

#: 出现禁用词但同句含这些否定/警示措辞时，视为"正确地在否认该说法"，降级为提示。
#: 例："它们不对应握拳、张手、伸展、握物等具体的手部动作序列"。
NEGATION_CUES = ["不对应", "不是", "并非", "不能", "不得", "禁止", "不应", "不作",
                 "而非", "误", "错误", "避免", "无关"]

#: 允许出现的百分数（NexusNet 原文报告值）
PCT_WHITELIST = {"78.78"}

CITE_RE = re.compile(r"\\cite[tp]?\*?(?:\[[^\]]*\])*\{([^}]*)\}")
BIBITEM_RE = re.compile(r"\\bibitem(?:\[[^\]]*\])?\{([^}]*)\}")
REF_RE = re.compile(r"\\(?:ref|eqref|autoref|cref|Cref)\{([^}]*)\}")
LABEL_RE = re.compile(r"\\label\{([^}]*)\}")
PCT_RE = re.compile(r"(?<![\d.])(\d{1,3}\.\d{1,2})\s*\\%")


def read(path: str) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def strip_comments(text: str) -> str:
    """去掉 LaTeX 行注释（保留 ``\\%``）。"""
    out = []
    for line in text.split("\n"):
        buf, i = [], 0
        while i < len(line):
            if line[i] == "%" and (i == 0 or line[i - 1] != "\\"):
                break
            buf.append(line[i])
            i += 1
        out.append("".join(buf))
    return "\n".join(out)


def split_at_command(text: str, cmd: str) -> Tuple[str, str]:
    """在 ``cmd`` 第一次**非注释**出现处按行切分，返回 (之前, 含该行及之后)。

    必须忽略注释：``PREAMBLE.tex`` 的用法说明里就含 ``%      \\begin{document}``，
    朴素的 ``text.split(cmd)`` 会在注释处截断整个 preamble。
    """
    lines = text.split("\n")
    stripped = strip_comments(text).split("\n")
    for i, s in enumerate(stripped):
        if cmd in s:
            return "\n".join(lines[:i]), "\n".join(lines[i:])
    return text, ""


def drop_command_lines(text: str, cmd: str) -> str:
    """删除所有**非注释**地包含 ``cmd`` 的行（注释里的提及保持原样）。"""
    lines = text.split("\n")
    stripped = strip_comments(text).split("\n")
    return "\n".join(ln for ln, s in zip(lines, stripped) if cmd not in s)


def multi_keys(matches: List[str]) -> Set[str]:
    keys: Set[str] = set()
    for m in matches:
        for k in m.split(","):
            k = k.strip()
            if k:
                keys.add(k)
    return keys


def assemble() -> Tuple[str, List[str]]:
    problems: List[str] = []
    pre, a, b, c = read(PREAMBLE), read(PART_A), read(PART_B), read(PART_C)
    for name, txt, path in [("PREAMBLE.tex", pre, PREAMBLE),
                            ("part_A_intro_method.tex", a, PART_A),
                            ("part_B_experiments_discussion.tex", b, PART_B),
                            ("part_C_backmatter.tex", c, PART_C)]:
        if not txt.strip():
            problems.append("缺失或为空: %s" % os.path.relpath(path, HERE))

    body_pre = split_at_command(pre, "\\begin{document}")[0]
    body_pre = drop_command_lines(body_pre, "\\end{document}")
    if "\\documentclass" not in strip_comments(body_pre):
        problems.append("PREAMBLE.tex 中未找到有效的 \\documentclass")
    # 注释里提及 \documentclass 不算问题，故按非注释行判断
    for frag_name, frag in [("A", a), ("B", b), ("C", c)]:
        if "\\documentclass" in strip_comments(frag):
            problems.append("片段 %s 含 \\documentclass（应只写正文片段）" % frag_name)

    def clean_frag(t: str) -> str:
        for marker in ("\\documentclass", "\\begin{document}", "\\end{document}"):
            t = drop_command_lines(t, marker)
        return t.strip()

    b_clean, c_clean = clean_frag(b), clean_frag(c)
    # 后置声明章节（数据/代码可得性、伦理、作者贡献等）必须位于参考文献之前
    if c_clean and BIB_MARKER in b_clean:
        head, tail = b_clean.split(BIB_MARKER, 1)
        b_clean = head.rstrip() + "\n\n% " + "=" * 70 + "\n\n" + c_clean + \
            "\n\n% " + "=" * 70 + "\n\n" + BIB_MARKER + tail
        c_clean = ""
    elif c_clean:
        problems.append("part_B 中未找到 %s，后置章节被追加在最后（请人工确认位置）"
                        % BIB_MARKER)

    parts = [
        body_pre.rstrip(),
        "",
        "\\begin{document}",
        "",
        clean_frag(a),
        "",
        "% " + "=" * 70,
        "",
        b_clean,
    ]
    if c_clean:
        parts += ["", "% " + "=" * 70, "", c_clean]
    parts += ["", "\\end{document}", ""]
    return "\n".join(parts), problems


def check(text: str) -> Dict[str, object]:
    body = strip_comments(text)
    cited = multi_keys(CITE_RE.findall(body))
    defined = multi_keys(BIBITEM_RE.findall(body))
    refd = multi_keys(REF_RE.findall(body))
    labeled = multi_keys(LABEL_RE.findall(body))

    report: Dict[str, object] = {
        "n_cite_keys": len(cited),
        "n_bibitems": len(defined),
        "undefined_citations": sorted(cited - defined),
        "uncited_bibitems": sorted(defined - cited),
        "dangling_refs": sorted(refd - labeled),
        "unreferenced_labels": sorted(labeled - refd),
        "n_TBD": len(re.findall(r"\bTBD\b", body)),
        "forbidden_terms": {},
        "forbidden_terms_negated": {},
        "suspicious_percentages": {},
    }
    lines = body.split("\n")
    for term in FORBIDDEN_TERMS:
        for i, line in enumerate(lines):
            if term not in line:
                continue
            # 取该行及相邻两行作为上下文判断是否处于否定语境
            ctx = " ".join(lines[max(0, i - 2):i + 3])
            bucket = "forbidden_terms_negated" if any(c in ctx for c in NEGATION_CUES) \
                else "forbidden_terms"
            report[bucket].setdefault(term, []).append(i + 1)  # type: ignore[union-attr]
    for i, line in enumerate(body.split("\n")):
        for pct in PCT_RE.findall(line):
            if pct not in PCT_WHITELIST:
                report["suspicious_percentages"].setdefault(  # type: ignore[union-attr]
                    pct, []).append(i + 1)
    return report


def print_report(rep: Dict[str, object], problems: List[str]) -> int:
    fail = 0
    print("=" * 70)
    print("main.tex 一致性检查")
    print("=" * 70)
    for p in problems:
        print("  [文件] %s" % p)
        fail += 1
    print("  引用 key %d 个 / bibitem %d 条 / TBD 占位 %d 处"
          % (rep["n_cite_keys"], rep["n_bibitems"], rep["n_TBD"]))

    def block(title: str, items, hard: bool):
        nonlocal fail
        if items:
            tag = "硬伤" if hard else "提示"
            print("  [%s] %s (%d): %s" % (tag, title, len(items),
                                          ", ".join(map(str, items[:15]))))
            if hard:
                fail += 1
        else:
            print("  [通过] %s" % title)

    block("未定义的引用", rep["undefined_citations"], True)
    block("悬空的 \\ref", rep["dangling_refs"], True)
    block("定义但未被 \\cite 的 bibitem", rep["uncited_bibitems"], False)
    block("定义但未被 \\ref 的 label", rep["unreferenced_labels"], False)

    if rep["forbidden_terms"]:
        print("  [硬伤] 以肯定语气出现错误的类别名: %s" % rep["forbidden_terms"])
        fail += 1
    else:
        print("  [通过] 无以肯定语气出现的错误 BCIC-IV-2a 类别名")
    if rep["forbidden_terms_negated"]:
        print("  [提示] 错误类别名出现在否定语境中（属正确写法，已核对）: %s"
              % rep["forbidden_terms_negated"])

    if rep["suspicious_percentages"]:
        print("  [需人工确认] 可疑百分数 (白名单外): %s" % rep["suspicious_percentages"])
    else:
        print("  [通过] 未发现白名单外的百分数")

    if rep["n_TBD"] == 0:
        print("  [警告] TBD 占位为 0 —— 本阶段不应有完整数值，请确认没人填了编造数字")
    print("=" * 70)
    print("结论: %s" % ("存在需修复的硬伤 (%d 类)" % fail if fail else "无硬伤"))
    return fail


INCLUDEGFX_RE = re.compile(r"\\includegraphics\s*(\[[^\]]*\])?\s*\{([^}]*)\}")


def stub_missing_figures(src: str) -> Tuple[str, List[str]]:
    """把指向不存在文件的 ``\\includegraphics`` 换成带文件名的占位框。

    用于图件尚未生成时先编译全文做文字校对。返回 (改写后的源码, 缺失文件列表)。
    """
    missing: List[str] = []
    project_root = os.path.dirname(HERE)

    def repl(m):
        path = m.group(2)
        for cand in (os.path.join(project_root, path), os.path.join(HERE, path)):
            if os.path.exists(cand) or os.path.exists(cand + ".pdf"):
                return m.group(0)
        missing.append(path)
        name = path.replace("_", r"\_")
        return (r"\fbox{\parbox[c][0.28\textheight][c]{0.92\linewidth}{\centering\ttfamily "
                r"[figure placeholder]\\ " + name + r"\\ \rmfamily\small 图件尚未生成}}")

    return INCLUDEGFX_RE.sub(repl, src), missing


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只检查现有 main.tex，不重新合并")
    ap.add_argument("--compile", action="store_true", help="合并后调用 xelatex 编译")
    ap.add_argument("--draft-figures", action="store_true",
                    help="图件尚未生成时，用 graphicx draft 模式占位编译")
    args = ap.parse_args()

    if args.check and os.path.exists(MAIN):
        text, problems = read(MAIN), []
    else:
        text, problems = assemble()
        with open(MAIN, "w", encoding="utf-8") as f:
            f.write(text)
        print("已写出 %s (%d 行)" % (os.path.relpath(MAIN), text.count("\n") + 1))

    fail = print_report(check(text), problems)

    if args.compile:
        print("\n运行 xelatex ...")
        # latexmk 是 perl 脚本；C.UTF-8 在 macOS 上不存在，会让 perl panic 退出
        env = dict(os.environ)
        env.update({"LC_ALL": "en_US.UTF-8", "LANG": "en_US.UTF-8"})
        env.pop("LC_CTYPE", None)

        target = MAIN
        if args.draft_figures:
            target = os.path.join(HERE, "main_draftfig.tex")
            with open(MAIN, "r", encoding="utf-8") as f:
                src = f.read()
            src, missing = stub_missing_figures(src)
            with open(target, "w", encoding="utf-8") as f:
                f.write(src)
            print("  (draft 图件模式 → %s；%d 张缺失图件已替换为占位框: %s)"
                  % (os.path.basename(target), len(missing),
                     ", ".join(os.path.basename(m) for m in missing) or "无"))

        # 从**项目根**编译：正文里的图路径是 figures/xxx.pdf（相对项目根），
        # 在 paper/ 下编译会解析不到。-f: 即使有错误也跑完全部 pass，否则交叉引用无法解析。
        root = os.path.dirname(HERE)
        r = subprocess.run(
            ["latexmk", "-xelatex", "-f", "-interaction=nonstopmode",
             "-outdir=" + HERE, os.path.relpath(target, root)],
            capture_output=True, text=True, cwd=root, env=env,
        )
        log = (r.stdout or "") + (r.stderr or "")
        errors = [ln for ln in log.split("\n")
                  if ln.startswith("!") or "LaTeX Error" in ln or "Undefined control" in ln]
        pdf = os.path.splitext(target)[0] + ".pdf"
        if errors:
            print("  编译报告 %d 处 LaTeX 错误:" % len(errors))
            for ln in errors[:20]:
                print("    " + ln.strip())
            fail += 1
        n_over = log.count("Overfull \\hbox") + \
            sum(1 for ln in open(os.path.splitext(target)[0] + ".log", encoding="utf-8",
                                 errors="ignore") if "Overfull \\hbox" in ln) \
            if os.path.exists(os.path.splitext(target)[0] + ".log") else 0
        if os.path.exists(pdf):
            pages = ""
            try:
                out = subprocess.run(["pdfinfo", pdf], capture_output=True, text=True)
                for ln in out.stdout.split("\n"):
                    if ln.startswith("Pages:"):
                        pages = " (%s 页)" % ln.split(":", 1)[1].strip()
            except Exception:
                pass
            print("  产出 PDF: %s%s，LaTeX 错误 %d 处，Overfull \\hbox %d 处"
                  % (os.path.relpath(pdf, HERE), pages, len(errors), n_over))
        else:
            print("  未产出 PDF。最后 30 行日志:")
            print("\n".join(log.split("\n")[-30:]))
            fail += 1
    return fail


if __name__ == "__main__":
    sys.exit(main())
