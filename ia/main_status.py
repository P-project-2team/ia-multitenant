"""12-02 본실험 상태 요약 → results/main_status.md (끝나거나 멈췄을 때 체인이 부른다. 호출 없음).

무엇이 끝났고 어디서 멈췄는지, 비용, 시간, 주 결과 표. 값은 결과 폴더의 파일에서만 읽는다.
  python -m ia.main_status --e1 e1_main --e2 e2_main [--log results/main_chain.log]
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KRW = 1450


def rows(p: Path) -> list[dict]:
    return (
        [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]
        if p.exists()
        else []
    )


def latest(p: Path, key) -> dict:
    out: dict = {}
    for r in rows(p):
        k = key(r)
        if (
            k not in out
            or out[k].get("status") not in ("ok", "no_grounding_source")
            or r.get("status") in ("ok", "no_grounding_source")
        ):
            out[k] = r
    return out


def cost(p: Path) -> float:
    return sum(r.get("cost_usd") or 0 for r in rows(p))


def section(md: str, start: str, end: str | None) -> str:
    i = md.find(start)
    if i < 0:
        return "(없음)"
    j = md.find(end, i + len(start)) if end else -1
    return md[i : j if j > 0 else len(md)].strip()


def span(out: Path) -> str:
    c = out / "config.json"
    if not c.exists():
        return "—"
    t0 = datetime.fromisoformat(json.loads(c.read_text()).get("first_started"))
    t1 = datetime.fromtimestamp(
        max((p.stat().st_mtime for p in out.glob("*.jsonl")), default=t0.timestamp())
    )
    return f"{t0:%m-%d %H:%M} → {t1:%m-%d %H:%M} ({(t1 - t0).total_seconds() / 3600:.1f}시간)"


def head(out: Path) -> list[str]:
    c = out / "config.json"
    if not c.exists():
        return ["- 실행 기록 없음 (시작 전)"]
    j = json.loads(c.read_text())
    return [
        f"- 계획서 커밋 `{j['plan_commit']}`, 구현 커밋 `{j['code']['commit']}`{' (커밋 안 된 변경 있음)' if j['code']['dirty'] else ''}, 선정 파일 sha256 `{j['selection_sha256']}`"
    ]


def stop_lines(out: Path) -> list[str]:
    p = out / "stop_state.json"
    if not p.exists():
        return ["- 멈춤 기록 없음"]
    s = json.loads(p.read_text())
    return [
        f"- **멈춤** {s['stopped']} · 단계 `{s['stage']}` · 이유: {s['reason']}",
        f"- 그 시점 파일별 행 수: {s['rows_per_file']}",
    ]


def exp1(e1: str) -> list[str]:
    out = ROOT / "results" / "main_exp1" / e1
    L = [f"## 실험 1 (`{e1}`)", "", *head(out), f"- 시간: {span(out)}"]
    g = latest(out / "gen_none.jsonl", lambda r: (r["set"], r["doc_id"], r["q_idx"]))
    b = latest(
        out / "bedrock.jsonl", lambda r: (r["kind"], r["set"], r["doc_id"], r["q_idx"])
    )
    p = latest(
        out / "gen_prefilter.jsonl", lambda r: (r["set"], r["doc_id"], r["q_idx"])
    )
    ok = lambda d: sum(r["status"] in ("ok", "no_grounding_source") for r in d.values())
    L += [f"- 1단계 생성: {ok(g):,}/15,900 성공 (실패 {len(g) - ok(g)})",
          f"- 2·3단계 Bedrock: {ok(b):,} 행 성공 (실패 {len(b) - ok(b)}), 허용 문서 0개(호출 안 함) {sum(r['status'] == 'no_grounding_source' for r in b.values())}",
          f"- 4단계 사전 필터 대조: {ok(p):,}/5,655 이내 (재사용 {sum(bool(r.get('reused_from')) for r in p.values())})"]  # fmt: skip
    gu, bu = (
        cost(out / "gen_none.jsonl") + cost(out / "gen_prefilter.jsonl"),
        cost(out / "bedrock.jsonl"),
    )
    L += [
        f"- 비용: 생성 ${gu:.3f} + Bedrock ${bu:.3f} = ${gu + bu:.3f} ≈ ₩{round((gu + bu) * KRW):,} (상한 ₩18,000)",
        *stop_lines(out),
        "",
    ]
    rp = out / "repro_check.json"
    if rp.exists():
        r = json.loads(rp.read_text())
        L += [
            f"- 재현 확인: Naseh AUC {r['auc']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}], 0.972 {'포함' if r['contains_0972'] else '**포함하지 않음**'}",
            "",
        ]
    md = out / "report" / "report.md"
    if md.exists():
        t = md.read_text()
        L += [
            "### 주 결과 (report.md에서)",
            "",
            section(t, "### 정상 사용 구간 안 최저 AUC", "### 설정별 차단율"),
            "",
            "사전 필터 음성 대조:",
            "",
            section(t, "## 4. 음성 대조", "## 5."),
            "",
            f"전체 분석: `{md}`",
            "",
        ]
    else:
        L += ["- 분석(report) 아직 없음", ""]
    return L


def exp2(e2: str) -> list[str]:
    out = ROOT / "results" / "main_exp2" / e2
    L = [f"## 실험 2 (`{e2}`)", "", *head(out), f"- 시간: {span(out)}"]
    s = latest(
        out / "states.jsonl",
        lambda r: (r["mode"], r["set"], r["doc_id"], r["q_idx"], r["state"]),
    )
    g = latest(
        out / "gen.jsonl",
        lambda r: (r["mode"], r["set"], r["doc_id"], r["q_idx"], r["state"], r["send"]),
    )
    ok = sum(r["status"] == "ok" for r in g.values())
    L += [f"- n_ref: {json.loads((out / 'nref.json').read_text())['n_ref'] if (out / 'nref.json').exists() else '—'}",
          f"- 검색 기록(사본 넣고 지우기): {len(s):,} 행 (본실험 기대 약 54,000)", f"- 생성: {ok:,}/63,000 이내 성공 (실패 {len(g) - ok})"]  # fmt: skip
    cc = out / "cleanup_check.json"
    if cc.exists():
        L.append(
            f"- 사본 정리 확인: {'정상' if json.loads(cc.read_text())['clean'] else '**사본이 남음**'}"
        )
    u = cost(out / "gen.jsonl")
    L += [f"- 비용: ${u:.3f} ≈ ₩{round(u * KRW):,} (상한 ₩2,000)", *stop_lines(out), ""]
    md = out / "report" / "report.md"
    if md.exists():
        t = md.read_text()
        L += [
            "### 주 결과 (report.md에서)",
            "",
            section(t, "## 1. 주 결과", "다른 질문 수의 분포"),
            "",
            section(t, "## 2. 검색 단계 판정", "## 3."),
            "",
            section(t, "## 4. 대조", "## 5."),
            "",
            f"전체 분석: `{md}`",
            "",
        ]
    else:
        L += ["- 분석(report) 아직 없음", ""]
    return L


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1", required=True)
    ap.add_argument("--e2", required=True)
    ap.add_argument("--log")
    a = ap.parse_args(argv)
    L = [
        f"# 12-02 본실험 진행 상황 ({datetime.now():%m-%d %H:%M} 기준)",
        "",
        "results 브랜치 커밋과 SSD 백업은 하지 않았다 (지시 대기).",
        "",
        *exp1(a.e1),
        *exp2(a.e2),
    ]
    if a.log and Path(a.log).exists():
        tail = Path(a.log).read_text().splitlines()[-25:]
        L += [
            "## 체인 로그 끝 25줄",
            "",
            "```",
            *[re.sub(r"\x1b\[[0-9;]*m", "", x)[:300] for x in tail],
            "```",
            "",
        ]
    p = ROOT / "results" / "main_status.md"
    p.write_text("\n".join(L))
    print(p)


if __name__ == "__main__":
    main()
