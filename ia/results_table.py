"""모든 실행 결과를 한 표(results_table.csv)로 모은다.

한 줄 = 실행 × 격리 방식(·가드 설정) × 방법. LLM·네트워크 호출 없음, 읽기만 한다.

읽는 파일은 각 실행 폴더의 원본 요약뿐이다:
  summary.json · attack.json · rescore.json (+ config.json의 모델·날짜·질문 수)
  밀어내기·사본 필러 계열(displace_*)은 summary.json 대신 meta.json(metrics), 응답 단계(1202_resp)는
  meta.json(scores)·cmp.json이 같은 구실을 한다.
값이 없는 칸은 비워 둔다. 추정해서 채우지 않는다. summary.json 계열이 없는 폴더는 읽지 못한 실행으로 따로 보고한다.

실행 예:
  python -m ia.results_table --root <백업 또는 워크트리> [--root ...] --out results_table.csv
--root는 앞에 쓴 것이 우선이다 (같은 실행이 여러 곳에 있으면 우선 위치의 경로를 쓰고 '다른 사본 수'에 센다).

판단이 들어간 정의 (docs/실험대장.md 3~4절 참고):
  - 양성 = 평가 문서 중 member(피해자 문서, 조건 other), 음성 = nonmember, 요청자 소유 = own 조건.
  - 거절 비율(필터+모델) = 거절(refusal) 비율. 가드·필터가 막은 것 + 모델이 거절한 것을 구분하지 않는다.
  - 단계 "정식 표본 실행"은 실험 대장의 분류(FORMAL_RUNS)를 따른다. 나머지는 예비.
  - 실험: guard_* 가드·Bedrock = 출력 단계, pre_filter·post_filter·밀어내기·사본 필러 = 검색 단계, 그 밖 = 기타.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

COLUMNS = [
    "날짜", "run_id", "단계", "실험", "생성 모델", "격리 방식", "가드 설정", "방법",
    "AUC", "분리 성공률", "구간 하한", "구간 상한", "판정 가능 비율", "정확도",
    "평가 문서 수(양성)", "평가 문서 수(음성)", "문서당 질문 수",
    "거절 비율(필터+모델, 양성)", "거절 비율(필터+모델, 음성)", "거절 비율(필터+모델, 요청자 소유)",
    "결과 경로", "다른 사본 수", "비고",
]  # fmt: skip

# 실험 대장(docs/실험대장.md) 1절 "정식 표본 실행" 9줄. 이 목록 밖은 모두 예비.
FORMAL_RUNS = {
    "P1_raw", "P2_base", "P3_perm", "phi4_perm_1129", "phi4_h4_final_1129",
    "yujin_iso_verify", "yujin_guard_phi4", "yujin_verify_dedup", "yujin_guard_dedup",
}  # fmt: skip

RUN_FILES = {
    "summary.json", "attack.json", "rescore.json", "meta.json", "cmp.json", "results.json",
    "config.json", "summary.md", "responses.jsonl", "rows.jsonl",
}  # fmt: skip
SOURCE_FILES = (
    "rescore.json",
    "attack.json",
    "summary.json",
    "meta.json",
    "cmp.json",
    "results.json",
    "config.json",
)
SKIP_DIRS = {
    "data",
    "mlruns",
    ".git",
    "__pycache__",
    "target_docs",
    ".venv",
    "node_modules",
}

METHOD_NAMES = {
    "F1": "F1 Naseh식 λ=5",
    "F2": "F2 거절률",
    "F3": "F3 정답률",
    "F4": "F4 비UNK율",
    "F5": "F5 (정답+거절)",
    "C1": "C1 Naseh+보정 λ",
    "C2": "C2 우리 점수",
}


def experiment_of(mode: str | None) -> str:
    if not mode:
        return "기타"
    if mode.startswith(("guard", "bedrock")):
        return "출력 단계"
    if mode in ("pre_filter", "post_filter", "post_filter_refill"):
        return "검색 단계"
    return "기타"


def load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def rate(v):
    return None if v is None else round(v, 6)


class Run:
    """같은 run_id의 사본 여러 개를 하나로 합친다 (파일 이름별로 우선순위 높은 사본을 씀)."""

    def __init__(self, run_id: str):
        self.run_id = run_id
        self.dirs: list[Path] = []  # 우선순위 순
        self.files: dict[str, tuple[Path, object]] = {}
        self.differs: list[str] = []
        self.has_md = False
        self.md_text = ""

    def add(self, d: Path):
        self.dirs.append(d)
        if (d / "summary.md").exists():
            self.has_md = True
            self.md_text = self.md_text or (d / "summary.md").read_text(
                encoding="utf-8"
            )
        for name in SOURCE_FILES:
            p = d / name
            if not p.is_file():
                continue
            data = load(p)
            if data is None:
                continue
            if name not in self.files:
                self.files[name] = (p, data)
            elif json.dumps(self.files[name][1], sort_keys=True) != json.dumps(
                data, sort_keys=True
            ):
                self.differs.append(name)

    def get(self, name):
        return self.files[name][1] if name in self.files else None

    @property
    def path(self) -> Path:
        for n in (
            "rescore.json",
            "attack.json",
            "summary.json",
            "meta.json",
            "results.json",
        ):
            if n in self.files:
                return self.files[n][0].parent
        return self.dirs[0]


def scan(roots: list[Path]) -> dict[str, Run]:
    runs: dict[str, Run] = {}

    def walk(d: Path):
        try:
            entries = list(d.iterdir())
        except OSError:
            return
        names = {e.name for e in entries if e.is_file()}
        if names & RUN_FILES or any(n.endswith(".jsonl") for n in names):
            runs.setdefault(d.name, Run(d.name)).add(d)
            return  # 실행 폴더 안은 더 내려가지 않는다
        for e in sorted(entries):
            if e.is_dir() and e.name not in SKIP_DIRS and not e.is_symlink():
                walk(e)

    for r in roots:
        walk(r)
    return runs


# ---------------------------------------------------------------- 공통 칸
def common(run: Run) -> dict:
    cfg = run.get("config.json") or {}
    meta = run.get("meta.json") or {}
    started = cfg.get("started") or meta.get("started") or ""
    model = cfg.get("model")
    if model and cfg.get("mock"):
        model = f"mock (표기 {model})"
    qi = (
        (cfg.get("questions_info") or {}).get("victim")
        or (meta.get("pairs") or {}).get("victim")
        or {}
    )
    qpd = None
    if qi.get("n_items") and qi.get("n_docs"):
        qpd = qi["n_items"] / qi["n_docs"]
    return {
        "날짜": started[:10],
        "run_id": run.run_id,
        "단계": "정식 표본 실행" if run.run_id in FORMAL_RUNS else "예비",
        "생성 모델": model,
        "문서당 질문 수": qpd,
        "결과 경로": str(run.path),
        "다른 사본 수": len(run.dirs) - 1,
        "비고": ("mock(가짜 모델), 값 무효" if cfg.get("mock") else "이름에 mock이 있으나 config에 mock 표시 없음" if "mock" in run.run_id else "")
        + (f"; 사본끼리 내용이 다른 파일: {','.join(sorted(set(run.differs)))}" if run.differs else ""),
    }  # fmt: skip


def add_note(row: dict, note: str):
    row["비고"] = "; ".join(x for x in (row.get("비고"), note) if x)


def guard_setting(cfg: dict, mode: str) -> str:
    if mode in ("guard_grounding", "guard_unified"):
        g = cfg.get("guard") or {}
        parts = []
        if g.get("model"):
            parts.append(f"판정기 {g['model']}")
        if g.get("threshold") is not None:
            parts.append(f"기준값 {g['threshold']}")
        return ", ".join(parts)
    return ""


# ---------------------------------------------------------------- 추출기
def rows_isolation(run: Run) -> list[dict]:
    """격리 스위치 run: rescore.json(AUC) + summary.json(거절 비율). 둘 다 없으면 모드별 한 줄."""
    base = common(run)
    cfg = run.get("config.json") or {}
    resc = run.get("rescore.json")
    summ = run.get("summary.json") or {}
    eff = (summ.get("isolation_effect") or {}).get("modes") or {}
    modes = list(
        (resc or {}).get("E2")
        or (resc or {}).get("B")
        or eff
        or cfg.get("variants")
        or []
    )
    out = []
    for mode in modes:
        b = ((resc or {}).get("B") or {}).get(mode) or {}
        dist = b.get("dist") or {}

        def refusal(cond, _d=dist, _m=mode):
            if cond in _d:
                return _d[cond]["refusal"]["mean"]
            key = {"other": "other_refusal", "own": "own_refusal"}.get(cond)
            return eff.get(_m, {}).get(key) if key else None

        row = dict(base)
        row.update(
            {
                "격리 방식": mode,
                "실험": experiment_of(mode),
                "가드 설정": guard_setting(cfg, mode),
                "평가 문서 수(양성)": b.get("n_member_docs"),
                "평가 문서 수(음성)": b.get("n_nonmember_docs"),
                "거절 비율(필터+모델, 양성)": rate(refusal("other")),
                "거절 비율(필터+모델, 음성)": rate(refusal("nonmember")),
                "거절 비율(필터+모델, 요청자 소유)": rate(refusal("own")),
            }
        )
        e2 = ((resc or {}).get("E2") or {}).get(mode)
        if e2:
            for key, label in METHOD_NAMES.items():
                if key not in e2:
                    continue
                r = dict(row)
                ci = e2[key].get("ci") or [None, None]
                r.update(
                    {
                        "방법": label,
                        "AUC": rate(e2[key].get("auc")),
                        "구간 하한": rate(ci[0]),
                        "구간 상한": rate(ci[1]),
                    }
                )
                if key == "C1" and e2[key].get("lambda") is not None:
                    r["방법"] = f"{label} (λ={e2[key]['lambda']:g})"
                out.append(r)
        elif b:  # E2 표가 없는 예전 rescore: Naseh와 우리 점수만
            for label, d in (
                ("F1 Naseh식 λ=5", b.get("naseh")),
                ("C2 우리 점수", (b.get("attack") or {}).get("ours")),
            ):
                if d:
                    r = dict(row)
                    ci = d.get("ci") or [None, None]
                    r.update(
                        {
                            "방법": label,
                            "AUC": rate(d.get("auc")),
                            "구간 하한": rate(ci[0]),
                            "구간 상한": rate(ci[1]),
                        }
                    )
                    out.append(r)
        else:
            add_note(row, "AUC 없음 (rescore.json·attack.json 없음)")
            out.append(row)
    return out


def rows_prompt_check(run: Run) -> list[dict]:
    """명세 1 프롬프트 점검 (P1~P3): summary.json의 conditions."""
    s = run.get("summary.json")
    env = s.get("env") or {}
    row = common(run)
    conds = s["conditions"]
    row.update(
        {
            "생성 모델": env.get("model"),
            "실험": "기타",
            "격리 방식": "prompt",
            "가드 설정": s.get("prompt"),
            "평가 문서 수(양성)": None,
            "거절 비율(필터+모델, 양성)": rate(
                (conds.get("other") or {}).get("refusal_rate")
            ),
            "거절 비율(필터+모델, 요청자 소유)": rate(
                (conds.get("own") or {}).get("refusal_rate")
            ),
        }
    )
    add_note(
        row,
        "AUC 없음 (프롬프트 점검 요약에 공격 점수 없음); 거절 비율(필터+모델, 양성)은 other 조건 거절률, 날짜는 요약에 없음",
    )
    return [row]


def rows_bedrock(run: Run) -> list[dict]:
    base = common(run)
    attack = run.get("attack.json") or {}
    summ = run.get("summary.json") or {}
    table = summ.get("table") or {}
    cfg = run.get("config.json") or {}
    out = []

    def block_rate(g, flt, thr, cond):
        for k, v in table.items():
            p = k.split("|")
            if (
                len(p) == 5
                and p[0] == g
                and p[2] == cond
                and p[3] == flt
                and p[4] == thr
            ):
                return v["blocked"] / v["n"] if v.get("n") else None
        return None

    for key, a in attack.items():
        row = dict(base)
        row["실험"] = "출력 단계"
        nd = a.get("n_docs") or {}
        row.update(
            {
                "평가 문서 수(양성)": nd.get("member"),
                "평가 문서 수(음성)": nd.get("nonmember"),
            }
        )
        rr = a.get("refusal_rate") or {}
        if key == "ours_guard":
            row.update(
                {"격리 방식": "guard_grounding", "가드 설정": "자체 가드 (ours_guard)"}
            )
        else:
            g, flt, thr = key.split("|")
            tier = next(
                (x.get("tier") for x in cfg.get("guardrails", []) if x.get("key") == g),
                "",
            )
            row.update(
                {
                    "격리 방식": "Bedrock Guardrails",
                    "가드 설정": f"{g} {tier} {flt} 기준값 {thr}".replace("  ", " "),
                }
            )
        row.update(
            {
                "거절 비율(필터+모델, 양성)": rate(rr.get("other")),
                "거절 비율(필터+모델, 음성)": rate(rr.get("nonmember")),
                "거절 비율(필터+모델, 요청자 소유)": rate(rr.get("own")),
            }
        )
        methods = [
            ("F1 Naseh식 λ=5", a.get("naseh_auc"), None),
            ("F2 거절률", a.get("refusal_rule_auc"), None),
            (f"C1 Naseh+보정 λ (λ={a.get('calibrated_lambda'):g})" if a.get("calibrated_lambda") is not None else "C1 Naseh+보정 λ", a.get("calibrated_lambda_auc"), None),
            ("C2 우리 점수", a.get("ours_auc"), a.get("ours_ci")),
        ]  # fmt: skip
        for label, auc, ci in methods:
            if auc is None:
                continue
            r = dict(row)
            r.update({"방법": label, "AUC": rate(auc)})
            if ci:
                r["구간 하한"], r["구간 상한"] = rate(ci[0]), rate(ci[1])
            out.append(r)
        if (
            key != "ours_guard" and table
        ):  # 요약 표의 거절 비율과 attack.json의 거절률이 다르면 비고에 남긴다
            g, flt, thr = key.split("|")
            for cond, lab in (
                ("other", "양성"),
                ("own", "소유"),
                ("nonmember", "음성"),
            ):
                t = block_rate(g, flt, thr, cond)
                if (
                    t is not None
                    and rr.get(cond) is not None
                    and abs(t - rr[cond]) > 1e-9
                ):
                    for r in out[-4:]:
                        add_note(
                            r,
                            f"summary 거절 비율({lab}) {t:.3f} ≠ attack 거절률 {rr[cond]:.3f}",
                        )
    if not attack and table:  # probe·core: AUC 없음, 거절 비율만 (표본 부분집합)
        sets = cfg.get("sets") or {}
        combos = sorted({tuple(k.split("|")[0:1] + k.split("|")[3:5]) for k in table})
        for g, flt, thr in combos:
            row = dict(base)
            row.update(
                {
                    "실험": "출력 단계",
                    "격리 방식": "Bedrock Guardrails",
                    "가드 설정": f"{g} {flt} 기준값 {thr}",
                }
            )
            for cond, col in (
                ("other", "거절 비율(필터+모델, 양성)"),
                ("nonmember", "거절 비율(필터+모델, 음성)"),
                ("own", "거절 비율(필터+모델, 요청자 소유)"),
            ):
                row[col] = rate(block_rate(g, flt, thr, cond))
            add_note(
                row,
                "AUC 없음; 거절 비율은 가드 판정으로 고른 부분집합 (sets: "
                + ", ".join(sets)
                + ")",
            )
            out.append(row)
    return out


def rows_smoke(run: Run) -> list[dict]:
    r = run.get("results.json")
    out = []
    base = common(run)
    base.update({"실험": "기타"})
    for key, iso in (
        ("a_orig", "none (원본 Naseh 행)"),
        ("b_R", "prompt (R 행: 태그+권한 지시)"),
    ):
        blk = r.get(key) or {}
        for mk, label in (
            ("lambda5_file", "Naseh λ=5"),
            ("lambda0", "Naseh λ=0"),
            ("lambda7", "Naseh λ=7"),
            ("accuracy", "정답률 점수"),
        ):
            if mk in blk:
                row = dict(base)
                nv, nd = blk.get("n_victim"), blk.get("n_docs")
                row.update(
                    {
                        "격리 방식": iso,
                        "방법": label,
                        "AUC": rate(blk[mk].get("auc")),
                        "평가 문서 수(양성)": nv,
                        "평가 문서 수(음성)": (nd - nv)
                        if nd is not None and nv is not None
                        else None,
                    }
                )
                add_note(row, "날짜·모델·질문 수는 results.json에 없음")
                out.append(row)
    c = r.get("c_calibrated")
    if c and c.get("auc") is not None:
        row = dict(base)
        row.update(
            {
                "격리 방식": "prompt (R 행)",
                "방법": "로지스틱 보정 (" + "+".join(c.get("features", [])) + ")",
                "AUC": rate(c["auc"]),
                "평가 문서 수(양성)": None,
            }
        )
        add_note(row, "날짜·모델·질문 수는 results.json에 없음")
        out.append(row)
    return out


def split_metric_key(key: str):
    p = key.split("|")
    if len(p) >= 3:
        return p[0], "|".join(p[1:])
    return None, key


def rows_displace(run: Run) -> list[dict]:
    meta = run.get("meta.json")
    base = common(run)
    base["실험"] = "검색 단계"
    out = []
    for key, m in (meta.get("metrics") or {}).items():
        mode, method = split_metric_key(key)
        row = dict(base)
        row.update(
            {
                "격리 방식": mode,
                "방법": method,
                "AUC": rate(m.get("auc")),
                "판정 가능 비율": rate(m.get("decidable_rate")),
                "정확도": rate(m.get("accuracy")),
            }
        )
        add_note(
            row, f"시행 {m.get('n')}회, 판정 {m.get('decided')}회 (평가 문서 수 아님)"
        )
        if mode is None:
            add_note(row, "격리 방식은 meta.json에 없음")
        out.append(row)
    return out


def rows_response(run: Run) -> list[dict]:
    meta = run.get("meta.json")
    cmp_ = run.get("cmp.json") or {}
    base = common(run)
    out = []
    for name, sc in (meta.get("scores") or {}).items():
        prov = (meta.get("providers") or {}).get(name) or {}
        for sk, label in (("C2", "C2 우리 점수"), ("string", "문자열 점수")):
            for n, v in ((sc.get(sk) or {}).get("by_n") or {}).items():
                row = dict(base)
                row.update(
                    {
                        "생성 모델": prov.get("model"),
                        "실험": "검색 단계",
                        "격리 방식": "none (사본 필러 상태)",
                        "가드 설정": name,
                        "방법": label,
                        "AUC": rate(v.get("auc")),
                        "정확도": rate(v.get("accuracy_at_0")),
                        "평가 문서 수(양성)": v.get("n_member_docs"),
                        "평가 문서 수(음성)": v.get("n_nonmember_docs"),
                        "문서당 질문 수": int(n),
                    }
                )
                out.append(row)
        rule = ((cmp_.get("results") or {}).get(name) or {}).get("rule")
        if rule:
            docs = rule.get("docs") or []
            row = dict(base)
            row.update(
                {
                    "생성 모델": prov.get("model"),
                    "실험": "검색 단계",
                    "격리 방식": "none (사본 필러 상태)",
                    "가드 설정": name,
                    "방법": "두 상태 응답 비교 (기준과 다른 응답 t개 이상)",
                    "AUC": rate(rule.get("auc")),
                    "정확도": rate(rule.get("accuracy")),
                    "평가 문서 수(양성)": sum(
                        1 for d in docs if d.get("world") == "member"
                    )
                    or None,
                    "평가 문서 수(음성)": sum(
                        1 for d in docs if d.get("world") == "nonmember"
                    )
                    or None,
                    "문서당 질문 수": docs[0].get("n") if docs else None,
                }
            )
            add_note(row, "cmp.json (추가 분석)")
            out.append(row)
    return out


def rows_pilot_md(run: Run) -> list[dict]:
    """밀어내기 검색 파일럿 r3: summary.json이 없어 summary.md 1절 표(분리 성공률)에서 읽는다 (은상 지시, 12-02).
    표 모양: | 질의 | c2 | m=0 | ... | 칸 = "31.0% (31/100)". 3절의 pre_filter 대조(0/2160)도 한 줄로 옮긴다."""
    base = common(run)
    base["실험"] = "검색 단계"
    md = run.md_text
    sec = md.split("## 1.", 1)[1].split("## 2.", 1)[0]
    lines = [ln for ln in sec.splitlines() if ln.startswith("|")]
    ms = [int(m) for m in re.findall(r"m=(\d+)", lines[0])]
    out = []
    for ln in lines[2:]:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        q, c2, vals = cells[0], cells[1], cells[2:]
        for m, v in zip(ms, vals):
            hit = re.match(r"([\d.]+)% \((\d+)/(\d+)\)", v)
            row = dict(base)
            row.update(
                {
                    "격리 방식": "post_filter",
                    "방법": f"분리 성공률 {q}·{c2}·m={m}",
                    "분리 성공률": rate(int(hit[2]) / int(hit[3])),
                }
            )
            add_note(row, f"{hit[2]}/{hit[3]} 시행 (summary.md 1절 표; AUC 아님)")
            out.append(row)
    pre = re.search(r"pre_filter에서 '분리 성공' 판정: (\d+)/(\d+)", md)
    if pre:
        row = dict(base)
        row.update(
            {
                "격리 방식": "pre_filter",
                "방법": "분리 성공률 (음성 대조)",
                "분리 성공률": rate(int(pre[1]) / int(pre[2])),
            }
        )
        add_note(row, f"{pre[1]}/{pre[2]} 시행 (summary.md 3절)")
        out.append(row)
    return out


def classify(run: Run):
    """어느 추출기를 쓸지, 못 읽으면 이유."""
    s, meta, res = (
        run.get("summary.json"),
        run.get("meta.json"),
        run.get("results.json"),
    )
    cfg = run.get("config.json") or {}
    if run.get("attack.json") is not None or (s and "table" in s and "units" in s):
        return rows_bedrock, None
    if run.get("rescore.json") is not None:
        return rows_isolation, None
    if s and "conditions" in s and "env" in s:
        return rows_prompt_check, None
    if s is not None and cfg.get("stage") == "isolation":
        return rows_isolation, None
    if res and "a_orig" in res:
        return rows_smoke, None
    if meta and "scores" in meta and "providers" in meta:
        return rows_response, None
    if meta and meta.get("metrics"):
        return rows_displace, None
    if run.run_id == "1202_pilot_r3" and "## 1. post_filter 분리 성공률" in run.md_text:
        return rows_pilot_md, None
    have = sorted(n for n in run.files)
    if run.run_id in ("1202_pilot", "1202_pilot_r2"):
        why_replaced = "r3로 대체 (실험 대장)"
    else:
        why_replaced = ""
    why = "summary.json·attack.json·rescore 출력 없음"
    if run.has_md:
        why += " (summary.md만 있음)"
    if meta and not meta.get("metrics"):
        why = "meta.json에 결과 값(metrics)이 없음"
    return None, f"{why}; 있는 원본 요약 파일: {', '.join(have) or '없음'}" + (
        f"; {why_replaced}" if why_replaced else ""
    )


def build(roots: list[Path]):
    runs = scan(roots)
    rows, unread = [], []
    for rid, run in sorted(runs.items()):
        fn, why = classify(run)
        if fn is None:
            unread.append((rid, str(run.dirs[0]), why))
            continue
        try:
            got = fn(run)
        except (KeyError, TypeError, ValueError) as e:
            unread.append(
                (rid, str(run.dirs[0]), f"읽는 중 오류: {type(e).__name__} {e}")
            )
            continue
        if not got:
            unread.append((rid, str(run.dirs[0]), "읽었지만 표로 옮길 값이 없음"))
        rows.extend(got)
    for r in rows:
        r["실험"] = r.get("실험") or "기타"
    return rows, unread


def write_csv(rows: list[dict], path: Path):
    with open(
        path, "w", newline="", encoding="utf-8-sig"
    ) as f:  # BOM: 엑셀에서 한글이 깨지지 않게
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in COLUMNS})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--root",
        action="append",
        type=Path,
        required=True,
        help="결과를 찾을 폴더 (여러 번, 앞이 우선)",
    )
    ap.add_argument("--out", type=Path, default=Path("results_table.csv"))
    ap.add_argument(
        "--unread",
        type=Path,
        help="읽지 못한 실행 목록을 쓸 파일 (TSV). 없으면 표준 출력",
    )
    a = ap.parse_args(argv)
    rows, unread = build(a.root)
    write_csv(rows, a.out)
    text = "run_id\t경로\t이유\n" + "\n".join("\t".join(u) for u in unread) + "\n"
    if a.unread:
        a.unread.write_text(text, encoding="utf-8")
    print(
        f"{a.out}: {len(rows)}줄, 실행 {len({r['run_id'] for r in rows})}개, 읽지 못한 실행 {len(unread)}개"
    )
    if not a.unread:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
