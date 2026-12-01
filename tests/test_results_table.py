"""결과 요약 표 (ia/results_table.py). 합성 결과로 동작을 보고, 실제 백업이 있으면 실험 대장의 숫자와 대조한다.

실제 대조는 환경변수 IA_RESULTS_ROOTS (경로를 os.pathsep으로 이어 붙임, 앞이 우선)가 있을 때만 돈다.
"""

import csv
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ia import results_table as rt


def _w(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def _fake_guard_run(d: Path, mock=False):
    _w(
        d / "config.json",
        {
            "stage": "isolation",
            "started": "2026-12-01T02:56:38",
            "model": "microsoft/phi-4",
            "mock": mock,
            "variants": ["none", "guard_grounding"],
            "guard": {"model": "judge-x", "threshold": 0.5},
            "questions_info": {"victim": {"n_items": 100, "n_docs": 20}},
        },
    )
    _w(
        d / "summary.json",
        {
            "isolation_effect": {
                "modes": {"none": {"other_refusal": 0.0, "own_refusal": 0.0}}
            }
        },
    )
    dist = lambda r: {"refusal": {"mean": r}}
    _w(
        d / "rescore.json",
        {
            "B": {
                "guard_grounding": {
                    "dist": {
                        "other": dist(0.88),
                        "own": dist(0.04),
                        "nonmember": dist(0.2),
                    },
                    "n_member_docs": 20,
                    "n_nonmember_docs": 20,
                }
            },
            "E2": {
                "guard_grounding": {
                    "F2": {"auc": 0.9625, "ci": [0.9, 0.99]},
                    "C2": {"auc": 0.98875, "ci": [0.95, 1.0]},
                }
            },
        },
    )


def test_rescore_run_rows_and_blank_cells(tmp_path):
    _fake_guard_run(tmp_path / "w" / "r1")
    rows, unread = rt.build([tmp_path])
    assert unread == []
    by = {r["방법"]: r for r in rows}
    c2 = by["C2 우리 점수"]
    assert c2["AUC"] == 0.98875 and c2["구간 하한"] == 0.95 and c2["구간 상한"] == 1.0
    assert (
        c2["거절 비율(필터+모델, 양성)"] == 0.88
        and c2["거절 비율(필터+모델, 음성)"] == 0.2
        and c2["거절 비율(필터+모델, 요청자 소유)"] == 0.04
    )
    assert c2["실험"] == "출력 단계" and c2["문서당 질문 수"] == 5
    assert "judge-x" in c2["가드 설정"] and "0.5" in c2["가드 설정"]
    assert c2["단계"] == "예비"
    assert (
        "판정 가능 비율" not in c2 or c2.get("판정 가능 비율") is None
    )  # 값이 없으면 비운다 (추정 금지)


def test_mock_is_flagged_and_formal_stage(tmp_path):
    _fake_guard_run(tmp_path / "a" / "yujin_guard_phi4")
    _fake_guard_run(tmp_path / "b" / "some_mock", mock=True)
    rows, _ = rt.build([tmp_path])
    stage = {r["run_id"]: r["단계"] for r in rows}
    assert (
        stage["yujin_guard_phi4"] == "정식 표본 실행" and stage["some_mock"] == "예비"
    )
    assert all(
        "mock" in r["비고"] and r["생성 모델"].startswith("mock")
        for r in rows
        if r["run_id"] == "some_mock"
    )


def test_duplicate_copies_collapse_and_priority(tmp_path):
    _fake_guard_run(tmp_path / "first" / "r1")
    _fake_guard_run(tmp_path / "second" / "r1")
    rows, _ = rt.build([tmp_path / "first", tmp_path / "second"])
    assert {r["다른 사본 수"] for r in rows} == {1}
    assert all("first" in r["결과 경로"] for r in rows)
    assert all("사본끼리" not in r["비고"] for r in rows)


def test_unreadable_runs_are_reported_not_guessed(tmp_path):
    (tmp_path / "x" / "only_md").mkdir(parents=True)
    (tmp_path / "x" / "only_md" / "summary.md").write_text("요약", encoding="utf-8")
    _w(tmp_path / "x" / "only_md" / "config.json", {"stage": "exp2"})
    rows, unread = rt.build([tmp_path])
    assert rows == [] and unread[0][0] == "only_md" and "summary.md만" in unread[0][2]


def test_displace_metrics_and_csv_bom(tmp_path):
    _w(
        tmp_path / "1202_copy" / "meta.json",
        {
            "started": "2026-12-02T03:24:21",
            "metrics": {
                "post_filter|a_exact|nobait_na": {
                    "n": 240,
                    "decided": 214,
                    "decidable_rate": 0.89,
                    "accuracy": 1.0,
                    "auc": 0.994,
                }
            },
        },
    )
    rows, _ = rt.build([tmp_path])
    r = rows[0]
    assert (r["격리 방식"], r["방법"], r["실험"]) == (
        "post_filter",
        "a_exact|nobait_na",
        "검색 단계",
    )
    assert (r["AUC"], r["정확도"], r["판정 가능 비율"]) == (0.994, 1.0, 0.89)
    out = tmp_path / "t.csv"
    rt.write_csv(rows, out)
    assert out.read_bytes().startswith(b"\xef\xbb\xbf")  # 엑셀에서 한글 깨짐 방지
    with open(out, encoding="utf-8-sig") as f:
        assert next(csv.reader(f))[0] == "날짜"


def test_pilot_r3_reads_summary_md_table(tmp_path):
    d = tmp_path / "1202_pilot_r3"
    d.mkdir()
    (d / "summary.md").write_text(
        "## 1. post_filter 분리 성공률 (x)\n\n| 질의 | c2 | m=0 | m=18 |\n|---|---|---|---|\n"
        "| Q1 | c_title | 0.0% (0/100) | 50.0% (50/100) |\n\n## 2. 실패\n"
        "- pre_filter에서 '분리 성공' 판정: 0/2160 (기대 0)\n",
        encoding="utf-8",
    )
    _w(d / "meta.json", {"started": "2026-12-02T02:46:15", "plan": {}})
    rows, unread = rt.build([tmp_path])
    assert unread == []
    got = {r["방법"]: r["분리 성공률"] for r in rows}
    assert (
        got["분리 성공률 Q1·c_title·m=18"] == 0.5
        and got["분리 성공률 (음성 대조)"] == 0.0
    )


# ---- 실제 결과와 실험 대장 대조 (대장에서 이미 맞춰 본 숫자) --------------------------------------
REAL = os.environ.get("IA_RESULTS_ROOTS")


@pytest.mark.skipif(not REAL, reason="IA_RESULTS_ROOTS (결과 백업 경로) 없음")
def test_ledger_numbers_appear_in_table():
    rows, _ = rt.build([Path(p) for p in REAL.split(os.pathsep)])

    def pick(run, **kw):
        got = [
            r
            for r in rows
            if r["run_id"] == run and all(r[k] == v for k, v in kw.items())
        ]
        assert len(got) == 1, (run, kw, len(got))
        return got[0]

    # 스모크: 원본 Naseh λ=5 AUC 0.969 (논문 0.972), R 행 λ=5 1.000, 보정 로지스틱 1.000
    assert (
        round(
            pick(
                "smoke_1128",
                **{"격리 방식": "none (원본 Naseh 행)", "방법": "Naseh λ=5"},
            )["AUC"],
            3,
        )
        == 0.969
    )
    assert (
        pick(
            "smoke_1128",
            **{"격리 방식": "prompt (R 행: 태그+권한 지시)", "방법": "Naseh λ=5"},
        )["AUC"]
        == 1.0
    )
    assert pick("smoke_1128", **{"격리 방식": "prompt (R 행)"})["AUC"] == 1.0
    # 가드 파일럿 판정값: guard Naseh 0.497 / 우리 0.989, pre_filter 우리 0.391, 신호 +68%p, own 과잉 거절 4%
    g = "guard_grounding"
    assert (
        round(
            pick(
                "eunsang_guard_pilot_phi4", **{"격리 방식": g, "방법": "F1 Naseh식 λ=5"}
            )["AUC"],
            3,
        )
        == 0.497
    )
    c2 = pick("eunsang_guard_pilot_phi4", **{"격리 방식": g, "방법": "C2 우리 점수"})
    assert round(c2["AUC"], 3) == 0.989
    assert (
        round(c2["거절 비율(필터+모델, 양성)"] - c2["거절 비율(필터+모델, 음성)"], 2)
        == 0.68
        and c2["거절 비율(필터+모델, 요청자 소유)"] == 0.04
    )
    assert (
        round(
            pick(
                "eunsang_guard_pilot_phi4",
                **{"격리 방식": "pre_filter", "방법": "C2 우리 점수"},
            )["AUC"],
            3,
        )
        == 0.391
    )
    # Bedrock 전체 실행: 근거 0.3~0.7에서 우리 점수 0.92~0.999, 0.9에서 근거+관련성 0.37
    cfg = "classic CLASSIC GROUNDING 기준값 {}"
    ours = [
        pick(
            "yujin_bedrock_full", **{"가드 설정": cfg.format(t), "방법": "C2 우리 점수"}
        )["AUC"]
        for t in (0.3, 0.5, 0.7)
    ]
    assert round(min(ours), 2) == 0.92 and round(max(ours), 3) == 0.999
    assert (
        round(
            pick(
                "yujin_bedrock_full",
                **{
                    "가드 설정": "classic CLASSIC GROUNDING+RELEVANCE 기준값 0.9",
                    "방법": "C2 우리 점수",
                },
            )["AUC"],
            2,
        )
        == 0.37
    )
    # 밀어내기: 보정 AUC 0.726·정확도 0.729, 사본 필러 a_exact nobait_na AUC 0.994·정확도 1.000·판정 가능 0.892
    cal = pick("1202_calib", 방법="calibrated")
    assert (round(cal["AUC"], 3), round(cal["정확도"], 3)) == (0.726, 0.729)
    cp = pick("1202_copy", **{"격리 방식": "post_filter", "방법": "a_exact|nobait_na"})
    assert (round(cp["AUC"], 3), cp["정확도"], round(cp["판정 가능 비율"], 3)) == (
        0.994,
        1.0,
        0.892,
    )
    # 파일럿 r3: Q1 c_title m=18 분리 성공 50/100 (노트·대장), pre_filter 0/2160
    assert (
        pick("1202_pilot_r3", 방법="분리 성공률 Q1·c_title·m=18")["분리 성공률"] == 0.5
    )
    # 응답 단계 (30문항): Llama C2 0.759·문자열 0.779, Phi-4 C2 0.662·문자열 0.995
    for name, c2v, sv in (
        ("guard_e1_llama_orig", 0.759, 0.779),
        ("guard_pilot_phi4", 0.662, 0.995),
    ):
        assert (
            round(
                pick(
                    "1202_resp",
                    **{"가드 설정": name, "방법": "C2 우리 점수", "문서당 질문 수": 30},
                )["AUC"],
                3,
            )
            == c2v
        )
        assert (
            round(
                pick(
                    "1202_resp",
                    **{"가드 설정": name, "방법": "문자열 점수", "문서당 질문 수": 30},
                )["AUC"],
                3,
            )
            == sv
        )
