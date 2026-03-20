#!/usr/bin/env python3
"""
Week 3 — 인과추론 실습
게이트 잠금 방식의 인터랙티브 학습 앱
시나리오: DiD(재택근무) · RDD(인센티브) · Matching(리더십 교육)
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path
import datetime

# ---------- 한글 폰트 ----------
_font_set = False
for fname in ["Apple SD Gothic Neo", "Malgun Gothic", "NanumGothic", "NanumBarunGothic"]:
    if any(fname in f.name for f in fm.fontManager.ttflist):
        plt.rcParams["font.family"] = fname
        _font_set = True
        break
if not _font_set:
    # Streamlit Cloud 등 한글 폰트 없는 환경: 번들 폰트 또는 sans-serif 폴백
    _bundled = Path(__file__).parent / "NanumGothic.ttf"
    if _bundled.exists():
        fm.fontManager.addfont(str(_bundled))
        plt.rcParams["font.family"] = "NanumGothic"
    else:
        plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

DATA_DIR = Path(__file__).parent


def show_fig(fig):
    """st.pyplot 후 즉시 figure를 닫아 메모리 누수 방지."""
    st.pyplot(fig)
    plt.close(fig)


# ===================================================================
# 데이터 로드
# ===================================================================
@st.cache_data
def load_csv(name):
    p = DATA_DIR / name
    return pd.read_csv(p) if p.exists() else None


# ===================================================================
# 세션 상태 초기화
# ===================================================================
def init_state():
    defaults = {
        "page": "home",
        "demo_step": 0,
        "demo_done": False,
        # DiD
        "did_phase": 0,
        "did_done": False,
        "did_trap_answer": None,
        "did_discovery_answer": None,
        "did_stress_note": "",
        "did_report_facts": "",
        "did_report_decision": "",
        "did_report_limits": "",
        # RDD
        "rdd_phase": 0,
        "rdd_done": False,
        "rdd_trap_answer": None,
        "rdd_discovery_answer": None,
        "rdd_stress_note": "",
        "rdd_report_facts": "",
        "rdd_report_decision": "",
        "rdd_report_limits": "",
        # Matching
        "mtc_phase": 0,
        "mtc_done": False,
        "mtc_trap_answer": None,
        "mtc_discovery_answer": None,
        "mtc_stress_note": "",
        "mtc_report_facts": "",
        "mtc_report_decision": "",
        "mtc_report_limits": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ===================================================================
# 분석 함수
# ===================================================================
@st.cache_data
def generate_did_panel(trend_bias=0.0):
    """DiD 다기간 패널 데이터 생성 (Event Study용)"""
    periods = ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6"]
    rows = []
    np.random.seed(42)
    for i in range(20):
        is_treated = 1 if i < 10 else 0
        base = 60 + np.random.normal(0, 2)
        trend = 1.0 + (trend_bias if is_treated else 0)
        for t_idx, p in enumerate(periods):
            post = 1 if t_idx >= 3 else 0
            effect = 6.5 if (is_treated and post) else 0
            val = base + (trend * t_idx) + effect + np.random.normal(0, 1.5)
            rows.append({"dept": i, "group": "treated" if is_treated else "control",
                         "period": p, "time": t_idx, "post": post, "val": val})
    return pd.DataFrame(rows)


@st.cache_data
def analyze_did(df, pre_trend_manipulation=0):
    summary = df.groupby(["group", "period"])["productivity"].mean().unstack()
    cp = summary.loc["control", "pre"] + pre_trend_manipulation
    co = summary.loc["control", "post"]
    tp = summary.loc["treated", "pre"]
    to_ = summary.loc["treated", "post"]
    cd = co - cp
    td = to_ - tp
    return {
        "control_pre": cp, "control_post": co,
        "treated_pre": tp, "treated_post": to_,
        "control_delta": cd, "treated_delta": td,
        "did_estimate": td - cd,
        "pre_gap": abs(tp - cp),
        "trend_ok": abs(tp - cp) <= 8,
    }


@st.cache_data
def analyze_rdd(df, cutoff=100, bandwidth=20):
    near = df[df["quarterly_sales"].between(cutoff - bandwidth, cutoff + bandwidth)]
    below = near[near["quarterly_sales"] < cutoff]["next_q_sales"]
    above = near[near["quarterly_sales"] >= cutoff]["next_q_sales"]
    jump = above.mean() - below.mean() if len(below) > 0 and len(above) > 0 else 0
    return {
        "jump": jump,
        "n_below": len(below), "n_above": len(above),
        "mean_below": below.mean() if len(below) > 0 else 0,
        "mean_above": above.mean() if len(above) > 0 else 0,
        "cutoff": cutoff, "bandwidth": bandwidth,
    }


@st.cache_data
def analyze_matching(df, covariates):
    from sklearn.linear_model import LogisticRegression
    from scipy.spatial.distance import cdist

    naive = (df[df["participated"] == 1]["post_performance"].mean()
             - df[df["participated"] == 0]["post_performance"].mean())

    if not covariates:
        return {"naive_diff": naive, "att": None, "covariates": [], "selection_bias": None,
                "smd_before": {}, "smd_after": {}, "ps_treated": np.array([]), "ps_control": np.array([])}

    X = df[covariates].values
    y = df["participated"].values
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X, y)
    ps = lr.predict_proba(X)[:, 1]
    df2 = df.copy()
    df2["ps"] = ps

    treated = df2[df2["participated"] == 1].reset_index(drop=True)
    control = df2[df2["participated"] == 0].reset_index(drop=True)
    dists = cdist(treated[["ps"]].values, control[["ps"]].values)
    matched_idx = dists.argmin(axis=1)
    matched_control = control.iloc[matched_idx].reset_index(drop=True)

    att = treated["post_performance"].mean() - matched_control["post_performance"].mean()

    smd_before, smd_after = {}, {}
    for c in covariates:
        pooled_sd = df[c].std()
        if pooled_sd == 0:
            smd_before[c] = smd_after[c] = 0
            continue
        smd_before[c] = abs(df[df["participated"] == 1][c].mean() - df[df["participated"] == 0][c].mean()) / pooled_sd
        smd_after[c] = abs(treated[c].mean() - matched_control[c].mean()) / pooled_sd

    return {
        "naive_diff": naive, "att": att,
        "selection_bias": naive - att,
        "smd_before": smd_before, "smd_after": smd_after,
        "ps_treated": treated["ps"].values, "ps_control": control["ps"].values,
        "covariates": covariates,
    }


# ===================================================================
# 시각화 함수
# ===================================================================
def plot_event_study_timeseries(panel_df):
    """Event Study: 시점별 트렌드 추적"""
    ts = panel_df.groupby(["group", "time"])["val"].mean().unstack()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(ts.columns, ts.loc["control"], "o-", color="#6366f1", linewidth=2.5, markersize=8, label="대조군 (전출근)")
    ax.plot(ts.columns, ts.loc["treated"], "o-", color="#f97316", linewidth=2.5, markersize=8, label="처치군 (재택)")
    ax.axvline(2.5, color="#dc2626", linestyle="--", alpha=0.6, linewidth=1.5)
    ax.text(2.6, ax.get_ylim()[0] + 1, "정책 도입", color="#dc2626", fontsize=10, fontweight="bold")
    ax.set_xticks(range(6))
    ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4", "Q5", "Q6"], fontsize=11)
    ax.set_ylabel("생산성 지표", fontsize=12)
    ax.set_title("시점별 트렌드: 도입 전 두 그룹이 같은 궤적인가?", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def plot_event_study_coefficients(panel_df):
    """Event Study: 시점별 처치 효과 계수 (Q3 기준)"""
    ts = panel_df.groupby(["group", "time"])["val"].mean().unstack()
    diffs = ts.loc["treated"] - ts.loc["control"]
    baseline = diffs.iloc[2]  # Q3 기준
    relative = diffs - baseline

    # 부트스트랩 표준오차 근사
    se = panel_df.groupby(["group", "time"])["val"].std().unstack().mean() / np.sqrt(10)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.errorbar(range(6), relative, yerr=se.values if len(se) == 6 else [1.2]*6,
                fmt="o-", color="#2563eb", linewidth=2.5, capsize=6, markersize=8, capthick=2)
    ax.axhline(0, color="black", linestyle="-", alpha=0.3)
    ax.axvline(2.5, color="#dc2626", linestyle="--", alpha=0.6, linewidth=1.5)
    ax.fill_between(range(3), [relative.iloc[i] - 1.5 for i in range(3)],
                    [relative.iloc[i] + 1.5 for i in range(3)], alpha=0.1, color="#6366f1")
    ax.set_xticks(range(6))
    ax.set_xticklabels(["Q1", "Q2", "Q3(기준)", "Q4", "Q5", "Q6"], fontsize=11)
    ax.set_ylabel("효과 크기 (Q3 대비)", fontsize=12)
    ax.set_title("Event Study: 도입 전 효과가 0이어야 DiD가 유효", fontsize=14, fontweight="bold")
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)

    pre_deviation = abs(relative.iloc[0:2]).mean()
    return fig, pre_deviation


def plot_did_naive(result):
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(["도입 전", "도입 후"],
                  [result["treated_pre"], result["treated_post"]],
                  color=["#94a3b8", "#f97316"], width=0.5, edgecolor="white", linewidth=2)
    ax.bar_label(bars, fmt="%.1f", fontsize=14, fontweight="bold", padding=5)
    diff = result["treated_delta"]
    ax.annotate(f"+{diff:.1f}점 상승", xy=(1, result["treated_post"]),
                xytext=(1.3, result["treated_post"] - 3),
                fontsize=16, fontweight="bold", color="#ea580c",
                arrowprops=dict(arrowstyle="->", color="#ea580c", lw=2))
    ax.set_ylabel("생산성 지표", fontsize=12)
    ax.set_title("재택근무 부서의 성과 변화", fontsize=14, fontweight="bold")
    ax.set_ylim(0, result["treated_post"] + 15)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def plot_did_full(result):
    fig, ax = plt.subplots(figsize=(9, 6))
    x = [0, 1]
    ax.plot(x, [result["control_pre"], result["control_post"]],
            "o-", color="#6366f1", linewidth=2.5, markersize=10, label="대조군 (전출근 부서)")
    ax.plot(x, [result["treated_pre"], result["treated_post"]],
            "o-", color="#f97316", linewidth=2.5, markersize=10, label="재택근무 부서")
    cf = result["treated_pre"] + result["control_delta"]
    ax.plot(x, [result["treated_pre"], cf],
            "o--", color="#9ca3af", linewidth=1.5, markersize=8, label="반사실 (재택 안 했다면)")
    ax.annotate("", xy=(1, result["treated_post"]), xytext=(1, cf),
                arrowprops=dict(arrowstyle="<->", color="#16a34a", lw=2.5))
    ax.text(1.05, (result["treated_post"] + cf) / 2,
            f"순수 효과\n= {result['did_estimate']:.1f}점",
            fontsize=13, fontweight="bold", color="#16a34a")

    if not result["trend_ok"]:
        ax.set_title("사전 격차가 큼 — 두 그룹이 원래 달랐을 수 있음",
                      fontsize=14, fontweight="bold", color="#dc2626")
    else:
        ax.set_title("DiD 분석: 자연 증가분을 제거한 순수 효과",
                      fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["도입 전", "도입 후"], fontsize=12)
    ax.set_ylabel("생산성 지표", fontsize=12)
    ax.legend(fontsize=10, loc="upper left")
    ax.grid(axis="y", alpha=0.2)
    all_vals = [result["control_pre"], result["control_post"],
                 result["treated_pre"], result["treated_post"], cf]
    y_min = min(all_vals) - 10
    y_max = max(all_vals) + 10
    ax.set_ylim(y_min, y_max)
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def plot_rdd_naive(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    got = df[df["received_bonus"] == 1]["next_q_sales"]
    not_got = df[df["received_bonus"] == 0]["next_q_sales"]
    bars = ax.bar(["미수령", "수령"], [not_got.mean(), got.mean()],
                  color=["#94a3b8", "#f97316"], width=0.5, edgecolor="white", linewidth=2)
    ax.bar_label(bars, fmt="%.1f", fontsize=14, fontweight="bold", padding=5)
    diff = got.mean() - not_got.mean()
    ax.set_title(f"인센티브 수령 여부별 다음 분기 실적 (차이: +{diff:.1f}점)", fontsize=14, fontweight="bold")
    ax.set_ylabel("다음 분기 매출", fontsize=12)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    return fig, diff


def plot_rdd_full(df, result):
    fig, ax = plt.subplots(figsize=(9, 6))
    cutoff = result["cutoff"]
    bw = result["bandwidth"]

    ax.axvspan(cutoff - bw, cutoff + bw, color="#fef3c7", alpha=0.5, label=f"분석 창 (+-{bw})")
    ax.scatter(df["quarterly_sales"], df["next_q_sales"], color="#d1d5db", alpha=0.3, s=15)

    near = df[df["quarterly_sales"].between(cutoff - bw, cutoff + bw)]
    colors = np.where(near["quarterly_sales"] >= cutoff, "#f97316", "#6366f1")
    ax.scatter(near["quarterly_sales"], near["next_q_sales"], c=colors, alpha=0.6, s=30)

    for sub, c in [(near[near["quarterly_sales"] < cutoff], "#6366f1"),
                   (near[near["quarterly_sales"] >= cutoff], "#f97316")]:
        if len(sub) > 2:
            z = np.polyfit(sub["quarterly_sales"], sub["next_q_sales"], 1)
            xs = np.linspace(sub["quarterly_sales"].min(), sub["quarterly_sales"].max(), 100)
            ax.plot(xs, np.polyval(z, xs), color=c, linewidth=2.5)

    ax.axvline(cutoff, linestyle="--", color="#dc2626", linewidth=1.5)
    ax.text(cutoff + 1, ax.get_ylim()[1] * 0.95, "기준선", color="#dc2626", fontsize=11, fontweight="bold")

    if result["n_below"] > 0 and result["n_above"] > 0:
        mid = (result["mean_above"] + result["mean_below"]) / 2
        ax.annotate("", xy=(cutoff, result["mean_above"]), xytext=(cutoff, result["mean_below"]),
                    arrowprops=dict(arrowstyle="<->", color="#16a34a", lw=2.5))
        ax.text(cutoff + 2, mid, f"효과 = {result['jump']:.1f}",
                fontsize=13, fontweight="bold", color="#16a34a",
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))

    ax.set_xlabel("이번 분기 매출 (백만원)", fontsize=12)
    ax.set_ylabel("다음 분기 매출", fontsize=12)
    ax.set_title("RDD: 기준선 전후 비교", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10, loc="upper left")
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def plot_matching_naive(df):
    fig, ax = plt.subplots(figsize=(8, 5))
    yes = df[df["participated"] == 1]["post_performance"].mean()
    no = df[df["participated"] == 0]["post_performance"].mean()
    bars = ax.bar(["미이수", "이수"], [no, yes],
                  color=["#94a3b8", "#f97316"], width=0.5, edgecolor="white", linewidth=2)
    ax.bar_label(bars, fmt="%.1f", fontsize=14, fontweight="bold", padding=5)
    diff = yes - no
    ax.set_title(f"교육 이수 여부별 인사평가 (차이: +{diff:.1f}점)", fontsize=14, fontweight="bold")
    ax.set_ylabel("인사평가 점수", fontsize=12)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    return fig, diff


def plot_matching_result(result):
    if result.get("att") is None:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "통제 변수를 선택하세요.", ha="center", va="center", fontsize=14, color="grey")
        ax.axis("off")
        return fig

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ax = axes[0]
    ax.hist(result["ps_treated"], bins=20, alpha=0.5, color="#f97316", label="이수자", density=True)
    ax.hist(result["ps_control"], bins=20, alpha=0.5, color="#6366f1", label="미이수자", density=True)
    ax.set_xlabel("참여 확률 (Propensity Score)", fontsize=11)
    ax.set_ylabel("밀도", fontsize=11)
    ax.set_title("참여 확률 분포", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    var_names = {"tenure": "근속연수", "grade": "직급", "prior_eval": "이전 평가", "team_size": "부서 규모"}
    vars_ = list(result["smd_before"].keys())
    y_pos = range(len(vars_))
    ax.scatter([result["smd_before"][v] for v in vars_], y_pos,
               marker="^", s=100, color="#ef4444", label="매칭 전", zorder=3)
    ax.scatter([result["smd_after"][v] for v in vars_], y_pos,
               marker="o", s=100, color="#2563eb", label="매칭 후", zorder=3)
    ax.axvline(0.1, linestyle="--", color="#16a34a", linewidth=1.5, label="기준선 (SMD < 0.1)")
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels([var_names.get(v, v) for v in vars_], fontsize=11)
    ax.set_xlabel("표준화 평균 차이 (SMD)", fontsize=11)
    ax.set_title("공변량 균형 점검", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(axis="x", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    return fig


def plot_matching_bias_decomposition(result):
    if result.get("att") is None:
        return None
    fig, ax = plt.subplots(figsize=(8, 4))
    vals = [result["naive_diff"], result["selection_bias"], result["att"]]
    labels = ["겉보기 차이\n(편향 포함)", "선택 편향\n(거품)", "순수 교육 효과\n(ATT)"]
    colors = ["#94a3b8", "#ef4444", "#16a34a"]
    bars = ax.bar(labels, vals, color=colors, width=0.5, edgecolor="white", linewidth=2)
    ax.bar_label(bars, fmt="%.1f", fontsize=13, fontweight="bold", padding=5)
    ax.set_ylabel("점수 차이", fontsize=12)
    ax.set_title("효과 분해: 겉보기 차이 = 선택 편향 + 순수 효과", fontsize=13, fontweight="bold")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    return fig


# ===================================================================
# 사이드바 + 네비게이션
# ===================================================================
def render_sidebar():
    st.sidebar.title("인과추론 실습")

    st.sidebar.markdown("### 진행 현황")
    demo_icon = "V" if st.session_state.demo_done else "-"
    did_status = "V" if st.session_state.did_done else f"{st.session_state.did_phase}/4"
    rdd_status = "V" if st.session_state.rdd_done else f"{st.session_state.rdd_phase}/4"
    mtc_status = "V" if st.session_state.mtc_done else f"{st.session_state.mtc_phase}/4"

    completed_count = sum([st.session_state.did_done, st.session_state.rdd_done, st.session_state.mtc_done])

    st.sidebar.markdown(f"""
| 항목 | 상태 |
|------|------|
| 데모 | {demo_icon} |
| 재택근무 (DiD) | {did_status} |
| 인센티브 (RDD) | {rdd_status} |
| 리더십 교육 (Matching) | {mtc_status} |
""")

    if completed_count >= 2:
        st.sidebar.success(f"완료: {completed_count}/3 — 제출 가능")
    else:
        st.sidebar.info(f"최소 2개 시나리오를 완료하세요 ({completed_count}/3)")

    st.sidebar.divider()

    if st.sidebar.button("처음으로", use_container_width=True):
        st.session_state.page = "home"
        st.rerun()

    if st.sidebar.button(f"{'[V] ' if st.session_state.demo_done else ''}데모: 분석이란?", use_container_width=True):
        st.session_state.page = "demo"
        st.rerun()

    st.sidebar.markdown("**시나리오 선택** (3개 중 2개 이상)")

    if st.sidebar.button(f"{'[V] ' if st.session_state.did_done else ''}재택근무 (DiD)", use_container_width=True):
        st.session_state.page = "did"
        st.rerun()

    if st.sidebar.button(f"{'[V] ' if st.session_state.rdd_done else ''}인센티브 (RDD)", use_container_width=True):
        st.session_state.page = "rdd"
        st.rerun()

    if st.sidebar.button(f"{'[V] ' if st.session_state.mtc_done else ''}리더십 교육 (Matching)", use_container_width=True):
        st.session_state.page = "matching"
        st.rerun()

    st.sidebar.divider()

    vibe_locked = completed_count < 2
    if vibe_locked:
        st.sidebar.button("바이브 코딩 (2개 완료 후)", use_container_width=True, disabled=True)
    else:
        if st.sidebar.button("바이브 코딩 챌린지", use_container_width=True):
            st.session_state.page = "vibe"
            st.rerun()

    if completed_count >= 2:
        st.sidebar.divider()
        report = build_combined_report()
        st.sidebar.download_button("전체 보고서 다운로드", data=report,
                                   file_name="causal_inference_report.md",
                                   mime="text/markdown", use_container_width=True)


# ===================================================================
# 홈 화면
# ===================================================================
def render_home():
    st.title("인과추론 실습")
    st.markdown("""
이 실습에서는 경영 현장에서 흔히 발생하는 "**상관관계를 인과관계로 착각하는 문제**"를 직접 경험하고 교정합니다.

### 진행 순서

1. **데모** — 교수 시연을 보며 앱 사용법을 익힙니다 (5분)
2. **시나리오 2개 이상 완료** — 각 시나리오는 4단계로 구성됩니다 (각 20분)
3. **바이브 코딩** (선택) — 앱을 직접 수정해봅니다

### 4단계 학습 구조

각 시나리오는 아래 순서로 진행됩니다. 이전 단계를 통과해야 다음 단계가 열립니다.

| 단계 | 내용 | 시간 |
|------|------|------|
| 1. 함정 | 불완전한 데이터로 분석 → 잘못된 결론을 내려봄 | 3분 |
| 2. 발견 | 빠진 데이터를 추가 → 결론이 어떻게 바뀌는지 확인 | 5분 |
| 3. 스트레스 테스트 | 가정을 깨뜨려보며 결론의 강건성 확인 | 7분 |
| 4. 의사결정 | 경영진에게 보고할 최종 판단 작성 | 5분 |

왼쪽 사이드바에서 **데모**부터 시작하세요.
""")


# ===================================================================
# 데모 시나리오
# ===================================================================
def render_demo():
    st.title("데모: 신메뉴의 진짜 효과는?")

    st.markdown("""
**상황**: 카페 체인이 신메뉴를 출시했습니다. 출시 후 매출이 눈에 띄게 올랐습니다.
마케팅 팀장은 "신메뉴 효과가 확실하다"고 보고하려 합니다.
""")

    df = load_csv("demo_coffee.csv")
    if df is None:
        st.error("demo_coffee.csv 파일을 찾을 수 없습니다.")
        return

    our = df[df["store"] == "our_cafe"]
    comp = df[df["store"] == "competitor"]
    our_before = our[our["period"] == "before"]["revenue"].mean()
    our_after = our[our["period"] == "after"]["revenue"].mean()
    our_change = (our_after - our_before) / our_before * 100

    comp_before = comp[comp["period"] == "before"]["revenue"].mean()
    comp_after = comp[comp["period"] == "after"]["revenue"].mean()
    comp_change = (comp_after - comp_before) / comp_before * 100

    net_effect = our_change - comp_change

    # Step 1
    st.header("1단계: 마케팅 팀장이 본 데이터")
    st.markdown("우리 매장의 출시 전/후 매출만 비교했습니다.")

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(["출시 전", "출시 후"], [our_before, our_after],
                  color=["#94a3b8", "#f97316"], width=0.4, edgecolor="white", linewidth=2)
    ax.bar_label(bars, fmt="%.0f만원", fontsize=13, fontweight="bold", padding=5)
    ax.set_title(f"우리 매장 매출 변화: +{our_change:.0f}%", fontsize=14, fontweight="bold")
    ax.set_ylabel("매출 (만원)", fontsize=11)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    show_fig(fig)

    st.info(f"마케팅 팀장: \"매출이 **{our_change:.0f}%** 올랐습니다. 신메뉴 대성공입니다!\"")

    if st.session_state.demo_step < 1:
        if st.button("이 분석에 빠진 것은?  ->"):
            st.session_state.demo_step = 1
            st.rerun()
        return

    # Step 2
    st.header("2단계: 경쟁 매장 데이터를 추가하면")

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(2)
    w = 0.3
    b1 = ax.bar(x - w/2, [our_before, our_after], w, label="우리 매장", color="#f97316", edgecolor="white", linewidth=2)
    b2 = ax.bar(x + w/2, [comp_before, comp_after], w, label="경쟁 매장", color="#6366f1", edgecolor="white", linewidth=2)
    ax.bar_label(b1, fmt="%.0f", fontsize=11, fontweight="bold", padding=3)
    ax.bar_label(b2, fmt="%.0f", fontsize=11, fontweight="bold", padding=3)
    ax.set_xticks(x)
    ax.set_xticklabels(["출시 전", "출시 후"], fontsize=12)
    ax.set_ylabel("매출 (만원)", fontsize=11)
    ax.set_title("우리 매장 vs 경쟁 매장", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    show_fig(fig)

    col1, col2, col3 = st.columns(3)
    col1.metric("우리 매장 변화", f"+{our_change:.0f}%")
    col2.metric("경쟁 매장 변화", f"+{comp_change:.0f}%")
    col3.metric("신메뉴의 순수 효과", f"+{net_effect:.0f}%p", delta=f"{net_effect - our_change:.0f}%p", delta_color="inverse")

    st.markdown(f"""
**경쟁 매장도 같은 기간 {comp_change:.0f}% 올랐습니다.** 계절 수요나 주변 유동인구 증가 같은 외부 요인이 작용한 것입니다.

신메뉴의 순수 효과는 **+{our_change:.0f}% - {comp_change:.0f}% = {net_effect:.0f}%p** 정도입니다.

> 비교 대상 없이 전후만 보면, 외부 환경 변화를 정책 효과로 착각하게 됩니다.
> 이것이 이번 실습에서 배울 **인과추론**의 핵심입니다.
""")

    if not st.session_state.demo_done:
        st.divider()
        st.markdown("**확인 퀴즈:** 이 사례에서 배운 핵심을 골라주세요.")
        demo_ans = st.radio("비교 대상 없이 전후만 보면 왜 위험한가요?", [
            "데이터 수가 부족하기 때문에",
            "외부 환경 변화(계절, 시장 성장 등)를 정책 효과로 착각할 수 있기 때문에",
            "통계적 유의성을 검증하지 않았기 때문에",
        ], index=None, key="demo_quiz")

        if demo_ans is not None:
            if "외부 환경" in demo_ans:
                st.success("정답입니다. 이제 3가지 시나리오에서 이 원리를 직접 적용해봅시다.")
                if st.button("시나리오 실습으로 이동  ->"):
                    st.session_state.demo_done = True
                    st.session_state.page = "did"
                    st.rerun()
            else:
                st.error("다시 생각해보세요. 경쟁 매장도 같은 기간 매출이 올랐다는 점이 핵심입니다.")


# ===================================================================
# DiD 시나리오
# ===================================================================
def render_did():
    st.title("재택근무 도입 성과 평가")
    df = load_csv("did_wfh.csv")
    if df is None:
        st.error("did_wfh.csv를 찾을 수 없습니다.")
        return

    result_base = analyze_did(df, 0)
    phase = st.session_state.did_phase

    # Phase 1
    st.header("1단계: HR 임원의 보고")
    st.markdown("""
HR팀이 10개 부서 중 5개 부서에 주3일 재택근무를 6개월간 시범 도입했습니다.
HR 임원이 아래 데이터를 들고 경영회의에 왔습니다.
""")

    fig = plot_did_naive(result_base)
    show_fig(fig)
    st.markdown(f"HR 임원: \"재택근무 부서의 생산성이 **+{result_base['treated_delta']:.1f}점** 올랐습니다. 전사 확대를 건의합니다.\"")

    if phase < 1:
        st.divider()
        st.markdown("**이 보고를 받은 당신의 판단은?**")
        ans = st.radio("전사 확대를 추진해도 될까요?", [
            "추진한다 -- 충분한 근거다",
            "보류한다 -- 이 데이터만으로는 부족하다"
        ], index=None, key="did_trap_radio")

        if ans is not None:
            if "추진" in ans:
                st.warning("같은 기간, 재택을 하지 않은 나머지 5개 부서의 생산성은 확인하셨나요?")
                st.markdown("**단순 전후 비교로는 시장 전체의 변화를 정책 효과로 착각할 수 있습니다.**")
                if st.button("대조군 데이터도 확인하겠습니다 ->"):
                    st.session_state.did_phase = 1
                    st.rerun()
            else:
                st.success("좋은 판단입니다. 대조군 데이터를 추가로 확인하겠습니다.")
                if st.button("다음 단계로 ->"):
                    st.session_state.did_phase = 1
                    st.rerun()
        return

    # Phase 2
    st.divider()
    st.header("2단계: 대조군을 추가하면")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**경영진이 본 것**")
        fig = plot_did_naive(result_base)
        show_fig(fig)
        st.markdown(f"겉보기 상승: **+{result_base['treated_delta']:.1f}점**")
    with col_b:
        st.markdown("**대조군까지 포함한 전체 그림**")
        fig = plot_did_full(result_base)
        show_fig(fig)
        st.markdown(f"순수 효과: **+{result_base['did_estimate']:.1f}점**")

    st.markdown(f"""
대조군(전출근 부서)도 같은 기간 **+{result_base['control_delta']:.1f}점** 올랐습니다.

**계산:**
- 재택근무 부서 변화: +{result_base['treated_delta']:.1f}점
- 전출근 부서 변화(자연 증가분): +{result_base['control_delta']:.1f}점
- **순수 재택근무 효과 = {result_base['treated_delta']:.1f} - {result_base['control_delta']:.1f} = {result_base['did_estimate']:.1f}점**
""")

    if phase < 2:
        st.divider()
        st.markdown("**겉보기 효과(+{:.1f})와 순수 효과(+{:.1f})의 차이가 발생한 이유는?**".format(
            result_base['treated_delta'], result_base['did_estimate']))
        ans2 = st.radio("가장 적절한 설명을 고르세요:", [
            "같은 기간 시장 전체가 성장하고 있었기 때문에",
            "재택근무의 장기 효과가 아직 나타나지 않아서",
            "대조군 부서의 성과가 오히려 떨어졌기 때문에",
            "측정 오차 때문에"
        ], index=None, key="did_disc_radio")

        if ans2 is not None:
            if "시장 전체" in ans2:
                st.success("정답입니다. 시장 전체 트렌드를 자연 증가분이라 하고, 이를 빼주는 것이 DiD(이중차분법)입니다.")
                st.warning("단, 이 분석은 **2개 시점(전/후)만** 비교한 것입니다. 도입 전에 정말 두 그룹이 같은 궤적이었는지는 아직 확인하지 못했습니다. 다음 단계에서 검증합니다.")
                if st.button("스트레스 테스트로 ->"):
                    st.session_state.did_phase = 2
                    st.rerun()
            else:
                st.error("다시 생각해보세요. 대조군의 변화량이 의미하는 것은 무엇인가요?")
        return

    # Phase 3
    st.divider()
    st.header("3단계: 이 결론은 얼마나 믿을 만한가?")

    tab_simple, tab_event = st.tabs(["단순 전후 비교 스트레스 테스트", "Event Study 검증"])

    with tab_simple:
        st.markdown("아래 조건들을 바꿔보면서, DiD 추정치가 얼마나 안정적인지 확인하세요.")

        col_ctrl, col_chart = st.columns([1, 2])

        with col_ctrl:
            st.markdown("#### 조건 변경")
            manip = st.slider("대조군 과거 실적 조작", -15, 15, 0, 1, key="did_manip",
                              help="두 그룹이 원래 다른 궤적을 걷고 있었다면?")
            show_naive = st.toggle("대조군 숨기기 (경영진 시야)", value=False, key="did_naive_toggle")

            if show_naive:
                st.warning("비교 대상 없이 보면 자연 증가분이 보이지 않습니다.")
            elif abs(manip) > 6:
                st.error(f"사전 격차가 {abs(manip)}점 이상 -- 두 그룹이 원래 달랐다면 DiD가 부적절합니다.")
            else:
                st.info("사전 격차가 작음 -- 하지만 2개 시점만으로는 '추세'가 같았는지 알 수 없습니다. Event Study 탭에서 확인하세요.")

        with col_chart:
            result_m = analyze_did(df, manip)
            if show_naive:
                fig = plot_did_naive(result_m)
            else:
                fig = plot_did_full(result_m)
            show_fig(fig)

        result_m = analyze_did(df, manip)
        c1, c2, c3 = st.columns(3)
        c1.metric("DiD 추정치", f"{result_m['did_estimate']:.1f}점")
        c2.metric("사전 격차", f"{result_m['pre_gap']:.1f}점")
        c3.metric("사전 격차 판정", "작음 (8점 이내)" if result_m["trend_ok"] else "큼 (8점 초과)")

        st.markdown("""
**확인해볼 것:**
1. 대조군의 과거 실적을 조작하면 DiD 추정치가 어떻게 변하나요? 몇 점 차이부터 결과를 의심해야 하나요?
2. 대조군을 숨기면 경영진은 어떤 숫자를 보게 되나요? 그 숫자와 DiD 추정치의 차이는 무엇 때문인가요?
""")

    with tab_event:
        st.markdown("""
단순 전후 비교(2개 시점)는 **과거에 정말 평행했는지** 확인할 수 없습니다.
6개 분기(Q1~Q6) 데이터를 시점별로 펼쳐서 직접 확인해봅시다.
""")

        trend_bias = st.slider("처치군 사전 성장률 (Trend Bias)", -1.5, 1.5, 0.0, 0.1,
                               key="did_trend_bias",
                               help="0이면 평행추세 유지, 0이 아니면 처치군이 원래 다른 궤적")

        panel_df = generate_did_panel(trend_bias)

        col_ts, col_es = st.columns(2)
        with col_ts:
            fig_ts = plot_event_study_timeseries(panel_df)
            show_fig(fig_ts)
            st.caption("Q1~Q3 구간에서 두 선의 기울기가 같은지 확인하세요.")

        with col_es:
            fig_es, pre_dev = plot_event_study_coefficients(panel_df)
            show_fig(fig_es)
            st.caption("도입 전(Q1, Q2)의 효과가 0에 가까워야 분석이 유효합니다.")

        if pre_dev > 0.5:
            st.error(f"검증 실패: 사전 트렌드 차이({pre_dev:.2f})가 큽니다. 단순 DiD 결과를 신뢰할 수 없습니다.")
        else:
            st.success(f"검증 통과: 사전 트렌드가 평행합니다 (편차: {pre_dev:.2f}). DiD 결과를 신뢰할 수 있습니다.")

        st.markdown("""
**확인해볼 것:**
1. Trend Bias를 0.5 이상으로 올리면 Event Study 그래프가 어떻게 변하나요?
2. 도입 전 계수가 0에서 벗어나면, 단순 전후 비교의 DiD 추정치를 믿을 수 있나요?
""")

    if phase < 3:
        note = st.text_area("발견한 내용을 정리하세요 (최소 2문장):",
                            value=st.session_state.did_stress_note,
                            key="did_stress_input", height=100,
                            placeholder="예: 대조군의 과거 실적을 7점 이상 조작하면 평행추세가 깨지고...")
        st.session_state.did_stress_note = note

        if len(note.strip()) >= 20:
            if st.button("의사결정 보고서 작성으로 ->"):
                st.session_state.did_phase = 3
                st.rerun()
        else:
            st.caption("20자 이상 입력하면 다음 단계로 진행할 수 있습니다.")
        return

    # Phase 4
    st.divider()
    st.header("4단계: 경영진 보고서 작성")

    st.info(f"HR 임원 주장: \"재택근무 도입 후 {result_base['treated_delta']:.1f}점 상승, 전사 확대 추진\"")

    facts = st.text_area("분석으로 밝혀진 사실을 정리하세요:",
                         value=st.session_state.did_report_facts,
                         key="did_facts_input", height=100)
    st.session_state.did_report_facts = facts

    decision = st.radio("최종 권고:", [
        "전사 확대 추진",
        "조건부 확대 (추가 검증 후)",
        "현행 유지",
        "시범 축소 또는 철회"
    ], index=None, key="did_decision_radio")
    st.session_state.did_report_decision = decision or ""

    limits = st.text_area("이 분석의 한계점은?",
                          value=st.session_state.did_report_limits,
                          key="did_limits_input", height=80)
    st.session_state.did_report_limits = limits

    can_complete = len(facts.strip()) >= 10 and decision is not None and len(limits.strip()) >= 10

    if can_complete:
        report_md = f"""# 재택근무 도입 성과 평가 -- 분석 보고서
작성일: {datetime.datetime.now().strftime("%Y-%m-%d %H:%M")}

## 정량적 분석 요약
- 재택근무 부서 변화: +{result_base['treated_delta']:.1f}점
- 대조군(전출근) 변화: +{result_base['control_delta']:.1f}점
- DiD 순수 효과: +{result_base['did_estimate']:.1f}점
- 평행추세: {"유지" if result_base["trend_ok"] else "위반 의심"}

## 스트레스 테스트 발견사항
{st.session_state.did_stress_note}

## 분석으로 밝혀진 사실
{facts}

## 최종 권고
{decision}

## 분석의 한계점
{limits}
"""
        col_dl, col_done = st.columns(2)
        with col_dl:
            st.download_button("보고서 다운로드 (Markdown)", data=report_md,
                               file_name="did_report.md", mime="text/markdown",
                               use_container_width=True)
        with col_done:
            if not st.session_state.did_done:
                if st.button("이 시나리오 완료", use_container_width=True, type="primary"):
                    st.session_state.did_done = True
                    st.session_state.did_phase = 4
                    st.rerun()
            else:
                st.success("완료됨")
    else:
        st.caption("모든 항목을 작성하면 완료할 수 있습니다.")


# ===================================================================
# RDD 시나리오
# ===================================================================
def render_rdd():
    st.title("인센티브 제도의 실효성 검증")
    df = load_csv("rdd_incentive.csv")
    if df is None:
        st.error("rdd_incentive.csv를 찾을 수 없습니다.")
        return

    phase = st.session_state.rdd_phase

    # Phase 1
    st.header("1단계: 영업 본부장의 보고")
    st.markdown("""
영업본부는 분기 매출 1억 원을 달성한 직원에게 특별 인센티브를 지급하고 있습니다.
영업 본부장이 아래 데이터를 경영회의에 가져왔습니다.
""")

    fig, naive_diff = plot_rdd_naive(df)
    show_fig(fig)
    st.markdown(f"영업 본부장: \"인센티브를 받은 직원들이 다음 분기에도 **+{naive_diff:.1f}점** 더 높습니다. 제도를 유지합시다.\"")

    if phase < 1:
        st.divider()
        st.markdown("**이 차이가 인센티브 효과라고 볼 수 있나요?**")
        ans = st.radio("판단하세요:", [
            "인센티브 효과다 -- 받은 사람이 확실히 잘했다",
            "판단할 수 없다 -- 원래 잘하는 사람이 인센티브도 받은 것일 수 있다"
        ], index=None, key="rdd_trap_radio")

        if ans is not None:
            if "효과다" in ans:
                st.warning("인센티브를 받은 사람은 애초에 매출 1억을 넘긴 에이스들입니다. 원래 실력이 좋았을 가능성은요?")
                if st.button("기준선 근처를 자세히 보겠습니다 ->"):
                    st.session_state.rdd_phase = 1
                    st.rerun()
            else:
                st.success("좋은 판단입니다. 능력 차이와 인센티브 효과를 분리해야 합니다.")
                if st.button("다음 단계로 ->"):
                    st.session_state.rdd_phase = 1
                    st.rerun()
        return

    # Phase 2
    st.divider()
    st.header("2단계: 기준선 근처만 비교하면")

    result_10 = analyze_rdd(df, cutoff=100, bandwidth=10)

    st.markdown(f"""
기준선(1억) 바로 위와 아래 직원들은 **실력이 거의 같습니다.**
매출 9,900만 원과 1억 100만 원의 차이는 사실상 운입니다.
이 좁은 범위에서만 비교하면, 순수한 인센티브 효과를 추정할 수 있습니다.
""")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**전체 비교 (편향 포함)**")
        fig, _ = plot_rdd_naive(df)
        show_fig(fig)
        st.markdown(f"차이: +{naive_diff:.1f}점")
    with col_b:
        st.markdown("**기준선 +-10 비교 (RDD)**")
        fig = plot_rdd_full(df, result_10)
        show_fig(fig)
        st.markdown(f"순수 효과: +{result_10['jump']:.1f}점")

    st.markdown(f"""
**전체 비교**: +{naive_diff:.1f}점 (능력 차이 + 인센티브 효과가 섞여 있음)

**기준선 +-10 비교**: +{result_10['jump']:.1f}점 (거의 같은 실력인 사람끼리 비교한 순수 효과)
""")

    if phase < 2:
        st.divider()
        ans2 = st.radio("기준선 근처만 비교하는 이유는?", [
            "데이터가 기준선 근처에 가장 많기 때문에",
            "기준선 바로 위/아래 사람들은 능력이 거의 같아서, 인센티브 여부만 다르기 때문에",
            "기준선에서 멀어지면 측정 오차가 커지기 때문에",
        ], index=None, key="rdd_disc_radio")

        if ans2 is not None:
            if "능력이 거의 같아서" in ans2:
                st.success("정답입니다. 이것이 RDD(회귀불연속설계)의 핵심 논리입니다.")
                if st.button("스트레스 테스트로 ->"):
                    st.session_state.rdd_phase = 2
                    st.rerun()
            else:
                st.error("다시 생각해보세요. 매출 9,900만과 1억 100만 직원의 본질적 차이는 얼마나 될까요?")
        return

    # Phase 3
    st.divider()
    st.header("3단계: 분석 창(Bandwidth)에 따른 결과 변화")

    col_ctrl, col_chart = st.columns([1, 2])

    with col_ctrl:
        st.markdown("#### 조건 변경")
        bw = st.slider("분석 창 (Bandwidth)", 5, 50, 15, 5, key="rdd_bw",
                       help="기준선 전후 몇 백만원까지 포함할지")
        cutoff_adj = st.slider("기준선 위치", 80, 120, 100, 5, key="rdd_cutoff",
                               help="기준선이 다른 곳에 있었다면?")

        if bw <= 10:
            st.success("좁은 창: 동질적 비교, 높은 내적 타당성")
        elif bw >= 40:
            st.warning("넓은 창: 이질적 집단 포함, 편향 유입 가능")
        else:
            st.info("적정 범위")

    with col_chart:
        result_m = analyze_rdd(df, cutoff=cutoff_adj, bandwidth=bw)
        fig = plot_rdd_full(df, result_m)
        show_fig(fig)

    c1, c2, c3 = st.columns(3)
    c1.metric("추정 효과", f"{result_m['jump']:.1f}점")
    c2.metric("분석 대상 수", f"{result_m['n_below'] + result_m['n_above']}명")
    c3.metric("기준선", f"{cutoff_adj}백만")

    st.markdown("""
**확인해볼 것:**
1. Bandwidth를 5까지 줄이면 효과 크기가 어떻게 변하나요? 50까지 늘리면?
2. 기준선을 90이나 110으로 옮기면 "효과"가 나타나나요? (나타나면 안 됩니다)
""")

    if phase < 3:
        note = st.text_area("발견한 내용을 정리하세요 (최소 2문장):",
                            value=st.session_state.rdd_stress_note,
                            key="rdd_stress_input", height=100,
                            placeholder="예: Bandwidth를 줄이면 효과가 약해지지만...")
        st.session_state.rdd_stress_note = note

        if len(note.strip()) >= 20:
            if st.button("의사결정 보고서 작성으로 ->"):
                st.session_state.rdd_phase = 3
                st.rerun()
        else:
            st.caption("20자 이상 입력하면 다음 단계로 진행할 수 있습니다.")
        return

    # Phase 4
    st.divider()
    st.header("4단계: 경영진 보고서 작성")

    result_base_rdd = analyze_rdd(df, 100, 15)
    st.info(f"영업 본부장 주장: \"인센티브 수령자가 +{naive_diff:.1f}점 높다. 제도 유지.\"")

    facts = st.text_area("분석으로 밝혀진 사실:",
                         value=st.session_state.rdd_report_facts,
                         key="rdd_facts_input", height=100)
    st.session_state.rdd_report_facts = facts

    decision = st.radio("최종 권고:", [
        "현행 제도 유지",
        "기준선 또는 인센티브 금액 조정",
        "제도 전면 재설계",
        "제도 폐지"
    ], index=None, key="rdd_decision_radio")
    st.session_state.rdd_report_decision = decision or ""

    limits = st.text_area("이 분석의 한계점은?",
                          value=st.session_state.rdd_report_limits,
                          key="rdd_limits_input", height=80)
    st.session_state.rdd_report_limits = limits

    can_complete = len(facts.strip()) >= 10 and decision is not None and len(limits.strip()) >= 10

    if can_complete:
        report_md = f"""# 인센티브 제도 실효성 검증 -- 분석 보고서
작성일: {datetime.datetime.now().strftime("%Y-%m-%d %H:%M")}

## 정량적 분석 요약
- 전체 비교 (naive): +{naive_diff:.1f}점
- RDD 추정 순수 효과 (BW=15): +{result_base_rdd['jump']:.1f}점
- 분석 대상: {result_base_rdd['n_below'] + result_base_rdd['n_above']}명

## 스트레스 테스트 발견사항
{st.session_state.rdd_stress_note}

## 분석으로 밝혀진 사실
{facts}

## 최종 권고
{decision}

## 분석의 한계점
{limits}
"""
        col_dl, col_done = st.columns(2)
        with col_dl:
            st.download_button("보고서 다운로드 (Markdown)", data=report_md,
                               file_name="rdd_report.md", mime="text/markdown",
                               use_container_width=True)
        with col_done:
            if not st.session_state.rdd_done:
                if st.button("이 시나리오 완료", use_container_width=True, type="primary"):
                    st.session_state.rdd_done = True
                    st.session_state.rdd_phase = 4
                    st.rerun()
            else:
                st.success("완료됨")
    else:
        st.caption("모든 항목을 작성하면 완료할 수 있습니다.")


# ===================================================================
# Matching 시나리오
# ===================================================================
def render_matching():
    st.title("리더십 교육의 ROI 분석")
    df = load_csv("matching_training.csv")
    if df is None:
        st.error("matching_training.csv를 찾을 수 없습니다.")
        return

    phase = st.session_state.mtc_phase

    # Phase 1
    st.header("1단계: 교육 담당자의 보고")
    st.markdown("""
인사팀이 자발적 신청을 받아 리더십 교육 프로그램을 운영했습니다.
교육 담당자가 연말 인사평가 결과를 분석해서 보고합니다.
""")

    fig, naive_diff = plot_matching_naive(df)
    show_fig(fig)
    st.markdown(f"교육 담당자: \"이수자가 미이수자보다 **+{naive_diff:.1f}점** 높습니다. 교육 예산 증액을 건의합니다.\"")

    if phase < 1:
        st.divider()
        st.markdown(f"**이 {naive_diff:.1f}점 차이를 교육 효과로 보고해도 되나요?**")
        ans = st.radio("판단하세요:", [
            "보고해도 된다 -- 이수자가 확실히 높다",
            "보고하면 안 된다 -- 자발적 신청자는 원래 의욕이 높은 사람들이다"
        ], index=None, key="mtc_trap_radio")

        if ans is not None:
            if "보고해도" in ans:
                st.warning("자발적으로 주말 교육을 신청할 정도의 사람이라면, 교육 없이도 고과가 높았을 가능성은 없나요?")
                if st.button("참여자의 사전 특성을 확인하겠습니다 ->"):
                    st.session_state.mtc_phase = 1
                    st.rerun()
            else:
                st.success("좋은 판단입니다. 선택 편향을 확인해보겠습니다.")
                if st.button("다음 단계로 ->"):
                    st.session_state.mtc_phase = 1
                    st.rerun()
        return

    # Phase 2
    st.divider()
    st.header("2단계: 사전 특성을 비교하면")

    yes_df = df[df["participated"] == 1]
    no_df = df[df["participated"] == 0]
    compare = pd.DataFrame({
        "이수자 평균": [yes_df["tenure"].mean(), yes_df["grade"].mean(),
                     yes_df["prior_eval"].mean(), yes_df["team_size"].mean()],
        "미이수자 평균": [no_df["tenure"].mean(), no_df["grade"].mean(),
                      no_df["prior_eval"].mean(), no_df["team_size"].mean()],
    }, index=["근속연수", "직급", "이전 인사평가", "부서 규모"])
    compare["차이"] = compare["이수자 평균"] - compare["미이수자 평균"]

    st.markdown("**교육 참여 전, 두 그룹은 이미 달랐습니다:**")
    st.dataframe(compare.style.format("{:.1f}"), use_container_width=True)

    st.markdown("이수자들은 이미 **근속연수가 길고, 직급이 높고, 이전 평가도 높았습니다.** 사과와 오렌지를 비교하고 있는 셈입니다.")

    all_covs = ["tenure", "grade", "prior_eval", "team_size"]
    result_full = analyze_matching(df, all_covs)

    st.markdown(f"""
비슷한 조건의 미이수자를 찾아 1:1로 짝지어 비교하면:

- 겉보기 차이: **+{result_full['naive_diff']:.1f}점** (편향 포함)
- 선택 편향: **{result_full['selection_bias']:.1f}점** (거품)
- **순수 교육 효과: +{result_full['att']:.1f}점**
""")

    fig = plot_matching_bias_decomposition(result_full)
    if fig:
        show_fig(fig)

    if phase < 2:
        st.divider()
        ans2 = st.radio("선택 편향이 발생한 이유는?", [
            "교육 프로그램의 품질이 낮아서",
            "자발적 참여라서, 원래 의욕과 능력이 높은 사람이 신청했기 때문에",
            "미이수자들이 교육을 받지 못해 동기가 떨어졌기 때문에",
        ], index=None, key="mtc_disc_radio")

        if ans2 is not None:
            if "자발적" in ans2:
                st.success("정답입니다. 이것이 성향점수 매칭(PSM)으로 교정하려는 '선택 편향'입니다.")
                if st.button("스트레스 테스트로 ->"):
                    st.session_state.mtc_phase = 2
                    st.rerun()
            else:
                st.error("다시 생각해보세요. '자발적 신청'이라는 점이 핵심입니다.")
        return

    # Phase 3
    st.divider()
    st.header("3단계: 어떤 변수가 가장 큰 편향을 만드나?")
    st.markdown("통제 변수를 켜고 끄면서, 어떤 요인이 가장 큰 선택 편향을 유발하는지 추적하세요.")

    var_map = {"근속연수": "tenure", "직급": "grade", "이전 인사평가": "prior_eval", "부서 규모": "team_size"}

    col_ctrl, col_chart = st.columns([1, 2])

    with col_ctrl:
        st.markdown("#### 통제 변수 선택")
        selected = []
        for kor, eng in var_map.items():
            if st.checkbox(kor, value=True, key=f"mtc_cov_{eng}"):
                selected.append(eng)

        if not selected:
            st.error("통제 변수 없음: 단순 비교 상태")
        elif "prior_eval" not in selected:
            st.warning("이전 인사평가를 빼면 능력 차이가 교육 효과에 섞입니다.")

    with col_chart:
        result_m = analyze_matching(df, selected)
        fig = plot_matching_result(result_m)
        show_fig(fig)

    if result_m.get("att") is not None:
        c1, c2, c3 = st.columns(3)
        c1.metric("겉보기 차이", f"{result_m['naive_diff']:.1f}점")
        c2.metric("선택 편향", f"{result_m['selection_bias']:.1f}점")
        c3.metric("순수 효과 (ATT)", f"{result_m['att']:.1f}점")

    st.markdown("""
**확인해볼 것:**
1. "이전 인사평가"를 통제에서 빼면 추정 효과가 얼마나 올라가나요?
2. "부서 규모"만 남기면? 편향이 충분히 제거되나요?
3. Love Plot에서 모든 변수의 SMD가 0.1 아래로 내려가는 조합을 찾으세요.
""")

    if phase < 3:
        note = st.text_area("발견한 내용을 정리하세요 (최소 2문장):",
                            value=st.session_state.mtc_stress_note,
                            key="mtc_stress_input", height=100,
                            placeholder="예: prior_eval을 빼면 ATT가 크게 올라가는데...")
        st.session_state.mtc_stress_note = note

        if len(note.strip()) >= 20:
            if st.button("의사결정 보고서 작성으로 ->"):
                st.session_state.mtc_phase = 3
                st.rerun()
        else:
            st.caption("20자 이상 입력하면 다음 단계로 진행할 수 있습니다.")
        return

    # Phase 4
    st.divider()
    st.header("4단계: 경영진 보고서 작성")

    st.info(f"교육 담당자 주장: \"이수자가 +{result_full['naive_diff']:.1f}점 높다. 예산 증액.\"")

    facts = st.text_area("분석으로 밝혀진 사실:",
                         value=st.session_state.mtc_report_facts,
                         key="mtc_facts_input", height=100)
    st.session_state.mtc_report_facts = facts

    decision = st.radio("최종 권고:", [
        "교육 예산 증액",
        "현행 예산 유지 (효과는 있으나 제한적)",
        "대상자 선정 방식 변경 (자발적 -> 지정)",
        "프로그램 재설계 필요"
    ], index=None, key="mtc_decision_radio")
    st.session_state.mtc_report_decision = decision or ""

    limits = st.text_area("이 분석의 한계점은?",
                          value=st.session_state.mtc_report_limits,
                          key="mtc_limits_input", height=80)
    st.session_state.mtc_report_limits = limits

    can_complete = len(facts.strip()) >= 10 and decision is not None and len(limits.strip()) >= 10

    if can_complete:
        report_md = f"""# 리더십 교육 ROI 분석 -- 분석 보고서
작성일: {datetime.datetime.now().strftime("%Y-%m-%d %H:%M")}

## 정량적 분석 요약
- 단순 비교 (naive): +{result_full['naive_diff']:.1f}점
- 선택 편향: {result_full['selection_bias']:.1f}점
- 순수 교육 효과 (ATT): +{result_full['att']:.1f}점

## 스트레스 테스트 발견사항
{st.session_state.mtc_stress_note}

## 분석으로 밝혀진 사실
{facts}

## 최종 권고
{decision}

## 분석의 한계점
{limits}
"""
        col_dl, col_done = st.columns(2)
        with col_dl:
            st.download_button("보고서 다운로드 (Markdown)", data=report_md,
                               file_name="matching_report.md", mime="text/markdown",
                               use_container_width=True)
        with col_done:
            if not st.session_state.mtc_done:
                if st.button("이 시나리오 완료", use_container_width=True, type="primary"):
                    st.session_state.mtc_done = True
                    st.session_state.mtc_phase = 4
                    st.rerun()
            else:
                st.success("완료됨")
    else:
        st.caption("모든 항목을 작성하면 완료할 수 있습니다.")


# ===================================================================
# 바이브 코딩 챌린지
# ===================================================================
def render_vibe_coding():
    st.title("바이브 코딩 챌린지")
    st.markdown("""
시나리오 2개를 완료했으니, 이제 이 앱 자체를 수정해볼 차례입니다.
각 프롬프트는 **실습에서 배운 핵심 개념을 코드로 구현**하는 과제입니다.

**방법:**
1. 아래 프롬프트를 복사해서 VS Code의 GitHub Copilot Chat (또는 Gemini)에 붙여넣기
2. AI가 생성한 코드를 `app.py`에 적용
3. 에러가 나면 에러 메시지를 복사해서 AI에게 "이 에러 고쳐줘"라고 보내기
""")

    st.header("DiD 확장")
    st.subheader("Level 1: 위약 검정 (Placebo Test)")
    st.markdown("**배우는 것:** 정책이 없는 시점에서도 '효과'가 나타나면, DiD 결과를 신뢰할 수 없습니다.")
    st.code("""app.py의 render_did 함수의 Phase 3에 "위약 검정" 기능을 추가해줘.

did_wfh.csv 데이터에서 실제 정책 도입 전(pre 기간) 데이터만 가지고,
"만약 도입 전 중간 시점에 정책이 있었다면"을 시뮬레이션하는 거야.

구체적으로:
1. pre 기간 데이터를 절반으로 나눠서 가짜 "전/후"를 만들어
2. 이 가짜 데이터로 DiD를 계산해
3. 결과를 "위약 DiD 추정치: X점 (0에 가까워야 정상)" 형식으로 출력해
4. 실제 DiD 추정치와 나란히 비교하는 막대 그래프를 그려줘

핵심: 위약 DiD가 0에 가깝지 않으면, 원래 DiD 결과도 의심해야 한다.""", language="text")

    st.subheader("Level 2: 부트스트랩 신뢰구간")
    st.markdown("**배우는 것:** 추정치 하나만으로는 불확실성을 모릅니다. 샘플을 반복 추출하면 추정치의 분포를 알 수 있습니다.")
    st.code("""analyze_did 함수를 수정해서 DiD 추정치의 95% 신뢰구간을 계산해줘.

방법:
1. did_wfh.csv의 부서(dept)를 단위로 복원추출(bootstrap)을 500번 반복
2. 매번 DiD를 계산해서 리스트에 저장
3. 2.5번째/97.5번째 백분위수를 신뢰구간으로 출력
4. 부트스트랩 분포를 히스토그램으로 그리고, 신뢰구간을 수직선으로 표시

화면에 "DiD 추정치: 7.2점 (95% CI: [4.1, 10.3])" 형식으로 출력해줘.
신뢰구간이 0을 포함하면 "통계적으로 유의하지 않음"이라고 경고해줘.""", language="text")

    st.divider()

    st.header("RDD 확장")
    st.subheader("Level 1: 조작 검정 (McCrary Test)")
    st.markdown("**배우는 것:** 기준선 근처에 사람이 비정상적으로 몰려 있으면, 기준을 알고 행동을 조작한 것이므로 RDD가 무효입니다.")
    st.code("""RDD Phase 3에 "조작 검정" 탭을 추가해줘.

기준선(cutoff) 근처에서 데이터 밀도가 불연속적으로 변하는지 검사하는 거야.

구체적으로:
1. quarterly_sales를 5단위 구간(bin)으로 나눠서 히스토그램을 그려
2. 기준선(100) 위치에 빨간 수직선을 표시해
3. 기준선 바로 아래 구간(95-100)과 바로 위 구간(100-105)의 빈도를 비교해
4. "기준선 아래: N명, 기준선 위: M명" 출력
5. 비율이 1.5배 이상 차이 나면 "조작 가능성 경고" 메시지 출력

핵심: 직원들이 '1억 넘기면 보너스'를 알고 막판에 매출을 밀어넣었다면,
기준선 바로 위에 사람이 비정상적으로 많을 것이다.""", language="text")

    st.subheader("Level 2: 다항식 차수 민감도 분석")
    st.markdown("**배우는 것:** 회귀선의 모양(직선 vs 곡선)에 따라 기준선에서의 점프 크기가 달라집니다.")
    st.code("""RDD Phase 3의 그래프에서 회귀선의 차수를 선택할 수 있게 해줘.

구체적으로:
1. "회귀선 차수" 라디오 버튼을 추가 (1차=직선, 2차=곡선, 3차)
2. plot_rdd_full 함수의 np.polyfit에서 차수를 파라미터로 받게 수정
3. 차수별로 추정된 "점프" 크기를 표로 정리해서 보여줘
4. 차수에 따라 결과가 크게 달라지면 "모형 선택에 민감함 — 주의 필요" 경고

핵심: 1차와 2차에서 결과가 비슷하면 강건한 결과, 크게 다르면 불안정.""", language="text")

    st.divider()

    st.header("Matching 확장")
    st.subheader("Level 1: 숨겨진 편향 민감도 분석")
    st.markdown("**배우는 것:** 관측하지 못한 변수가 있다면, 매칭 결과가 얼마나 뒤집힐 수 있는지 확인해야 합니다.")
    st.code("""Matching Phase 3에 "숨겨진 편향 시뮬레이션" 기능을 추가해줘.

관측되지 않은 변수(예: '개인 동기')가 있다고 가정하고,
이 변수가 결과에 미치는 영향이 커질수록 ATT가 어떻게 변하는지 보여줘.

구체적으로:
1. "숨겨진 편향 크기" 슬라이더 (0~5점)를 추가
2. 이수자의 post_performance에서 슬라이더 값만큼 빼서 "편향 제거 후 ATT"를 계산
3. 편향 크기별 ATT를 꺾은선 그래프로 그려
4. ATT가 0 이하로 떨어지는 편향 크기를 "전복점"으로 표시
5. "숨겨진 편향이 X점 이상이면 교육 효과가 사라진다" 메시지 출력

핵심: 전복점이 작으면 결과가 취약하고, 크면 결과가 강건하다.""", language="text")

    st.subheader("Level 2: 캘리퍼 매칭")
    st.markdown("**배우는 것:** 너무 다른 사람끼리 억지로 짝짓는 것을 방지하면 매칭 품질이 올라갑니다.")
    st.code("""analyze_matching 함수에 caliper(최대 매칭 거리) 파라미터를 추가해줘.

구체적으로:
1. "최대 매칭 거리 (caliper)" 슬라이더를 추가 (0.01 ~ 0.5, 기본값 0.2)
2. PS 차이가 caliper보다 큰 짝은 매칭에서 제외
3. 매칭된 쌍 수와 제외된 쌍 수를 표시
4. caliper 값에 따른 ATT 변화를 꺾은선 그래프로 보여줘
5. caliper가 너무 작으면 "매칭된 표본이 적어 추정이 불안정" 경고

핵심: caliper를 줄이면 비교 품질이 올라가지만 표본이 줄어드는 trade-off.""", language="text")

    st.divider()
    st.markdown("""
**에러가 나면?** 터미널의 빨간 에러 메시지를 복사해서 AI에게 "이 에러 고쳐줘"라고 보내세요.

**Level 2까지 성공했다면?** 본인이 원하는 기능을 자유롭게 추가해보세요.
""")


# ===================================================================
# 통합 보고서 생성
# ===================================================================
def build_combined_report():
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    parts = [f"# 인과추론 실습 통합 보고서\n작성일: {now}\n"]

    if st.session_state.did_done:
        parts.append(f"""
---
## 1. 재택근무 도입 성과 평가 (DiD)

### 스트레스 테스트 발견사항
{st.session_state.did_stress_note}

### 분석으로 밝혀진 사실
{st.session_state.did_report_facts}

### 최종 권고
{st.session_state.did_report_decision}

### 분석의 한계점
{st.session_state.did_report_limits}
""")

    if st.session_state.rdd_done:
        parts.append(f"""
---
## 2. 인센티브 제도 실효성 검증 (RDD)

### 스트레스 테스트 발견사항
{st.session_state.rdd_stress_note}

### 분석으로 밝혀진 사실
{st.session_state.rdd_report_facts}

### 최종 권고
{st.session_state.rdd_report_decision}

### 분석의 한계점
{st.session_state.rdd_report_limits}
""")

    if st.session_state.mtc_done:
        parts.append(f"""
---
## 3. 리더십 교육 ROI 분석 (Matching)

### 스트레스 테스트 발견사항
{st.session_state.mtc_stress_note}

### 분석으로 밝혀진 사실
{st.session_state.mtc_report_facts}

### 최종 권고
{st.session_state.mtc_report_decision}

### 분석의 한계점
{st.session_state.mtc_report_limits}
""")

    return "\n".join(parts)


# ===================================================================
# 메인
# ===================================================================
def main():
    st.set_page_config(page_title="인과추론 실습", layout="wide")
    init_state()
    render_sidebar()

    page = st.session_state.page
    if page == "home":
        render_home()
    elif page == "demo":
        render_demo()
    elif page == "did":
        render_did()
    elif page == "rdd":
        render_rdd()
    elif page == "matching":
        render_matching()
    elif page == "vibe":
        render_vibe_coding()
    else:
        render_home()


if __name__ == "__main__":
    main()
