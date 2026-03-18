from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


REQUIRED_COLUMNS = [
    "No",
    "연월",
    "품목",
    "수출국",
    "수량(EA)",
    "단가(USD)",
    "금액(USD)",
    "전월비(%)",
    "결제조건",
    "Incoterms",
    "담당자",
    "비고",
]

POSITIVE_NOTE_KEYWORDS = ["신규 바이어", "단가 인상", "재주문", "시즌 수요"]
NEGATIVE_NOTE_KEYWORDS = ["물량 감소", "단가 하락", "클레임", "재고 부담"]


st.set_page_config(
    page_title="수출 실적 분석 대시보드",
    page_icon="📦",
    layout="wide",
)


def normalize_text(value: object) -> str:
    """비교와 검색을 위한 문자열 정규화."""

    if pd.isna(value):
        return ""
    return str(value).strip()


def detect_header_row_from_preview(preview: pd.DataFrame) -> int | None:
    """미리 읽은 표에서 실제 헤더가 있는 행을 찾는다."""

    best_row: int | None = None
    best_score = 0
    required_set = set(REQUIRED_COLUMNS)

    for idx in range(len(preview.index)):
        row_values = [normalize_text(value) for value in preview.iloc[idx].tolist()]
        score = sum(1 for value in row_values if value in required_set)
        if score > best_score:
            best_score = score
            best_row = idx

    if best_score >= 4:
        return best_row
    return None


def read_csv_with_fallback(payload: bytes) -> pd.DataFrame:
    """CSV 파일을 인코딩과 헤더 후보를 바꿔가며 읽는다."""

    encodings = ["utf-8-sig", "cp949"]
    header_candidates = [0, 1, 2]

    for encoding in encodings:
        try:
            text = payload.decode(encoding)
        except UnicodeDecodeError:
            continue

        for header_row in header_candidates:
            try:
                frame = pd.read_csv(
                    io.StringIO(text),
                    header=header_row,
                    engine="python",
                    sep=None,
                )
            except Exception:
                continue

            cleaned = standardize_columns(frame)
            if has_required_columns(cleaned):
                return cleaned

    raise ValueError("CSV 파일에서 필수 컬럼을 찾지 못했습니다.")


def read_excel_with_fallback(payload: bytes) -> pd.DataFrame:
    """Excel 파일을 헤더 후보를 바꿔가며 읽는다."""

    excel_file = pd.ExcelFile(io.BytesIO(payload))
    sheet_name = excel_file.sheet_names[0]

    preview = pd.read_excel(io.BytesIO(payload), sheet_name=sheet_name, header=None, nrows=8)
    detected_header = detect_header_row_from_preview(preview)
    header_candidates = [detected_header] if detected_header is not None else []
    header_candidates.extend([0, 1, 2])

    seen_rows: set[int] = set()
    for header_row in header_candidates:
        if header_row in seen_rows:
            continue
        seen_rows.add(header_row)

        try:
            frame = pd.read_excel(io.BytesIO(payload), sheet_name=sheet_name, header=header_row)
        except Exception:
            continue

        cleaned = standardize_columns(frame)
        if has_required_columns(cleaned):
            return cleaned

    raise ValueError("Excel 파일에서 필수 컬럼을 찾지 못했습니다.")


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """컬럼명을 정리하고 완전히 비어 있는 열을 제거한다."""

    frame = df.copy()
    frame.columns = [normalize_text(column).replace("\ufeff", "") for column in frame.columns]
    frame = frame.dropna(axis=1, how="all")
    return frame


def has_required_columns(df: pd.DataFrame) -> bool:
    """필수 컬럼이 모두 있는지 확인한다."""

    return set(REQUIRED_COLUMNS).issubset(set(df.columns))


def load_data_from_upload(uploaded_file: st.runtime.uploaded_file_manager.UploadedFile) -> pd.DataFrame:
    """업로드한 파일을 읽어 원본 표를 반환한다."""

    file_name = uploaded_file.name.lower()
    payload = uploaded_file.getvalue()

    if file_name.endswith(".csv"):
        return read_csv_with_fallback(payload)

    if file_name.endswith(".xlsx") or file_name.endswith(".xls"):
        return read_excel_with_fallback(payload)

    raise ValueError("CSV 또는 Excel 파일만 업로드할 수 있습니다.")


def load_default_sample() -> pd.DataFrame | None:
    """현재 폴더의 예제 파일을 자동으로 불러온다."""

    sample_files = sorted(Path(__file__).resolve().parent.glob("*.xlsx"))
    if not sample_files:
        return None

    with open(sample_files[0], "rb") as file_handle:
        payload = file_handle.read()
    return read_excel_with_fallback(payload)


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """분석에 필요한 형식으로 데이터 타입을 정리한다."""

    frame = df.copy()
    frame = frame.loc[:, REQUIRED_COLUMNS].copy()

    # 텍스트는 공백과 결측치를 정리해 이후 필터링과 문구 분석이 안정적으로 동작하게 한다.
    text_columns = ["연월", "품목", "수출국", "결제조건", "Incoterms", "담당자", "비고"]
    for column in text_columns:
        frame[column] = frame[column].fillna("").map(normalize_text)

    # 비어 있는 주요 식별 텍스트는 보기 좋은 기본값으로 채운다.
    for column in ["품목", "수출국", "결제조건", "Incoterms", "담당자"]:
        frame[column] = frame[column].replace("", "미기재")

    # 숫자형 컬럼은 안전하게 변환하고, 읽기 실패 값은 NaN으로 둔다.
    numeric_columns = ["No", "수량(EA)", "단가(USD)", "금액(USD)", "전월비(%)"]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    # 금액이 비어 있지만 수량과 단가가 있는 경우를 대비해 보정한다.
    amount_missing = frame["금액(USD)"].isna() & frame["수량(EA)"].notna() & frame["단가(USD)"].notna()
    frame.loc[amount_missing, "금액(USD)"] = frame.loc[amount_missing, "수량(EA)"] * frame.loc[amount_missing, "단가(USD)"]

    # 연월은 월 단위 날짜로 변환하고, 파생 컬럼을 만들어 필터링과 정렬에 사용한다.
    frame["연월_dt"] = pd.to_datetime(frame["연월"], format="%Y-%m", errors="coerce")
    frame = frame.dropna(subset=["연월_dt"]).copy()
    frame["연도"] = frame["연월_dt"].dt.year
    frame["월"] = frame["연월_dt"].dt.month
    frame["연월_label"] = frame["연월_dt"].dt.strftime("%Y-%m")

    # 무한값은 분석에 방해되므로 결측으로 바꾼다.
    frame = frame.replace([np.inf, -np.inf], np.nan)
    return frame


def filter_first_half(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """선택한 연도의 상반기 데이터만 반환한다."""

    return df.loc[(df["연도"] == year) & (df["월"] <= 6)].copy()


def format_currency(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{float(value):,.0f}"


def format_percent(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{float(value):+.1f}%"


def summarize_top_item_changes(df: pd.DataFrame) -> pd.DataFrame:
    """전월비 변동이 큰 품목을 찾는다."""

    rows: list[dict[str, object]] = []

    for item, group in df.groupby("품목", dropna=False):
        valid = group.dropna(subset=["전월비(%)"])
        if valid.empty:
            continue

        extreme_index = valid["전월비(%)"].abs().idxmax()
        extreme_row = valid.loc[extreme_index]
        extreme_value = float(extreme_row["전월비(%)"])
        rows.append(
            {
                "품목": normalize_text(item) or "미기재",
                "극값(%)": extreme_value,
                "극값월": normalize_text(extreme_row["연월_label"]),
                "평균전월비(%)": float(valid["전월비(%)"].mean()),
                "최대전월비(%)": float(valid["전월비(%)"].max()),
                "최소전월비(%)": float(valid["전월비(%)"].min()),
                "거래건수": int(valid.shape[0]),
            }
        )

    summary = pd.DataFrame(rows)
    if summary.empty:
        return summary

    summary["절대극값"] = summary["극값(%)"].abs()
    summary = summary.sort_values("절대극값", ascending=False).head(3).reset_index(drop=True)
    return summary


def build_monthly_country_pivot(df: pd.DataFrame) -> pd.DataFrame:
    """월별/국가별 금액 피벗을 만든다."""

    pivot = (
        df.groupby(["연월_dt", "수출국"], as_index=False)["금액(USD)"]
        .sum()
        .pivot(index="연월_dt", columns="수출국", values="금액(USD)")
        .sort_index()
    )
    return pivot.fillna(0.0)


def country_trend_metrics(monthly_series: pd.Series) -> dict[str, float | str | None]:
    """국가별 성장률과 추세값을 계산한다."""

    cleaned = monthly_series.fillna(0.0).astype(float)
    values = cleaned.to_numpy(dtype=float)
    x_axis = np.arange(len(values), dtype=float)

    slope = 0.0
    if len(values) >= 2:
        slope = float(np.polyfit(x_axis, values, 1)[0])

    positive_values = cleaned[cleaned > 0]
    growth_rate: float | None = None
    if len(positive_values) >= 2:
        first_value = float(positive_values.iloc[0])
        last_value = float(positive_values.iloc[-1])
        if first_value != 0:
            growth_rate = ((last_value - first_value) / first_value) * 100

    return {
        "slope": slope,
        "growth_rate": growth_rate,
        "start_value": float(positive_values.iloc[0]) if not positive_values.empty else None,
        "end_value": float(positive_values.iloc[-1]) if not positive_values.empty else None,
    }


def score_countries_for_recommendation(df: pd.DataFrame) -> pd.DataFrame:
    """상반기 데이터를 기반으로 하반기 추천 국가를 점수화한다."""

    rows: list[dict[str, object]] = []
    grouped = df.groupby("수출국", dropna=False)

    for country, group in grouped:
        country_name = normalize_text(country) or "미기재"
        total_amount = float(group["금액(USD)"].sum())
        monthly = group.groupby("연월_dt")["금액(USD)"].sum().sort_index()
        metrics = country_trend_metrics(monthly)

        note_text = " ".join(group["비고"].fillna("").map(normalize_text).tolist())
        positive_hits = sum(note_text.count(keyword) for keyword in POSITIVE_NOTE_KEYWORDS)
        negative_hits = sum(note_text.count(keyword) for keyword in NEGATIVE_NOTE_KEYWORDS)

        rows.append(
            {
                "국가": country_name,
                "누적금액(USD)": total_amount,
                "추세기울기": float(metrics["slope"]),
                "성장률(%)": metrics["growth_rate"],
                "긍정키워드": positive_hits,
                "부정키워드": negative_hits,
                "월데이터건수": int(monthly.shape[0]),
            }
        )

    score_df = pd.DataFrame(rows)
    if score_df.empty:
        return score_df

    # 규모, 성장, 텍스트 신호를 함께 반영한 간단한 로직 점수
    for column in ["누적금액(USD)", "추세기울기", "긍정키워드", "부정키워드"]:
        std = float(score_df[column].std(ddof=0))
        if std == 0:
            score_df[f"{column}_z"] = 0.0
        else:
            score_df[f"{column}_z"] = (score_df[column] - score_df[column].mean()) / std

    score_df["추천점수"] = (
        score_df["누적금액(USD)_z"] * 0.45
        + score_df["추세기울기_z"] * 0.30
        + score_df["긍정키워드_z"] * 0.25
        - score_df["부정키워드_z"] * 0.15
    )
    score_df = score_df.sort_values("추천점수", ascending=False).reset_index(drop=True)
    return score_df


def build_recommendation_report(score_df: pd.DataFrame) -> list[str]:
    """상위 추천 국가를 설명 문장으로 정리한다."""

    if score_df.empty:
        return ["추천할 국가를 만들 수 있는 데이터가 충분하지 않습니다."]

    top_two = score_df.head(2)
    report_lines: list[str] = []

    for rank, row in enumerate(
        top_two.loc[:, ["국가", "누적금액(USD)", "성장률(%)", "긍정키워드", "부정키워드", "추천점수"]].itertuples(index=False, name=None),
        start=1,
    ):
        country_name, total_amount, growth_rate, positive_hits, negative_hits, score_value = row
        growth_text = format_percent(growth_rate)
        if growth_rate is None or pd.isna(growth_rate):
            growth_text = "산출 불가"

        report_lines.append(
            f"{rank}. {country_name}: 상반기 누적 {format_currency(total_amount)} USD, "
            f"시작-종료월 성장률 {growth_text}, 긍정 키워드 {int(positive_hits)}건, "
            f"부정 키워드 {int(negative_hits)}건. 추천점수 {float(score_value):.2f}로 하반기 타겟 후보입니다."
        )

    return report_lines


def main() -> None:
    st.title("📦 수출 실적 분석 대시보드")
    st.caption("CSV 또는 Excel 파일을 업로드하면 상반기 실적을 자동으로 분석하고, 국가별 하반기 타겟을 추천합니다.")

    with st.sidebar:
        st.header("데이터 입력")
        uploaded_file = st.file_uploader(
            "CSV 또는 Excel 업로드",
            type=["csv", "xls", "xlsx"],
            accept_multiple_files=False,
        )
        st.markdown("---")
        st.markdown("기본 설정")
        st.caption("업로드 파일이 없으면 현재 폴더의 예제 Excel 파일을 자동으로 사용합니다.")

    try:
        if uploaded_file is not None:
            raw_df = load_data_from_upload(uploaded_file)
            source_name = uploaded_file.name
        else:
            raw_df = load_default_sample()
            source_name = "예제2_수출실적.xlsx"

        if raw_df is None:
            st.error("분석할 파일을 찾지 못했습니다. CSV 또는 Excel 파일을 업로드해 주세요.")
            return

        df = preprocess_data(raw_df)

    except Exception as error:
        st.error(f"데이터를 불러오는 중 오류가 발생했습니다. 원인: {error}")
        st.info("해결책: 파일 형식이 CSV/Excel인지 확인하고, 컬럼명에 `No`, `연월`, `품목`, `수출국` 등이 포함되어 있는지 확인해 주세요.")
        return

    years = sorted(df["연도"].dropna().astype(int).unique().tolist())
    if not years:
        st.warning("유효한 연도 데이터가 없습니다.")
        return

    if "selected_year" not in st.session_state:
        st.session_state["selected_year"] = years[-1]
    if st.session_state["selected_year"] not in years:
        st.session_state["selected_year"] = years[-1]

    selected_year = st.sidebar.selectbox(
        "조회 연도",
        years,
        index=years.index(st.session_state["selected_year"]),
        format_func=lambda value: f"{value}년 상반기",
    )
    st.session_state["selected_year"] = selected_year

    half_df = filter_first_half(df, int(selected_year))
    if half_df.empty:
        st.warning(f"{selected_year}년 상반기 데이터가 없습니다.")
        return

    available_countries = sorted(half_df["수출국"].fillna("미기재").map(normalize_text).unique().tolist())
    country_totals = (
        half_df.groupby("수출국", dropna=False)["금액(USD)"]
        .sum()
        .sort_values(ascending=False)
    )
    default_countries = [normalize_text(country) or "미기재" for country in country_totals.head(min(8, len(country_totals))).index.tolist()]

    selected_countries = st.sidebar.multiselect(
        "차트에 표시할 국가",
        options=available_countries,
        default=default_countries,
        help="기본값은 상반기 수출 금액 상위 국가입니다.",
    )
    if not selected_countries:
        selected_countries = default_countries

    st.subheader(f"{selected_year}년 상반기 요약")
    total_amount = float(half_df["금액(USD)"].sum())
    total_quantity = float(half_df["수량(EA)"].sum())
    country_count = int(half_df["수출국"].nunique(dropna=True))
    item_count = int(half_df["품목"].nunique(dropna=True))

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("누적 금액(USD)", format_currency(total_amount))
    col2.metric("누적 수량(EA)", f"{total_quantity:,.0f}")
    col3.metric("국가 수", f"{country_count}개")
    col4.metric("품목 수", f"{item_count}개")

    st.markdown("---")
    st.subheader("1. 전월 대비 증감이 큰 품목 TOP 3")
    top_item_changes = summarize_top_item_changes(half_df)

    if top_item_changes.empty:
        st.info("전월비 데이터가 충분하지 않아 품목 증감 TOP 3를 계산할 수 없습니다.")
    else:
        item_cols = st.columns(3)
        for index, row in enumerate(
            top_item_changes.loc[:, ["품목", "극값(%)", "극값월", "평균전월비(%)", "최대전월비(%)", "최소전월비(%)"]].itertuples(index=False, name=None),
            start=0,
        ):
            with item_cols[index]:
                item_name, change_value, change_month, average_change, max_change, min_change = row
                color_label = "상승" if change_value >= 0 else "하락"
                st.markdown(f"**{index + 1}. {item_name}**")
                st.metric(
                    label=f"{color_label} 폭",
                    value=format_percent(change_value),
                    delta=f"발생월 {change_month}",
                )
                st.caption(
                    f"평균 전월비 {format_percent(average_change)} / "
                    f"최대 {format_percent(max_change)} / 최소 {format_percent(min_change)}"
                )

    st.markdown("---")
    st.subheader("2. 국가별 성장/하락 트렌드")

    monthly_pivot = build_monthly_country_pivot(half_df)
    if selected_countries:
        selected_frame = monthly_pivot.loc[:, [country for country in selected_countries if country in monthly_pivot.columns]]
    else:
        selected_frame = monthly_pivot

    if selected_frame.empty:
        st.warning("선택한 국가에 대한 월별 데이터가 없습니다.")
    else:
        chart_df = selected_frame.reset_index().melt(
            id_vars="연월_dt",
            var_name="국가",
            value_name="금액(USD)",
        )
        chart_df["연월"] = chart_df["연월_dt"].dt.strftime("%Y-%m")

        fig = px.line(
            chart_df,
            x="연월",
            y="금액(USD)",
            color="국가",
            markers=True,
            title=f"{selected_year}년 상반기 국가별 금액 추이",
        )
        fig.update_layout(
            xaxis_title="연월",
            yaxis_title="금액(USD)",
            legend_title_text="국가",
            hovermode="x unified",
        )
        st.plotly_chart(fig, use_container_width=True)

        trend_rows: list[dict[str, object]] = []
        for country in selected_frame.columns:
            metrics = country_trend_metrics(selected_frame[country])
            trend_rows.append(
                {
                    "국가": country,
                    "누적금액(USD)": float(selected_frame[country].sum()),
                    "성장률(%)": metrics["growth_rate"],
                    "추세기울기": metrics["slope"],
                }
            )

        trend_df = pd.DataFrame(trend_rows).sort_values("누적금액(USD)", ascending=False)
        growth_candidates = trend_df.dropna(subset=["성장률(%)"])
        if not growth_candidates.empty:
            best_country = growth_candidates.sort_values("성장률(%)", ascending=False).iloc[0]
            worst_country = growth_candidates.sort_values("성장률(%)", ascending=True).iloc[0]
            st.info(
                f"성장세가 가장 뚜렷한 국가는 `{best_country['국가']}`({format_percent(best_country['성장률(%)'])}), "
                f"하락세가 가장 뚜렷한 국가는 `{worst_country['국가']}`({format_percent(worst_country['성장률(%)'])})입니다."
            )
        else:
            st.info("성장률을 계산할 만큼 월별 데이터가 충분한 국가는 없습니다.")

    st.markdown("---")
    st.subheader("3. 하반기 집중 시장 추천")

    recommendation_df = score_countries_for_recommendation(half_df)
    recommendation_lines = build_recommendation_report(recommendation_df)

    report_col, detail_col = st.columns([1.2, 0.8])
    with report_col:
        st.markdown("**추천 리포트**")
        for line in recommendation_lines:
            st.write(line)

    with detail_col:
        st.markdown("**추천 근거 요약**")
        st.caption("누적 금액, 추세 기울기, 긍정/부정 비고 키워드를 함께 반영했습니다.")
        if not recommendation_df.empty:
            display_df = recommendation_df.loc[
                :, ["국가", "누적금액(USD)", "성장률(%)", "긍정키워드", "부정키워드", "추천점수"]
            ].copy()
            display_df["누적금액(USD)"] = display_df["누적금액(USD)"].map(format_currency)
            display_df["성장률(%)"] = display_df["성장률(%)"].map(format_percent)
            st.dataframe(display_df.head(5), use_container_width=True, hide_index=True)
        else:
            st.info("추천 점수를 계산할 데이터가 부족합니다.")

    st.markdown("---")
    with st.expander("데이터 미리보기"):
        preview_columns = ["연월", "품목", "수출국", "수량(EA)", "단가(USD)", "금액(USD)", "전월비(%)", "비고"]
        st.dataframe(half_df.loc[:, preview_columns].head(30), use_container_width=True, hide_index=True)

    st.caption(f"데이터 출처: {source_name} / 분석 기준: {selected_year}년 상반기")


if __name__ == "__main__":
    main()
