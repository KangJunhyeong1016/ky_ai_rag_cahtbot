from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "vector_db"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rag_intent_classifier import classify_query_intent  # noqa: E402


def stable_hash(text: str) -> int:
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


def normalize_text(text: object) -> str:
    value = str(text or "").lower()
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def compact_text(text: object) -> str:
    return re.sub(r"[\s_\-·ㆍ/|()（）\[\]【】'\"“”‘’,.<>:;]+", "", str(text or "").lower())


def token_features(text: str) -> list[str]:
    text = normalize_text(text)
    if not text:
        return []

    compact = re.sub(r"\s+", "", text)
    features: list[str] = []

    for match in re.finditer(r"[0-9a-zA-Z가-힣]+", text):
        token = match.group(0)
        if len(token) >= 2:
            features.append("w:" + token)
        if re.fullmatch(r"[0-9]{4}", token):
            features.append("year:" + token)
        if re.fullmatch(r"[0-9]{5}[a-zA-Z]", token):
            features.append("code:" + token.upper())

    for n in (2, 3, 4):
        if len(compact) < n:
            continue
        for index in range(len(compact) - n + 1):
            features.append(f"c{n}:" + compact[index : index + n])

    return features


INTENT_EXPANSIONS: dict[str, str] = {
    "graduation_project": "졸업작품 졸업논문 보고서 제출 발표 심사 면제 공모전 입상 학회 논문 게재 졸업요건",
    "graduation_credit": "졸업 최소 이수학점 단일전공 복수전공 연계전공 융합전공 부전공 전공 학점 설계교과 교양총학점",
    "general_education": "교양필수 중점교양 KY Vision ESG 지역사회문제해결 의사소통 나의 꿈과 미래 디자인 기업가정신과리더십 DYT",
    "exact_course_schedule": "전공 교육과정 과목표 학년 학기 학점 이론 실습 비고 개설 배치",
    "curriculum_roadmap": "학년별 교육과정 연계도 로드맵 전공역량별 취업로드 프로젝트 캡스톤디자인 흐름",
    "course_description": "교과목 개요 강의 내용 학습 목표 배우는 내용 기술적 배경 교과목 설명",
    "programming_data_course": "AI프로그래밍기초 AI프로그래밍실습 데이터사이언스를위한파이썬 JAVA프로그래밍 데이터베이스프로그래밍 코딩 실습",
    "department_intro_history": "학과소개 특성화 방안 의료인공지능학과 인공지능학과 2024 개편 산업 수요 교육부 첨단분야학과",
    "admission": "입학 Q&A 입학정보 수시 전형 면접 학생부교과 학생부종합 신입생 지원",
    "math_preparation": "수학 고등수학 기초수학 통계 AI를 위한 기초수학 및 통계 신입생 준비 수학적 사고",
    "career_certificate": "진로 자격증 취업 분야 진출 분야 정보처리기사 ADsP SQLP AWS 로봇소프트웨어개발기사",
    "practice_environment": "실습환경 GPU 고성능 컴퓨터 서버 실습 장비 모델 학습 AI 실습",
    "academic_policy": "학사 규정 조기취업 출석 인정 학점 인정 학칙 시행세칙 구제 방법 자료에 없음",
}


COURSE_ALIASES: tuple[tuple[str, ...], ...] = (
    ("AI프로젝트", "AI 프로젝트", "AI프로젝트Ⅰ", "AI 프로젝트 I", "AI프로젝트1"),
    ("AI프로젝트Ⅱ", "AI 프로젝트 II", "AI프로젝트2"),
    ("AI프로젝트Ⅲ", "AI 프로젝트 III", "AI프로젝트3"),
    ("AI프로젝트Ⅳ", "AI 프로젝트 IV", "AI프로젝트4"),
    ("AI캡스톤디자인", "AI 캡스톤디자인", "AI캡스톤 디자인"),
    ("AI캡스톤디자인Ⅰ", "AI캡스톤디자인 I", "AI 캡스톤디자인 I"),
    ("AI캡스톤디자인Ⅱ", "AI캡스톤디자인 II", "AI 캡스톤디자인 II"),
    ("의료 Chatbot(HCI)", "의료Chatbot(HCI)", "의료챗봇", "의료 챗봇"),
    ("딥러닝", "Deep Learning"),
    ("고급딥러닝", "고급 딥러닝"),
    ("클라우드컴퓨팅", "클라우드 컴퓨팅", "Cloud Computing"),
    ("데이터사이언스를위한파이썬", "데이터사이언스를 위한 파이썬", "Python for Data Science"),
    ("AI를위한기초수학및통계", "AI를 위한 기초수학 및 통계", "기초수학 및 통계"),
    ("AI프로그래밍기초", "AI 프로그래밍기초", "AI 프로그래밍 기초"),
    ("AI프로그래밍실습", "AI 프로그래밍실습", "AI 프로그래밍 실습"),
    ("JAVA프로그래밍", "JAVA 프로그래밍", "자바 프로그래밍"),
    ("데이터베이스프로그래밍", "데이터베이스 프로그래밍"),
    ("EMR데이터분석", "EMR 데이터분석", "EMR 데이터 분석"),
    ("의료영상신호데이터분석", "의료영상 데이터분석", "의료영상데이터분석"),
)


def expand_query(query: str) -> str:
    intent = classify_query_intent(query)
    expanded = [query]
    expanded.extend(str(year) for year in intent.get("years", []))
    expanded.extend(str(keyword) for keyword in intent.get("matched_keywords", []))

    intent_name = str(intent.get("intent", "general"))
    # Keep vector search close to the original question. Long intent expansions
    # are handled as reranking boosts below; adding them to the embedding query
    # can push otherwise correct Top5 evidence out of the candidate set.
    if intent_name in INTENT_EXPANSIONS and intent_name in {
        "graduation_credit",
        "general_education",
        "admission",
        "career_certificate",
    }:
        expanded.append(INTENT_EXPANSIONS[intent_name])
    expanded.extend(str(category) for category in intent.get("preferred_categories", []))

    normalized = compact_text(query)
    for aliases in COURSE_ALIASES:
        if any(compact_text(alias) in normalized for alias in aliases):
            expanded.append(" ".join(aliases))

    return " ".join(part for part in expanded if str(part).strip())


def embed_text(text: str, idf: np.ndarray, dimension: int) -> np.ndarray:
    features = token_features(text)
    vector = np.zeros(dimension, dtype=np.float32)
    counts: dict[int, int] = {}
    for feature in features:
        index = stable_hash(feature) % dimension
        counts[index] = counts.get(index, 0) + 1

    for index, count in counts.items():
        vector[index] = (1.0 + math.log(count)) * idf[index]

    norm = np.linalg.norm(vector)
    if norm > 0:
        vector = vector / norm
    return vector.astype(np.float32)


def embed_query(query: str, idf: np.ndarray, dimension: int) -> np.ndarray:
    return embed_text(expand_query(query), idf, dimension)


def query_years(query: str) -> set[str]:
    return set(re.findall(r"(20[0-9]{2})", str(query or "")))


def ordered_query_years(query: str) -> list[str]:
    return re.findall(r"(20[0-9]{2})", str(query or ""))


def is_year_comparison_query(query: str) -> bool:
    years = set(ordered_query_years(query))
    if len(years) < 2:
        return False

    query_text = normalize_text(query) + " " + compact_text(query)
    comparison_terms = (
        "차이",
        "비교",
        "변화",
        "변경",
        "개편",
        "바뀌",
        "달라",
        "다른",
        "달라졌",
        "무엇이 가장 다른",
    )
    return any(term in query_text for term in comparison_terms)


def series_compact(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series("", index=frame.index)
    return frame[column].astype(str).map(compact_text)


def series_text(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series("", index=frame.index)
    return frame[column].astype(str)


def add_if_contains_any(adjusted: np.ndarray, text: pd.Series, keywords: tuple[str, ...], amount: float) -> None:
    if not keywords:
        return
    compact_keywords = [compact_text(keyword) for keyword in keywords if compact_text(keyword)]
    if not compact_keywords:
        return
    mask = np.zeros(len(text), dtype=bool)
    for keyword in compact_keywords:
        mask |= text.str.contains(re.escape(keyword), regex=True).to_numpy()
    adjusted += mask.astype(np.float32) * amount


def matched_course_aliases(query: str) -> list[tuple[str, ...]]:
    normalized = compact_text(query)
    return [aliases for aliases in COURSE_ALIASES if any(compact_text(alias) in normalized for alias in aliases)]


def rerank_scores(scores: np.ndarray, metadata: pd.DataFrame, query: str) -> np.ndarray:
    adjusted = scores.copy().astype(np.float32)
    intent = classify_query_intent(query)
    intent_name = str(intent.get("intent", "general"))
    ordered_years = ordered_query_years(query)
    years = set(str(year) for year in intent.get("years", [])) or set(ordered_years)
    primary_year = ordered_years[-1] if len(ordered_years) >= 2 else (ordered_years[0] if ordered_years else "")
    query_compact = compact_text(query)

    category = series_text(metadata, "category")
    source_file = series_text(metadata, "source_file")
    year_values = series_text(metadata, "year").str.replace(r"\.0$", "", regex=True)
    title = series_text(metadata, "title")
    content = series_text(metadata, "content")
    course_name = series_text(metadata, "course_name")

    category_compact = category.map(compact_text)
    title_compact = title.map(compact_text)
    content_compact = content.map(compact_text)
    course_compact = course_name.map(compact_text)
    combined_compact = (title + " " + category + " " + course_name + " " + content).map(compact_text)

    if is_year_comparison_query(query):
        exact_source_names = {f"{year}_cr.pdf" for year in years}
        exact_source_mask = source_file.isin(exact_source_names).to_numpy()
        focus_categories = {
            "학과소개",
            "교육목표",
            "졸업요건",
            "교육과정-로드맵",
            "교양과정",
            "개정이력",
        }
        noisy_categories = {
            "교육과정-과목표",
            "교육과정-교과목개요",
            "교육과정-역량매트릭스",
            "선후수규칙",
        }
        focus_mask = (source_file.isin(exact_source_names) & category.isin(focus_categories)).to_numpy()
        roadmap_mask = (
            source_file.isin(exact_source_names) & category.eq("교육과정-로드맵")
        ).to_numpy()
        graduation_mask = (
            source_file.isin(exact_source_names) & category.eq("졸업요건")
        ).to_numpy()
        noisy_mask = (source_file.isin(exact_source_names) & category.isin(noisy_categories)).to_numpy()

        adjusted += exact_source_mask.astype(np.float32) * 0.22
        adjusted += focus_mask.astype(np.float32) * 0.55
        adjusted += roadmap_mask.astype(np.float32) * 0.28
        adjusted += graduation_mask.astype(np.float32) * 0.18
        adjusted -= noisy_mask.astype(np.float32) * 0.28

    if years:
        exact_source_names = {f"{year}_cr.pdf" for year in years}
        exact_source_mask = source_file.isin(exact_source_names).to_numpy()
        primary_source_mask = source_file.eq(f"{primary_year}_cr.pdf").to_numpy() if primary_year else np.zeros(len(metadata), dtype=bool)
        same_year_mask = year_values.isin(years).to_numpy()
        other_curriculum_year = (
            source_file.str.endswith("_cr.pdf", na=False).to_numpy()
            & ~exact_source_mask
            & source_file.ne("").to_numpy()
        )
        adjusted += exact_source_mask.astype(np.float32) * 0.34
        primary_boost = 0.28 if len(ordered_years) >= 2 else 0.12
        if any(term in query_compact for term in ("적용받", "개정교육과정", "매칭", "복학")):
            primary_boost += 0.34
        adjusted += primary_source_mask.astype(np.float32) * primary_boost
        if "2022년개정교육과정" in query_compact:
            adjusted += source_file.eq("2022_cr.pdf").to_numpy().astype(np.float32) * 0.30
            adjusted -= source_file.eq("2021_cr.pdf").to_numpy().astype(np.float32) * 0.10
        adjusted += same_year_mask.astype(np.float32) * 0.08
        adjusted -= other_curriculum_year.astype(np.float32) * 0.05
    else:
        curriculum_like = any(
            term in query_compact
            for term in (
                "교육과정",
                "커리큘럼",
                "전공",
                "과목",
                "수업",
                "배우",
                "프레임워크",
                "프로그래밍",
                "언어",
                "코딩",
                "기계학습",
                "머신러닝",
                "딥러닝",
                "데이터",
                "세부인공지능",
                "핵심역량",
            )
        )
        web_question_like = any(
            term in query_compact
            for term in (
                "합격",
                "내신",
                "모의고사",
                "장학금",
                "선후배",
                "동기",
                "동아리",
                "모임",
                "오류",
                "도움",
                "지원체계",
                "차별화",
                "특성화",
                "장점",
            )
        )
        pre_admission_study = "입학전" in query_compact and any(term in query_compact for term in ("코딩", "전공공부", "공부"))
        if curriculum_like and (not web_question_like or pre_admission_study):
            adjusted += source_file.eq("2025_cr.pdf").to_numpy().astype(np.float32) * 0.28
            adjusted += source_file.eq("2024_cr.pdf").to_numpy().astype(np.float32) * 0.12
        elif any(term in query_compact for term in ("현재", "최신", "지금", "인공지능학과")):
            adjusted += source_file.eq("2025_cr.pdf").to_numpy().astype(np.float32) * 0.12

        if web_question_like:
            adjusted += source_file.eq("ai_department_week11_crawling_with_ocr (1).csv").to_numpy().astype(np.float32) * 0.18
            adjusted += source_file.eq("week11_crawling_final.csv").to_numpy().astype(np.float32) * 0.10

        if pre_admission_study:
            adjusted += source_file.eq("2025_cr.pdf").to_numpy().astype(np.float32) * 0.30
            adjusted += source_file.eq("2024_cr.pdf").to_numpy().astype(np.float32) * 0.16
            adjusted -= category.isin(["입학Q&A", "입학정보"]).to_numpy().astype(np.float32) * 0.18
        if any(term in query_compact for term in ("내신", "모의고사", "합격가능성")):
            adjusted += source_file.eq("week11_crawling_final.csv").to_numpy().astype(np.float32) * 0.28
        if any(term in query_compact for term in ("기업현장", "인턴십", "현장경험")):
            adjusted += source_file.eq("2025_cr.pdf").to_numpy().astype(np.float32) * 0.44
            adjusted += source_file.eq("ai_department_week11_crawling_with_ocr (1).csv").to_numpy().astype(np.float32) * 0.36
            adjusted -= source_file.eq("week11_crawling_final.csv").to_numpy().astype(np.float32) * 0.22
            adjusted -= category.eq("진로및자격증").to_numpy().astype(np.float32) * 0.12
        if any(term in query_compact for term in ("오류", "지원체계", "도움")):
            adjusted += source_file.eq("ai_department_week11_crawling_with_ocr (1).csv").to_numpy().astype(np.float32) * 0.36
            adjusted -= source_file.str.endswith("_cr.pdf", na=False).to_numpy().astype(np.float32) * 0.08

    preferred_categories = tuple(str(value) for value in intent.get("preferred_categories", []))
    demoted_categories = tuple(str(value) for value in intent.get("demoted_categories", []))
    if preferred_categories:
        preferred_compact = {compact_text(value) for value in preferred_categories}
        adjusted += category_compact.isin(preferred_compact).to_numpy().astype(np.float32) * 0.18
    if demoted_categories:
        demoted_compact = {compact_text(value) for value in demoted_categories}
        adjusted -= category_compact.isin(demoted_compact).to_numpy().astype(np.float32) * 0.08

    if intent_name == "graduation_credit":
        add_if_contains_any(adjusted, title_compact, ("졸업최소이수학점", "졸업최소", "학점이수체계"), 0.22)
        if not any(term in compact_text(query) for term in ("작품", "논문", "면제", "보고서")):
            add_if_contains_any(adjusted, title_compact, ("졸업요건과졸업작품기준",), -0.12)
    elif intent_name == "graduation_project":
        add_if_contains_any(adjusted, combined_compact, ("졸업작품", "졸업논문", "보고서", "심사", "공모전", "학회논문", "면제"), 0.14)
        add_if_contains_any(adjusted, title_compact, ("졸업최소이수학점",), -0.12)
    elif intent_name == "general_education":
        add_if_contains_any(adjusted, combined_compact, ("교양필수", "중점교양", "kyvision", "나의꿈과미래디자인", "기업가정신과리더십", "esg", "dyt"), 0.16)
        if any(term in compact_text(query) for term in ("나의꿈과미래디자인", "기업가정신과리더십", "esg")):
            adjusted += category.eq("교양과정").to_numpy().astype(np.float32) * 0.10
    elif intent_name == "curriculum_roadmap":
        adjusted += category.eq("교육과정-로드맵").to_numpy().astype(np.float32) * 0.24
        add_if_contains_any(adjusted, title_compact, ("전공역량별교육과정연계도", "취업로드별교육과정연계도"), 0.12)
    elif intent_name == "exact_course_schedule":
        adjusted += category.eq("교육과정-과목표").to_numpy().astype(np.float32) * 0.18
    elif intent_name == "course_description":
        adjusted += category.eq("교육과정-교과목개요").to_numpy().astype(np.float32) * 0.18
    elif intent_name == "programming_data_course":
        adjusted += category.isin(["교육과정-과목표", "교육과정-교과목개요"]).to_numpy().astype(np.float32) * 0.12
        add_if_contains_any(adjusted, combined_compact, ("프로그래밍", "파이썬", "python", "java", "데이터", "코딩", "실습"), 0.08)
    elif intent_name == "department_intro_history":
        adjusted += category.isin(["학과소개", "교육목표", "입학Q&A", "입학정보"]).to_numpy().astype(np.float32) * 0.12
        add_if_contains_any(adjusted, combined_compact, ("의료인공지능학과", "인공지능학과", "2024", "개편", "산업수요", "교육부", "첨단분야학과"), 0.10)
    elif intent_name == "admission":
        adjusted += category.isin(["입학Q&A", "입학정보"]).to_numpy().astype(np.float32) * 0.24
    elif intent_name == "math_preparation":
        adjusted += category.isin(["입학Q&A", "학과소개", "교육과정-과목표"]).to_numpy().astype(np.float32) * 0.10
        add_if_contains_any(adjusted, combined_compact, ("수학", "기초수학", "통계", "고등수학", "수학적사고"), 0.12)
    elif intent_name == "career_certificate":
        adjusted += category.eq("진로및자격증").to_numpy().astype(np.float32) * 0.30
        add_if_contains_any(adjusted, combined_compact, ("정보처리기사", "adsp", "sqlp", "aws", "자격증", "인증", "취업", "진로"), 0.12)
    elif intent_name == "practice_environment":
        adjusted += category.isin(["학과소개", "입학정보", "입학Q&A"]).to_numpy().astype(np.float32) * 0.14
        add_if_contains_any(adjusted, combined_compact, ("gpu", "고성능", "컴퓨터", "서버", "실습환경", "모델학습", "실습장비"), 0.16)
    elif intent_name == "academic_policy":
        add_if_contains_any(adjusted, combined_compact, ("자료에없음", "학칙", "시행세칙", "조기취업", "출석", "학점인정", "규정"), 0.14)

    for aliases in matched_course_aliases(query):
        compact_aliases = tuple(compact_text(alias) for alias in aliases)
        course_mask = np.zeros(len(metadata), dtype=bool)
        for alias in compact_aliases:
            course_mask |= course_compact.str.contains(re.escape(alias), regex=True).to_numpy()
            course_mask |= title_compact.str.contains(re.escape(alias), regex=True).to_numpy()
        adjusted += course_mask.astype(np.float32) * 0.20

    query_compact = compact_text(query)
    if "학년" in query_compact or "학기" in query_compact or "배치" in query_compact:
        adjusted += category.eq("교육과정-과목표").to_numpy().astype(np.float32) * 0.08
    if "무엇" in query_compact or "배우" in query_compact or "내용" in query_compact:
        adjusted += category.eq("교육과정-교과목개요").to_numpy().astype(np.float32) * 0.06

    return adjusted


def first_index_from_mask(order: np.ndarray, mask: np.ndarray, selected: set[int]) -> int | None:
    for index in order:
        int_index = int(index)
        if int_index not in selected and bool(mask[int_index]):
            return int_index
    return None


def append_unique(target: list[int], selected: set[int], index: int | None) -> None:
    if index is None:
        return
    if index in selected:
        return
    selected.add(index)
    target.append(index)


def rank_indices(
    vectors: np.ndarray,
    idf: np.ndarray,
    dimension: int,
    metadata: pd.DataFrame,
    query: str,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    raw_vector = embed_text(query, idf, dimension)
    expanded_vector = embed_query(query, idf, dimension)
    raw_scores = vectors @ raw_vector
    expanded_scores = vectors @ expanded_vector
    adjusted_scores = rerank_scores(expanded_scores, metadata, query)

    adjusted_order = np.argsort(-adjusted_scores)
    raw_order = np.argsort(-raw_scores)
    expanded_order = np.argsort(-expanded_scores)

    selected: set[int] = set()
    final: list[int] = []

    for index in adjusted_order[: min(2, top_k)]:
        append_unique(final, selected, int(index))

    source_file = series_text(metadata, "source_file")
    years = query_years(query)
    if years:
        for year in sorted(years):
            mask = source_file.eq(f"{year}_cr.pdf").to_numpy()
            append_unique(final, selected, first_index_from_mask(adjusted_order, mask, selected))
    else:
        for source_name in (
            "2025_cr.pdf",
            "ai_department_week11_crawling_with_ocr (1).csv",
            "week11_crawling_final.csv",
        ):
            mask = source_file.eq(source_name).to_numpy()
            append_unique(final, selected, first_index_from_mask(adjusted_order, mask, selected))
            if len(final) >= top_k:
                break

    for order in (raw_order, expanded_order, adjusted_order):
        if len(final) >= top_k:
            break
        for index in order[: max(30, top_k * 6)]:
            append_unique(final, selected, int(index))
            if len(final) >= top_k:
                break

    return np.array(final[:top_k], dtype=np.int64), adjusted_scores


def search(db_dir: Path, query: str, top_k: int) -> list[dict[str, object]]:
    vectors_file = np.load(db_dir / "vectors.npz")
    vectors = vectors_file["vectors"]
    idf = vectors_file["idf"]
    dimension = int(vectors_file["dimension"][0])
    metadata = pd.read_csv(db_dir / "metadata.csv", encoding="utf-8-sig", dtype=str).fillna("")

    top_indices, scores = rank_indices(vectors, idf, dimension, metadata, query, top_k)

    results: list[dict[str, object]] = []
    for rank, index in enumerate(top_indices, 1):
        row = metadata.iloc[int(index)].to_dict()
        row["rank"] = rank
        row["score"] = float(scores[int(index)])
        row["intent"] = classify_query_intent(query).get("intent", "general")
        results.append(row)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the local vector DB.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--query", required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--json", action="store_true", help="Print JSON output.")
    args = parser.parse_args()

    results = search(args.db, args.query, args.top_k)
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return

    for result in results:
        content = str(result.get("content", "")).replace("\n", " ")
        if len(content) > 240:
            content = content[:237] + "..."
        print(f"[{result['rank']}] score={result['score']:.4f} {result.get('chunk_id', '')}")
        print(f"    intent: {result.get('intent', '')}")
        print(f"    title: {result.get('title', '')}")
        print(f"    category: {result.get('category', '')} / source_group: {result.get('source_group', '')}")
        source = result.get("url") or result.get("source_file", "")
        print(f"    source: {source}")
        print(f"    content: {content}")


if __name__ == "__main__":
    main()
