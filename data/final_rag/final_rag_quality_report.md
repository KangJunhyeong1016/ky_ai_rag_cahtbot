# Final Week12 RAG Dataset Quality Report

## 결론
- 상태: 사용 가능
- RAG 임베딩 우선 사용 파일: `final_rag_chunks.csv`
- 문서 단위 확인 파일: `final_rag_documents.csv`
- JSONL 문서 확인 파일: `final_rag_documents.jsonl`

## 병합 기준
- 교육과정: `../curriculum_2021_2025/curriculum_2021_2025_rag_chunks_corrected.csv`, `../curriculum_2021_2025/curriculum_2021_2025_rag_documents_corrected.csv` 전체 사용
- 웹 정보: `../week12_rag_chunks_corrected.csv`, `../week12_rag_documents_corrected.csv` 중 `source_type=web_crawl`이고 카테고리가 학과소개, 진로및자격증, 입학Q&A, 입학정보인 행만 사용
- Week12의 `curriculum_ocr` 행은 2021~2025 교육과정 정제본과 중복될 수 있어 최종 병합본에서 제외
- 프로젝트 규칙에 따라 학과소식, 자료실, 공모전안내는 포함하지 않음

## 전체 규모
- 최종 문서 수: 438
- 최종 청크 수: 445
- 교육과정 문서 수: 412
- 교육과정 청크 수: 413
- 웹 정보 문서 수: 26
- 웹 정보 청크 수: 32
- 병합에서 제외한 Week12 corrected 문서 수: 29
- 병합에서 제외한 Week12 corrected 청크 수: 53

## 소스 그룹별 문서 수
- curriculum_2021_2025: 412
- department_web: 26

## 소스 그룹별 청크 수
- curriculum_2021_2025: 413
- department_web: 32

## 카테고리별 문서 수
- 개정이력: 2
- 교양과정: 6
- 교육과정-과목표: 217
- 교육과정-교과목개요: 150
- 교육과정-로드맵: 9
- 교육과정-역량매트릭스: 1
- 교육목표: 6
- 선후수규칙: 1
- 역량: 5
- 입학Q&A: 15
- 입학정보: 9
- 졸업요건: 10
- 진로및자격증: 1
- 학과소개: 6

## 카테고리별 청크 수
- 개정이력: 2
- 교양과정: 6
- 교육과정-과목표: 217
- 교육과정-교과목개요: 151
- 교육과정-로드맵: 9
- 교육과정-역량매트릭스: 1
- 교육목표: 6
- 선후수규칙: 1
- 역량: 5
- 입학Q&A: 15
- 입학정보: 14
- 졸업요건: 10
- 진로및자격증: 2
- 학과소개: 6

## 소스 그룹/카테고리별 문서 수
- curriculum_2021_2025 / 개정이력: 2
- curriculum_2021_2025 / 교양과정: 6
- curriculum_2021_2025 / 교육과정-과목표: 217
- curriculum_2021_2025 / 교육과정-교과목개요: 150
- curriculum_2021_2025 / 교육과정-로드맵: 9
- curriculum_2021_2025 / 교육과정-역량매트릭스: 1
- curriculum_2021_2025 / 교육목표: 6
- curriculum_2021_2025 / 선후수규칙: 1
- curriculum_2021_2025 / 역량: 5
- curriculum_2021_2025 / 졸업요건: 10
- curriculum_2021_2025 / 학과소개: 5
- department_web / 입학Q&A: 15
- department_web / 입학정보: 9
- department_web / 진로및자격증: 1
- department_web / 학과소개: 1

## 품질 점검
- 중복 doc_id 수: 0
- 중복 chunk_id 수: 0
- 빈 문서 content 수: 0
- 빈 청크 content 수: 0
- 깨진 문자(�) 포함 문서 행 수: 0
- 깨진 문자(�) 포함 청크 행 수: 0
- 문서가 없는 청크 수: 0
- 청크가 없는 문서 수: 0
- needs_review 문서 수: 0
- needs_review 청크 수: 0

## 웹 정보 병합 카테고리
- 입학Q&A: 15
- 입학정보: 9
- 진로및자격증: 1
- 학과소개: 1
