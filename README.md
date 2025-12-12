# 📚 RAGFlow Demo - 교육용 RAG 시스템

RAGFlow의 핵심 기능을 Streamlit으로 구현한 교육용 데모입니다.

[![RAGFlow](https://img.shields.io/badge/Based%20on-RAGFlow-blue)](https://github.com/infiniflow/ragflow)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 🎯 프로젝트 목적

이 프로젝트는 [RAGFlow](https://github.com/infiniflow/ragflow)의 문서 파싱, 검색, 리랭킹, LLM 답변 생성 과정을 
**단계별로 시각화**하여 RAG 시스템의 동작 원리를 이해하기 위한 교육용 데모입니다.

## ✨ 주요 기능

### Step 1: 문서 파싱 (DeepDoc)
- RAGFlow의 Vision 기반 문서 파싱 (표, 레이아웃 인식)
- 청킹 전략: 512자, 25% 오버랩
- PDF 페이지 정보 및 위치 추적

### Step 2: 하이브리드 검색
- **BM25 (70%)** + **Vector Search (30%)**
- 날짜 패턴 인식 및 키워드 가중치
- 리랭킹 시뮬레이션 (Cross-Encoder 방식)
  - 키워드 근접도 (0~1.0점)
  - 의미적 완결성 (0~0.8점)
  - 구조적 품질 (0~0.6점)
  - 문맥 밀도 (0~0.6점)

### Step 3: LLM 답변 생성
- OpenAI (GPT-4o-mini)
- Google Gemini (gemini-2.0-flash-exp)
- PDF 출처 표시 (페이지 번호)

### Step 4: 시스템 한계 분석
- **처리 속도**: GPU vs CPU 비교
- **메모리 확장성**: 인메모리 vs 벡터 DB
- **복잡한 질문**: RAGFlow 특화 한계

## 🚀 설치 및 실행

### 1. 의존성 설치
```bash
pip install -r requirements.txt
```

### 2. API 키 설정
```bash
# OpenAI
export OPENAI_API_KEY="your-api-key"

# Google Gemini
export GOOGLE_API_KEY="your-api-key"
```

### 3. 실행
```bash
streamlit run app.py
```

브라우저에서 http://localhost:8501 접속

## 📊 구현 상세

### 검색 알고리즘
```python
# BM25: 키워드 매칭
bm25_score = (term_freq * (k1 + 1)) / (term_freq + k1 * (1 - b + b * doc_len / avg_len))

# Vector: 의미적 유사도
vector_score = cosine_similarity(query_embedding, doc_embedding)

# 하이브리드
final_score = 0.7 * bm25_score + 0.3 * vector_score
```

### 리랭킹 점수
```python
rerank_score = (
    proximity_score    # 0~1.0: 키워드 근접도
    + semantic_score   # 0~0.8: 질문 유형 매칭
    + structure_score  # 0~0.6: 문서 형식
    + density_score    # 0~0.6: 키워드 밀도
)

final_score = original_score + (rerank_score * 0.3)
```

## 🎓 학습 포인트

1. **문서 파싱**: Vision 기반 vs OCR의 차이
2. **하이브리드 검색**: 키워드 + 의미 검색의 장점
3. **리랭킹**: Cross-Encoder를 통한 순위 개선
4. **RAG 한계**: 속도, 메모리, 복잡한 질문 처리

## 🔗 기반 프로젝트

이 데모는 [RAGFlow](https://github.com/infiniflow/ragflow)를 기반으로 합니다.
- RAGFlow는 Apache 2.0 라이선스 오픈소스입니다
- 실제 프로덕션에서는 RAGFlow의 벡터 DB (Elasticsearch/Infinity) 사용을 권장합니다

## 📝 라이선스

- 이 데모 코드: MIT License
- RAGFlow: Apache 2.0 License (https://github.com/infiniflow/ragflow)

## 📸 데모 화면

### Step 1: 문서 파싱 (DeepDoc)
<img src="docs/images/step1-parsing_1.png" width="45%" /> <img src="docs/images/step1-parsing_2.png" width="45%" />

*DeepDoc Vision 기반 문서 파싱 - 표, 레이아웃 인식 및 청킹 결과*

### Step 2: 하이브리드 검색 & 리랭킹
<img src="docs/images/step2-hybrid_search_1.png" width="45%" /> <img src="docs/images/step2-hybrid_search_2.png" width="45%" />

*BM25(60%) + Vector(40%) 하이브리드 검색 및 Cross-Encoder 리랭킹*

### Step 3: LLM 답변 생성 & 출처 표시
<img src="docs/images/step3-generation_1.png" width="45%" /> <img src="docs/images/step3-generation_2.png" width="45%" />

*OpenAI/Gemini 기반 답변 생성 및 PDF 페이지 출처 추적*

### Step 4: 시스템 한계 및 개선 방향
<img src="docs/images/step4-limitation.png" width="70%" />

*RAGFlow의 처리 속도, 메모리 확장성, 복잡한 질문 처리 한계 분석*
