# XTR/WARP 코드베이스 분석 및 실험 가이드

이 문서는 실험 설계를 목적으로 XTR/WARP 저장소 전체를 정독하여 정리한 참조 문서입니다.
아키텍처, 조정 가능한 모든 파라미터, 기존 실험 구성, 아직 측정되지 않은 실험 기회,
그리고 실험을 망칠 수 있는 함정들을 다룹니다.

분석 기준 커밋: `cca9761` (fix array access in warp_select_centroids)

---

## 1. 한눈에 보기

WARP는 ColBERTv2/PLAID의 인덱싱 파이프라인을 그대로 물려받되, **질의 시점의 랭킹 스택만 전면 교체**한
검색 엔진입니다. 문서 인코더는 Google DeepMind의 XTR(`google/xtr-base-en`, T5 인코더 + 128차원 선형 헤드)이고,
검색 경로는 JIT 컴파일되는 5개의 C++ 확장으로 구현된 CPU 전용 3단계 파이프라인입니다.

```mermaid
flowchart TB
    subgraph offline["오프라인 (GPU 권장)"]
        C[collection.tsv] --> E[XTR 인코딩<br/>128-d 토큰 임베딩]
        E --> KM[FAISS k-means<br/>K = 2^floor log2 16 sqrt N ]
        KM --> RC[Residual 압축<br/>nbits 2 or 4]
        RC --> PLAID[(PLAID 청크 인덱스)]
        PLAID --> CV[convert_index]
        CV --> WI[(WARP compacted 인덱스)]
    end

    subgraph online["온라인 (CPU 전용)"]
        Q[질의 텍스트] --> QE[Query Encoding<br/>PyTorch / ONNX / OpenVINO / TorchScript]
        QE --> CG[Candidate Generation<br/>Q @ centroids.T]
        CG --> WS[top-k Precompute<br/>WARP-SELECT + MSE 추정]
        WS --> DC[Decompression<br/>LUT 기반 암묵적 복원]
        DC --> MG[Build Matrix<br/>2단계 트리 머지 + top-k]
        MG --> R[랭킹 결과]
    end

    WI -.로드.-> CG
```

### 왜 빠른가 — 세 가지 핵심 아이디어

1. **WARP-SELECT** (`warp_select_centroids.cpp`): 질의 토큰별로 상위 `nprobe`개 센트로이드를
   선택하면서, 동시에 `t_prime`개 임베딩을 채울 때까지 클러스터 크기를 누적하여
   "누락된 유사도(missing similarity)" 추정치 `mse[i]`를 산출합니다. XTR의 결측 대치를
   센트로이드 선택과 한 번의 순회로 융합한 것이 핵심입니다.

2. **암묵적 복원** (`decompress_centroids.cpp`): 문서 임베딩을 **절대 복원하지 않습니다**.
   `Q @ bucket_weights`로 `[토큰][차원][버킷]` 룩업 테이블을 만든 뒤, 압축된 residual 바이트에서
   코드를 언팩해 `(dim << nbits) | code`로 LUT를 인덱싱하며 점수를 직접 누적합니다.

3. **2단계 트리 머지** (`merge_candidate_scores.cpp`): 셀 단위 정렬 리스트를 이진 트리로 병합하며
   (1단계) 토큰별 max-reduce, (2단계) 토큰 간 sum-reduce + MSE 대치를 수행합니다.
   병렬 경로에서는 이 전체 DAG가 lock-free `task_graph`로 스케줄링되고,
   `fused_ext=True`면 복원 태스크까지 같은 그래프에 합쳐집니다.

---

## 2. 디렉터리 구조와 책임

| 경로 | 책임 |
|---|---|
| `executor.py` | 실험 드라이버 CLI. JSON config → 격자 전개 → 실행 → 결과 JSON |
| `utils.py` | 인덱스 빌드 CLI (`python utils.py index ...`) |
| `utility/` | 하네스 라이브러리 (config 전개, 서브프로세스 프로토콜, 지연시간 러너, 인덱스 크기 측정) |
| `experiments/configs/` | 선언적 실험 정의 JSON |
| `warp/engine/` | **WARP 고유 코드**: 설정, 검색 엔진, C++ 커널, 런타임 백엔드, 인덱스 변환기 |
| `warp/engine/search/` | 단일 스레드 커널 3종 + 공용 헤더 |
| `warp/engine/search/parallel/` | 병렬 커널 4종 + lock-free `task_graph.hpp` |
| `warp/indexing/`, `warp/indexer.py` | ColBERT 상속 인덱싱 파이프라인 |
| `warp/modeling/` | XTR / ColBERT 인코더, 토크나이저 |
| `warp/search/`, `warp/searcher.py` | ColBERT/PLAID 레거시 검색 스택 (WARP의 프런트엔드로 재사용) |
| `warp/data/` | Collection / Queries / Ranking + **모든 평가 지표** |
| `warp/infra/` | Run 싱글턴, 멀티프로세스 Launcher, 설정 병합 |

---

## 3. 검색 경로 상세 (질의 → 결과)

### 3.1 엔진 선택은 스레드 수가 결정합니다

`warp/searcher.py:74-83`이 유일한 분기점입니다:

```python
if torch.get_num_threads() == 1:
    self.ranker = IndexScorerWARP(...)                     # 직렬
else:
    self.ranker = ParallelIndexScorerWARP(..., fused_decompression_merge=warp_config.fused_ext)
```

**설정 필드가 아니라 `torch.get_num_threads()`가 엔진을 고릅니다.** 따라서 `WARPSearcher`를
생성하기 **전에** 스레드 수를 확정해야 하며, 이후에 바꿔도 구현은 바뀌지 않습니다.
`ParallelIndexScorerWARP.__init__`은 `torch.get_num_threads() != 1`을 assert합니다.

### 3.2 4단계 트래커 스텝

`utility/latency_runner.py`가 계측하는 스텝 이름은 정확히 다음 5개입니다:

| 스텝 | 내용 | 지배적 비용 |
|---|---|---|
| `Query Encoding` | XTR 인코더 forward (32 토큰 고정) | 인코더 런타임 |
| `Candidate Generation` | `Q @ centroids.T` GEMM | `num_centroids` |
| `top-k Precompute` | WARP-SELECT (`std::partial_sort` 깊이 = `bound`) | `bound`, `num_centroids` |
| `Decompression` | LUT 기반 residual 스코어링 | `nprobe`, 클러스터 크기, `nbits` |
| `Build Matrix` | 트리 머지 + top-k | 후보 수, `nprobe`, `k` |

> **주의**: `fused_ext=True`(병렬 기본값)에서는 `Decompression`이 즉시 begin/end되어 0에 가깝고
> 모든 시간이 `Build Matrix`로 계상됩니다. **fused / non-fused 간 스텝별 시간을 직접 비교하면 안 됩니다.**
> 총합만 비교하십시오.

### 3.3 인덱스 온디스크 포맷

WARP 엔진이 실제로 읽는 파일은 다음뿐입니다 (나머지 PLAID 청크 파일은 사용되지 않음):

```
$INDEX_ROOT/{collection}-{dataset}.split={split}.nbits={nbits}/
├── centroids.npy                       # float32 [K, 128]
├── bucket_weights.npy                  # float32 [2^nbits]
├── sizes.compacted.pt                  # int64  [K]      센트로이드별 임베딩 수
├── codes.compacted.pt                  # int32  [N]      ⚠️ 센트로이드 코드가 아니라 "패시지 ID"
├── residuals.compacted.pt              # uint8  [N, 128*nbits/8]
├── residuals.repacked.compacted.pt     # uint8  비트 역순 + LUT 변환본 (커널이 실제 사용)
└── ivf.pid.pt                          # (공유) WARP 검색은 로드하지 않음
```

`codes.compacted.pt`의 이름은 오해하기 쉽습니다. 센트로이드-major 순서로 정렬된 각 임베딩의
**패시지 ID**가 들어 있습니다. 센트로이드별 구간은 `sizes`의 누적합인 `offsets_compacted`로 구합니다.

---

## 4. 실험 파라미터 전체 레퍼런스

### 4.1 검색 품질/속도 knob

| 파라미터 | 기본값 | 정의 위치 | 의미 |
|---|---|---|---|
| `nprobe` | 16 | `warp/engine/config.py:28` | 질의 토큰당 복원할 센트로이드 셀 수. `[32, nprobe]` 텐서 크기와 1단계 머지 트리 크기를 결정 |
| `t_prime` | `None` (자동) | `config.py:29` | MSE 추정용 누적 클러스터 크기 임계값. 자동: `K ≤ 2^16`이면 `int(sqrt(8*N_emb)/1000)*1000`, 아니면 `k>100 → 100k / else 50k` |
| `bound` | 128 | `config.py:37` | WARP-SELECT `std::partial_sort`의 **정렬 깊이**. `nprobe ≤ bound` 필수이며 `t_prime`이 크면 더 커야 함 |
| `nbits` | (필수) | `config.py:20` | residual 양자화 비트. **엔드투엔드로는 2 또는 4만 동작** |
| `document_top_k` (`k`) | 100 | `config.py:27` | 반환 문서 수. 자동 `t_prime` 정책의 인덱스로도 쓰임 |
| `num_threads` | 1 | `latency_runner.py` | 엔진 선택 + `at::parallel_for` / `task_graph` 워커 수 |
| `fused_ext` | `True` | `config.py:33` | 병렬 경로에서 복원+머지 융합 커널 사용 여부. 직렬 경로에서는 무시 |
| `runtime` | `None` | `config.py:42` | 질의 인코더 백엔드 |

### 4.2 `bound`와 `t_prime`의 결합 관계 (매우 중요)

`warp_select_centroids.cpp:64-71`:

```cpp
int32_t cumsum = 0, idx = 0;
while (cumsum < t_prime) {
    cumsum += sizes_ptr[centroid_idx[idx++]];
    assert(!(cumsum < t_prime && idx >= bound));   // ← 여기
}
```

`std::partial_sort`는 앞쪽 `bound`개만 정렬합니다. 그 너머의 `centroid_idx`는 **정렬되어 있지 않습니다.**
따라서:

- `t_prime`이 커지면 누적에 필요한 센트로이드 수가 늘고, `bound`를 넘으면 assert가 터집니다
  (`NDEBUG`가 정의되지 않으므로 assert는 살아 있습니다).
- assert를 없애더라도 `bound` 너머는 미정렬이라 **MSE 추정치가 조용히 틀려집니다.**

이것이 기존 config에서 품질 스윕(`warp_eval_dev_sets.json`, `t_prime` 최대 100,000)이 `bound: 3200`을,
지연시간 측정(`warp_scale_*`, `warp_eval_runtimes`)이 `bound: 196`을 쓰는 이유입니다.

> **결론**: `bound`가 다른 실행끼리는 지연시간을 비교할 수 없습니다.
> `bound`는 `top-k Precompute` 스텝의 비용을 직접 좌우하는 순수 성능 knob이기도 합니다.

### 4.3 인덱스 빌드 knob

| 파라미터 | 기본값 | 조정 방법 |
|---|---|---|
| `nbits` | — | `utils.py -n {2,4}` (CLI는 1/8도 받지만 `convert_index`가 거부) |
| `K` (`num_partitions`) | `2^floor(log2(16*sqrt(N_emb)))` | **설정 불가** — `warp/indexer.py:66`이 `partitions=None`을 강제. 소스 수정 필요 |
| `kmeans_niters` | 4 | `ColBERTConfig` |
| `index_bsize` | 64 | `ColBERTConfig` (참고: `indexer.py:66`의 `bsize=64`는 무시됨) |
| `nranks` | `utils.py`에서 4 하드코딩 | 청크 크기 `min(25000, 1+len//nranks)`에도 영향 |
| 샘플링 상수 | `16*sqrt(120*N)`, heldout 5%/최대 5만 | `collection_indexer.py:122,272` 하드코딩 |
| seed | launcher 12345, faiss 123 | 고정 |

### 4.4 필수 환경 변수 (`.env`)

```sh
INDEX_ROOT=...              # 인덱스 저장 위치
EXPERIMENT_ROOT=...         # ColBERT 실험 산출물
BEIR_COLLECTION_PATH=...    # BEIR 데이터셋 루트
LOTTE_COLLECTION_PATH=...   # LoTTE 데이터셋 루트

# 런타임별 (해당 runtime 사용 시에만)
ONNX_MODEL_DIR=...
TORCHSCRIPT_MODEL_DIR=...
OPENVINO_MODEL_DIR=...
```

모두 `os.environ[...]`로 읽으므로 없으면 `KeyError`입니다. `load_dotenv()`는
`utils.py`, `warp/engine/setup.py`, `utility/index_sizes.py`에서만 호출됩니다.
직접 스크립트를 짤 때는 `load_dotenv()`를 명시적으로 부르십시오.

---

## 5. 실험 하네스 사용법

### 5.1 인덱스 빌드

```sh
# BEIR 데이터셋 추출
python utility/extract_collection.py -d nfcorpus -i "$BEIR_COLLECTION_PATH" -s test

# 인덱스 빌드 (PLAID 빌드 + WARP 변환이 한 번에)
python utils.py index -c beir  -d nfcorpus -s test -n 4
python utils.py index -c lotte -d pooled -t search -s test -n 4
```

`scripts/build_indexes.sh`는 **`nbits=4`, `split=test`만** 빌드합니다.
기존 config 중 상당수가 요구하는 `nbits=2`와 `dev` 스플릿 인덱스는 수동으로 빌드해야 합니다.

> **CPU 전용 머신**: `utils.py`는 `nranks=4`를 하드코딩하는데, 멀티 랭크 인덱싱은
> torch.distributed 집합 연산을 사용하므로 CUDA 없는 환경에서 깨집니다.
> `scripts/build_index_cpu.py`가 `nranks=1`로 같은 인덱스를 빌드합니다.

### 5.2 실험 실행

```sh
python executor.py -c experiments/configs/<name>.json     # 실행
python executor.py -c ... -i                              # "<미완료 수> <전체 수>" 출력만
python executor.py -c ... -o                              # 기존 결과 파일 덮어쓰기
python executor.py -c ... -w 8                            # 병렬 워커 수 (latency 타입은 무시)
```

결과는 `experiments/results/<name>.json`에 **매 config 완료마다 전체 파일을 다시 씁니다**
(증분 체크포인팅, 완료 순서대로 기록).

### 5.3 어떤 축이 격자 전개(스윕) 가능한가

`_expand_configs`(`utility/executor_utils.py:46-78`)는 8중 중첩 루프를 돕니다.
**리스트를 주면 스윕되는 키**와 **스칼라로만 취급되는 키**가 나뉩니다:

| 스윕 가능 (리스트 허용) | 스칼라 전용 |
|---|---|
| `datasets`, `nbits`, `nprobe`, `t_prime`, `document_top_k`, `runtime`, `num_threads`, `fused_ext` | `bound`, `datasplit` |

`bound`와 `datasplit`은 `_expand_configs`가 루프 없이 그대로 `_make_config`에 넘깁니다.
따라서 **`bound`를 스윕하려면 값마다 별도 config 파일을 만들거나 하네스를 조금 고쳐야 합니다**(§7.2).

또한 `fused_ext`는 `num_threads != 1`일 때만 config dict에 키로 들어갑니다
(`_make_config:42-43`). `num_threads == 1`이면 조용히 `True`로 강제되고 키 자체가 생략됩니다.

### 5.4 실험 타입 3종

| type | 실행 방식 | 산출물 |
|---|---|---|
| `index_size` | 병렬, 인프로세스 | 디스크 상 WARP 인덱스 바이트 수 |
| `metrics` | 병렬, 서브프로세스 1회 | 검색 품질 지표 + 인덱스 통계 |
| `latency` | **순차** (타이밍 간섭 방지), 서브프로세스 `num_runs`회 | 스텝별 지연시간 리스트 + 지표 |

`latency`는 `num_runs`회 반복 후 **지표가 완전히 동일한지 assert**합니다.
비결정적 검색은 실험을 크래시시킵니다.

### 5.5 서브프로세스 프로토콜

`spawn_and_execute`는 자식 stdout의 **마지막 줄이 정확히 `#> Done`**이고
**끝에서 두 번째 줄이 JSON**이라고 가정합니다. 자식이 끝에 아무거나 print하면
부모가 `AssertionError`로 죽습니다. `stderr`는 캡처되지 않아 디버깅이 어렵습니다.

---

## 6. 기존 실험 config 9종 해설

| 파일 | type | 격자 크기 | 목적 |
|---|---|---|---|
| `warp_eval_dev_sets.json` | metrics | 9 ds × nbits{2,4} × nprobe(10) × t_prime(14) = **2520** | 품질 파레토 프론티어에서 운영점 선택 (`bound=3200`, `k=1000`) |
| `warp_eval_dev_sets_gcloud.json` | latency | 7 ds × nprobe{8,16,32} × threads{1,2,4,8} = **84** | GCloud 지연시간 (ONNX.PREPROCESS, `bound=196`) |
| `warp_eval_runtimes.json` | latency | 4 ds × 7 runtime × k{100,1000} × threads(5) = **280** | 인코더 런타임 비교 |
| `warp_scale_datasets.json` | latency | 5 ds × nprobe(3) = **15** | 코퍼스 크기별 지연시간 스케일링 |
| `warp_scale_threads.json` | latency | lotte.pooled × nprobe(4) × threads(5) = **20** | 스레드 스케일링 |
| `xtr_warp_eval_test_sets.json` | latency | 12 ds × nbits{2,4} × nprobe(5) = **120** | 논문 메인 테이블 |
| `xtr_warp_eval_test_sets_16.json` | latency | **3** | 16 스레드 스팟 체크 |
| `xtr_warp_index_sizes_{dev,test}_sets.json` | index_size | 18 / 24 | 인덱스 크기 |

---

## 7. 아직 측정되지 않은 실험 기회

기존 config가 **한 번도 스윕하지 않은** 축들입니다. 새로운 결과를 얻을 여지가 여기 있습니다.

### 7.1 `fused_ext` 융합 커널의 실제 이득 — 미측정

하네스는 `fused_ext`를 완전히 지원합니다 (`executor_utils._make_config`가 `num_threads != 1`일 때
키를 생성). 그런데 **어떤 config JSON도 이 값을 명시하지 않아 항상 기본값 `True`로만 돌았습니다.**

`parallel_fused_decompress_merge.cpp`는 복원 태스크와 머지 DAG를 하나의 `task_graph`로 합쳐
복원과 머지가 스레드 간에 인터리빙됩니다. 비융합 경로는 두 커널 사이에 암묵적 배리어가 생깁니다.
스레드 수와 `nprobe`에 따라 이득이 어떻게 변하는지가 자연스러운 질문입니다.

이 실험은 하네스가 이미 완전히 지원하므로 **코드 수정 없이** 바로 돌릴 수 있습니다.
`experiments/configs/warp_fused_ext_ablation.json`으로 추가해 두었습니다
(3 데이터셋 × nprobe{16,32} × threads{2,4,8,16} × fused_ext{true,false} = **48 config**).

```sh
python executor.py -c experiments/configs/warp_fused_ext_ablation.json
```

비용 참고: `latency` 타입은 순차 실행이고 config당 `num_runs=3`회 서브프로세스를 띄우므로
총 144회 실행입니다. `lotte.pooled`는 인덱스 로딩만으로도 오래 걸리니,
먼저 `beir.nfcorpus` 단독으로 줄여 파이프라인을 검증한 뒤 확장하는 것을 권합니다.

분석 관점: `fused_ext=False`일 때는 `Decompression`과 `Build Matrix` 스텝이 분리되어 계측되고,
`True`일 때는 모든 시간이 `Build Matrix`에 몰립니다(§3.2). 따라서 **스텝별이 아니라
두 스텝의 합**을 비교하고, 스레드 수가 늘수록 융합의 이득이 커지는지(배리어 제거 효과)를 보십시오.

### 7.2 `bound` 민감도 — 미측정

`bound`는 `t_prime`의 상한을 제약하는 정확성 제약이면서, 동시에 `partial_sort` 깊이로서
`top-k Precompute` 스텝의 **순수한 지연시간 knob**입니다. 어떤 config도 이를 스윕하지 않습니다.

핵심 질문: 주어진 `t_prime`에 대해 assert를 넘기지 않는 **최소 `bound`**는 얼마이고,
`bound=196`에서 그 최소값으로 낮추면 지연시간이 얼마나 개선되는가?

주의사항 두 가지:

1. **`bound`는 하네스에서 스윕할 수 없습니다** (§5.3). 값마다 별도 config 파일을 만들거나,
   `_expand_configs`에 `bound` 루프를 추가하는 작은 패치가 필요합니다:

   ```python
   # utility/executor_utils.py  — bound를 스윕 축으로 승격시키는 최소 변경
   if not isinstance(bound, list):
       bound = [bound]
   # ... 그리고 fused_ext 루프 안쪽에 한 겹 더:
   for bound_value in bound:
       configs.append(_make_config(..., bound=bound_value, ...))
   ```

2. `bound`가 너무 작으면 `warp_select_centroids.cpp:70`의 assert로 크래시합니다.
   `t_prime`을 명시적으로 고정한 뒤 `bound`를 내려가며 안전한 하한을 먼저 탐색하십시오.

### 7.3 `t_prime` × `document_top_k` 상호작용 — 부분적으로만 측정

자동 `t_prime` 정책은 `k > 100`에서 값을 2배로 만듭니다 (`T_PRIME_MAX`). 그런데
`warp_eval_runtimes.json`은 `k ∈ {100, 1000}`를 스윕하면서 `t_prime`을 명시하지 않습니다.
따라서 그 실험의 `k=100` vs `k=1000` 비교에는 **`k` 효과와 `t_prime` 2배 효과가 섞여 있습니다.**

`t_prime`을 명시적으로 고정하고 `k`만 스윕하면 두 효과를 분리할 수 있습니다.

### 7.4 센트로이드 수 `K` — 소스 수정 필요

`K = 2^floor(log2(16*sqrt(N_emb)))`는 하드코딩입니다. `warp/indexer.py:66`의
`partitions=None` 강제를 풀면 `K`를 실험 변수로 만들 수 있습니다.
`K`는 `Candidate Generation` GEMM 크기, `bound` 정렬 비용, 클러스터 평균 크기(복원 비용),
그리고 자동 `t_prime` 정책의 분기(`K ≤ 2^16`)를 **동시에** 바꾸므로 흥미롭지만 교란 변수가 많습니다.

`warp_select_centroids.cpp`는 `__builtin_popcount(num_centroids) == 1`을 assert하므로
**`K`는 반드시 2의 거듭제곱**이어야 합니다.

### 7.5 컴파일 플래그 / 수치 정밀도

C++ 확장은 `-march=native -ffast-math -mavx2 -mfma -mbmi2`로 JIT 컴파일됩니다
(`index_storage.py:120-124`, 하드코딩). `-ffast-math`는 부동소수점 재결합을 허용하므로
**top-k 경계의 동점 처리가 머신마다 달라질 수 있습니다.** `-ffast-math`를 뺀 빌드와
결과를 비교하면 수치적 재현성의 한계를 정량화할 수 있습니다.

이는 `latency` 타입이 `num_runs` 간 지표 동일성을 assert하는 것과도 연결됩니다
(같은 머신 내에서는 결정적이지만, 머신 간에는 보장되지 않습니다).

### 7.6 `task_graph` 스케줄링 전략

`0bd9891` (lockless task graph) 커밋 이전에는 mutex + condition_variable 큐였습니다.
현재 구현은 리프 태스크만 큐에 넣고, 마지막 선행 태스크를 끝낸 스레드가 후속 태스크를
**즉시 이어서 실행**하는 체이닝 방식입니다 (`task_graph.hpp`). 워크 스틸링이나
NUMA 인지 스케줄링과 비교할 여지가 있습니다.

---

## 8. 실험을 망치는 함정들

### 8.1 반드시 알아야 할 것

1. **`batched=True`는 동작하지 않습니다.** `warp/engine/searcher.py:44`가
   `self.config.onnx`를 참조하는데 `WARPRunConfig`에는 `onnx` 필드가 없습니다(`runtime`입니다).
   `AttributeError`가 납니다. 저장소 내 모든 하네스는 `batched=False`를 씁니다.
   배치 인코딩 실험을 하려면 이 줄을 먼저 고쳐야 합니다.

2. **`warp/engine/setup.py:8`의 오타**: `CUDA_VISBLE_DEVICES` (I 누락).
   즉 이 모듈을 import해도 **GPU가 숨겨지지 않습니다.** GPU가 보이면 `Searcher`가
   `use_gpu=True`가 되고 `IndexScorerWARP.__init__`의 `assert not use_gpu`에 걸립니다.
   직접 스크립트를 쓸 때는 `utility/latency_runner.py:3`처럼 torch import **전에**
   `os.environ["CUDA_VISIBLE_DEVICES"] = ""`를 설정하십시오.

3. **스레드 수는 `WARPSearcher` 생성 전에 확정해야 합니다.** 그리고 OMP/MKL 환경변수는
   **torch import 전에** 설정해야 실효가 있습니다.

4. **BEIR 평가는 `collection_map.json`에 의존합니다.** 이 파일이 `collection.tsv` 옆에 없으면
   정수 pid로 채점되어 **지표가 조용히 0에 가까워집니다.** 에러가 나지 않습니다.

5. **결과 파일은 재개되지 않습니다.** `-o` 없이 기존 파일이 있으면 assert 실패,
   `-o`를 주면 **기존 결과 전체가 삭제**되고 `[]`로 초기화됩니다.
   `-i`는 몇 개가 빠졌는지 알려줄 뿐 부분 재실행 기능은 없습니다.

6. **`index_sizes.safe_index_size`는 모든 예외를 삼킵니다.** 인덱스가 없으면
   에러가 아니라 `index_size_bytes: null`로 조용히 기록됩니다.

### 8.2 평가 지표 관련

- **MRR은 이 저장소 어디에도 구현되어 있지 않습니다.**
- BEIR: `ndcg_cut@{5,10,50,100}`, `map_cut@...`, `recall@...` (pytrec_eval, 매크로 평균)
- LoTTE: `success@{5,10,100,1000}`, `recall@...` (자체 구현)
- **`evaluate(qrels, k)`의 `k` 인자는 사실상 무시됩니다** — 내부 `K_VALUES` 루프가 덮어씁니다.
  즉 `document_top_k`를 바꿔도 보고되는 지표의 컷오프는 고정입니다
  (다만 `document_top_k`가 작으면 상위 리스트가 짧아져 큰 컷오프 지표는 영향을 받습니다).
- `WARPQRels`는 qrels만 얻으려고 **BEIR 코퍼스 전체를 다시 로드**합니다. 큰 데이터셋에서 느립니다.

### 8.3 커널 레벨 제약

- `num_centroids`는 **2의 거듭제곱이어야 합니다** (`__builtin_popcount == 1` assert).
- 임베딩 차원은 `constexpr int dim = 128`로 커널에 하드코딩되어 있습니다.
- 머지 커널은 셀 용량 경계를 의도적으로 넘어 다음 셀 버퍼에 씁니다.
  인접·용량 정렬된 범위를 병합하는 이진 트리 구조라서 안전한 것이므로,
  **머지 순서를 바꾸면 메모리가 손상됩니다.**
- `copy_candidate_stride`가 float 배열을 `sizeof(int32_t)`로 memcpy합니다.
  `sizeof(float) == 4`라서 맞는 것이므로 점수 dtype을 바꾸면 깨집니다.
- 마스킹된 질의 토큰은 `cells[scores == 0] = kdummy_centroid`로 처리됩니다.
  **정확히 0.0인 정상 센트로이드 점수도 더미로 리디렉션**됩니다.

---

## 9. 발견된 코드 이슈

### 9.1 `b4417ad` off-by-one 수정이 한 곳을 빠뜨렸습니다

커밋 `b4417ad`("fix off-by-one error in merge")는 MSE 프리픽스 합의 상한을
`max_num_tokens - 1` → `max_num_tokens`로 고쳤고, 3개 파일을 수정했습니다:

- `merge_candidate_scores.cpp:125` ✅ 수정됨
- `parallel_merge_candidate_scores.cpp:171` (task 경로) ✅ 수정됨
- `parallel_fused_decompress_merge.cpp:184` ✅ 수정됨

그런데 `parallel_merge_candidate_scores.cpp` 안에 **중복 정의된 직렬 폴백**
`merge_candidates_tokens`의 132번째 줄은 여전히 옛 코드입니다:

```cpp
// parallel_merge_candidate_scores.cpp:132  (직렬 폴백 경로, 미수정)
const float rhs_mse = mse_prefix[std::min(rhs + step_size, max_num_tokens - 1)] - mse_prefix[rhs];
```

이 경로는 `parallel_merge_candidate_scores.cpp:237`의 `if (at::get_num_threads() == 1)`
분기에서만 실행됩니다. 정상적으로는 `ParallelIndexScorerWARP` 생성자가
`torch.get_num_threads() != 1`을 assert하므로 도달 불가에 가깝지만,
**searcher 생성 후 스레드 수를 1로 바꾸면 조용히 옛 (틀린) 대치 로직이 쓰입니다.**
스레드 수를 런타임에 조정하는 실험을 계획한다면 주의가 필요합니다.

### 9.2 `batched=True` 경로의 `AttributeError`

`warp/engine/searcher.py:44` — 8.1의 1번 항목 참조. 사실상 죽은 코드 경로입니다.

### 9.3 `CUDA_VISBLE_DEVICES` 오타

`warp/engine/setup.py:8` — 8.1의 2번 항목 참조.

### 9.4 OpenVINO 런타임의 비교 공정성

커밋 `3eacf4b`("use OVModelForSeq2SeqLM for OpenVINO") 이후 OpenVINO 경로는
**T5 인코더만** OV 그래프로 실행하고, 128차원 선형 투영 + 패딩 마스크 + L2 정규화는
`XTROpenVinoModel.__call__` 안에서 **PyTorch로** 수행합니다.
반면 ONNX/TorchScript/CoreML은 이 연산들이 모두 그래프에 포함되어 있습니다.

즉 `warp_eval_runtimes.json`의 OpenVINO 수치에는 다른 런타임에 없는
per-call PyTorch 오버헤드가 포함되어 있습니다. 런타임 비교 실험을 재현하거나
확장할 때 이 비대칭성을 감안해야 합니다. 같은 커밋에서 OpenVINO의 양자화 옵션도
제거되어 러너 문자열이 `OPENVINO.<QUANT>`에서 `OPENVINO`로 바뀌었습니다.

---

## 10. 환경 세팅 체크리스트

```sh
# 1. conda 환경
conda env create -f conda_env_cpu.yml    # 또는 conda_env.yml (GPU)
conda activate warp

# 2. .env 작성 (§4.4)

# 3. 데이터셋 준비
python utility/extract_collection.py -d nfcorpus -i "$BEIR_COLLECTION_PATH" -s test
# LoTTE는 수동 다운로드 후 $LOTTE_COLLECTION_PATH에 압축 해제

# 4. 인덱스 빌드 (GPU 강력 권장)
bash scripts/build_indexes.sh            # nbits=4, split=test만 빌드함에 유의

# 5. 첫 실행 시 C++ 확장 JIT 컴파일 (수 분 소요, ~/.cache/torch_extensions에 캐시)
export WARP_LOAD_TORCH_EXTENSION_VERBOSE=True   # 컴파일 로그 확인용
```

### 요구 사항

- **CPU**: x86-64 + AVX2 + BMI2 (커널이 `-mavx2 -mbmi2 -march=native`로 컴파일됨).
  ARM/Apple Silicon에서는 이 플래그들을 수정해야 합니다.
- **C++17 툴체인** + ninja (torch cpp_extension JIT용)
- **GPU**: 인덱스 빌드에만 필요 (검색은 CPU 전용). CPU만으로도 빌드되지만 매우 느립니다.
- **메모리**: 인덱스 전체가 RAM에 상주합니다 (`residuals.compacted.pt`와
  `residuals.repacked.compacted.pt`가 **둘 다** 로드됨). `lotte.pooled`(2.4M 문서)는 상당한 RAM이 필요합니다.
- **디스크**: `convert_index`는 기본적으로 제자리에 변환본을 추가하므로
  residual 저장량이 대략 2배가 됩니다.

### 데이터셋 규모 (실험 계획 시 참고)

작은 것부터: `beir.nfcorpus` (3.6K 문서) < `beir.scifact` (5.2K) < `beir.scidocs` (25K)
< `beir.fiqa` (57K) < `beir.webis-touche2020` (382K) < `beir.quora` (523K)
< LoTTE 개별 도메인 < `lotte.pooled` (2.4M).

리소스가 제한된 환경에서 스모크 테스트를 하려면 `beir.nfcorpus`부터 시작하십시오.

---

## 11. 커스텀 실험 스크립트 템플릿

하네스를 거치지 않고 직접 검색을 돌릴 때 반드시 지켜야 할 순서입니다:

```python
import os
# (1) torch import 전에 CPU 강제 + 스레드 환경변수 설정
os.environ["CUDA_VISIBLE_DEVICES"] = ""      # setup.py의 오타 버전을 믿지 말 것
NUM_THREADS = 1
for var in ["MKL", "OMP", "OPENBLAS", "NUMEXPR", "VECLIB_MAXIMUM"]:
    os.environ[f"{var}_NUM_THREADS"] = str(NUM_THREADS)
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
os.environ["KMP_AFFINITY"] = "disabled"

from dotenv import load_dotenv
load_dotenv()                                 # warp.engine.*만 import하면 자동 로드 안 됨

import torch
torch.set_num_threads(NUM_THREADS)            # (2) Searcher 생성 전에 확정 — 엔진 선택 기준

from warp.engine.config import WARPRunConfig
from warp.engine.searcher import WARPSearcher
from warp.data.queries import WARPQueries
from warp.utils.tracker import ExecutionTracker

config = WARPRunConfig(
    collection="beir", dataset="nfcorpus", datasplit="test",
    nbits=4, nprobe=16, t_prime=None, bound=128, k=100,
    runtime=None,          # 기본 PyTorch 인코더
)

searcher = WARPSearcher(config)               # (3) 여기서 C++ 확장 JIT 컴파일
queries = WARPQueries(config)
tracker = ExecutionTracker(steps=[
    "Query Encoding", "Candidate Generation",
    "top-k Precompute", "Decompression", "Build Matrix",
])

# (4) batched=False 필수 — batched=True는 AttributeError (§9.2)
rankings = searcher.search_all(queries, k=config.k, batched=False, tracker=tracker)
print(rankings.evaluate(queries.qrels, config.k))
print(tracker.as_dict())
```

---

## 부록: 파일별 빠른 참조

### C++ 커널 (7개 + 헤더 2개)

| 파일 | 노출 심볼 | 역할 |
|---|---|---|
| `search/warp_select_centroids.cpp` | `warp_select_centroids_cpp` | 직렬 WARP-SELECT + MSE |
| `search/decompress_centroids.cpp` | `decompress_centroids_{2,4}_cpp` | 직렬 LUT 복원 |
| `search/merge_candidate_scores.cpp` | `merge_candidate_scores_cpp` | 직렬 2단계 머지 + top-k |
| `search/annotated_stride_view.hpp` | — | 셀 단위 zero-copy 뷰 |
| `parallel/task_graph.hpp` | — | lock-free 단일 후속자 DAG 스케줄러 |
| `parallel/parallel_warp_select_centroids.cpp` | `parallel_warp_select_centroids_cpp` | `at::parallel_for` 병렬 SELECT |
| `parallel/parallel_decompress_centroids.cpp` | `parallel_decompress_centroids_{2,4}_cpp` | 셀 단위 병렬 복원 |
| `parallel/parallel_merge_candidate_scores.cpp` | `parallel_merge_candidate_scores_cpp` | task_graph 머지 (+직렬 폴백) |
| `parallel/parallel_fused_decompress_merge.cpp` | `parallel_fused_decompress_merge_{2,4}_cpp` | 복원+머지 융합 (병렬 기본값) |

### 런타임 백엔드

| 문자열 | 클래스 | 비고 |
|---|---|---|
| `null` | PyTorch `XTR` | 기본값 |
| `TORCHSCRIPT` | `XTRTorchScriptModel` | `config.num_threads == torch.get_num_threads()` assert |
| `ONNX.NONE` | `XTROnnxModel` | 순수 ONNX 내보내기 |
| `ONNX.PREPROCESS` | 〃 | `quant_pre_process`만 적용 — **대부분의 config가 쓰는 기본 선택** |
| `ONNX.DYN_QUANTIZED_QINT8` | 〃 | 동적 QInt8 가중치 양자화 |
| `ONNX.QUANTIZED_QATTENTION` | 〃 | `optimize_model('bert', heads=12, hidden=768)` |
| `OPENVINO` | `XTROpenVinoModel` | 인코더만 OV, 나머지는 PyTorch (§9.4) |
| `CORE_ML` | `XTRCoreMLModel` | macOS 전용, `USE_CORE_ML=False` 하드코딩이라 소스 수정 필요 |

모든 대체 런타임은 **고정 입력 형상 `(batch_size=1, 32)`**으로 내보내지므로
질의 인코더 전용입니다. 문서 인코딩(인덱싱)은 반드시 `runtime=None`이어야 합니다.
