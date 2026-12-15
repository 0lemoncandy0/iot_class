# ELFInsight 논문 재현

`../ELFInsight_work` 저장소에 남아 있는 실험 기록과 코드를 사용합니다. 샘플은 정적 분석만 하고 실행하지 않습니다.

## 실행

```bash
cd /home/bob/iot_presentation/reproduction

# 1) 논문 결과 검증: Table 5, 6, 8 + Fig. 10, 11, 13-15  →  output/
.venv/bin/python reproduce_paper_results.py

# 2) 라이브 시연
.venv/bin/python vex_ir_demo.py --part 1   # Fig. 5: x86/ARM/MIPS/PPC → 같은 VEX-IR
.venv/bin/python vex_ir_demo.py --part 2   # Fig. 8 / Table 4: Bofishy 17차원 특징
```

`.venv`가 없으면 아래 명령으로 다시 만듭니다.

```bash
uv venv .venv && VIRTUAL_ENV=$PWD/.venv uv pip install numpy matplotlib scikit-learn angr networkx pyelftools igraph
```

## 정상 바이너리 수집과 특징 추출

```bash
# Debian 12 armel/mipsel 정상 바이너리 각 1000개 (논문 5.1.2 필터: MD5 중복 제거, 1KB~5MB, ELF 검증)
.venv/bin/python -I collect_debian_benign.py --out ../dataset/benign_debian --per-arch 1000

# 특징 추출 (이어서 실행 가능, 바이너리당 제한 시간 900초)
.venv/bin/python -I extract_dataset.py --dataset ../dataset/benign_debian
```

```bash
# angr가 분석하지 못한 파일을 제외하고, 다시 수집·추출해 1000개를 채웁니다 (status가 0을 반환할 때까지 반복)
.venv/bin/python -I finalize_dataset.py exclude-failed --dataset ../dataset/benign_debian
.venv/bin/python -I finalize_dataset.py status --dataset ../dataset/benign_debian

# 패키지 단위로 80:20 분할한 뒤, 학습 세트로 min-max 정규화값을 구합니다 (블록 최대 18,000개)
.venv/bin/python -I finalize_dataset.py split --dataset ../dataset/benign_debian
.venv/bin/python -I finalize_dataset.py normalize --dataset ../dataset/benign_debian --max-bb 18000
```

`extract_dataset.py`는 한 번 분석해서 두 형식을 함께 저장합니다.
- `raw/`: 저자 형식. 저자 추출기와 출력이 같습니다(`--verify`로 확인).
- `vec17/`: 논문 Table 4 형식. 블록마다 주소 1개 + 17차원 특징입니다.

## 오토인코더 학습 (`dr17_torch.py`)

DeepReflect `autoencoder.py`와 같은 모델(파라미터 368,221,173개)을 PyTorch로 옮겼습니다. 바꾼 것은 입력 특징 수 하나(18 → 17)입니다. 같은 가중치를 넣으면 Keras 모델과 출력 차이가 최대 6.6e-7입니다.

학습 설정은 논문과 DeepReflect 기본값을 따릅니다: kernel 24, stride 1, 블록 18,000개, batch 10, Adam(학습률 1e-4, 2에폭마다 1/10), MSE, 10에폭, val_mse가 가장 낮은 모델 저장.

CPU에서 PyTorch 기본 합성곱의 역전파가 매우 느려서(넓은 층에서 초당 약 100억 회 계산) 같은 계산을 행렬곱으로 하는 `SameConv1d`를 넣었습니다. 바이너리 1개 학습 시간: TensorFlow 632초, PyTorch 기본 83초, `SameConv1d` 약 11초.

```bash
uv venv .venv-train --python 3.12
VIRTUAL_ENV=$PWD/.venv-train uv pip install "tensorflow-cpu==2.20.0" numpy psutil
VIRTUAL_ENV=$PWD/.venv-train uv pip install "torch==2.9.1" --index-url https://download.pytorch.org/whl/cpu

.venv-train/bin/python -I dr17_torch.py bench                       # 속도·메모리 측정
.venv-train/bin/python -I dr17_torch.py train --out runs/sub480_e10 --n-train 480 --n-test 120
tail -f runs/sub480_e10/train.log                                    # 진행 상황
```

같은 명령을 다시 실행하면 `last.pt`(30분마다 저장)부터 이어서 학습합니다. 결과는 `runs/<이름>/`에 저장됩니다: `dr17_best.pt`, `history.csv`, `train_files.txt`, `test_files.txt`.

## 악성코드 평가와 결과 페이지

```bash
# Bofishy: 학습 전 모델(대조군, 학습 시작 가중치)과 학습한 모델
.venv/bin/python -I evaluate_sample.py ../ELFInsight_work/bofishy_output.elf --mal main --model untrained --out output/eval_bofishy_untrained
.venv/bin/python -I evaluate_sample.py ../ELFInsight_work/bofishy_output.elf --mal main --model runs/sub480_e10/dr17_best.pt --out output/eval_bofishy_trained

# 결과 페이지 다시 만들기 (논문 수치, 재계산 값, 학습 기록, 평가 결과를 읽어 report/index.html 생성)
.venv/bin/python -I build_report.py
```

`evaluate_sample.py`는 학습 데이터와 같은 추출기로 특징을 뽑습니다. 그다음 블록별 복원 오차를 구하고, 함수 점수(블록 오차 평균)를 매긴 뒤, 정답 함수로 ROC/AUC와 TPR 80% 임계값을 계산합니다. 악성 샘플은 정적으로만 분석합니다.

## 전체 실험 자동 실행 (`run_queue.sh`, `start_all.sh`)

순서: 본 모델(10에폭) → DR-ARM(5에폭) → **새 샘플(Gafgyt 6개) 평가** → DR-MIPS(5에폭)와 새 샘플 평가. 한 번에 모델 하나만 학습합니다.
11/29에 일정을 줄이면서 비교 모델은 5에폭만 학습하고, 특징 제거 4개(Table 8)는 건너뛰기로 했습니다. 학습률은 에폭 번호로만 정해지므로 5에폭 학습은 10에폭 학습의 앞 5에폭과 같습니다.
학습이 중간에 멈추면 마지막 체크포인트에서 다시 시작하고(작업당 최대 3번), 끝난 작업은 건너뜁니다.

```bash
./start_all.sh                                    # 시작 또는 이어서 실행 (여러 번 실행해도 안전, Xen 부팅이면 시작하지 않음)
tail runs/queue.log; tail -1 runs/*/train.log     # 진행 상황
systemctl --user stop elfinsight-queue 'elfinsight-*'   # 모두 멈춤 (큐도 함께 멈춰야 다시 시작되지 않음)
```

재부팅 후 로그인하면 `elfinsight-autostart.service`(사용자 서비스)가 `start_all.sh`를 실행합니다.
끄기: `systemctl --user disable elfinsight-autostart`

새 샘플 정답: `samples/gafgyt_*/labels_fixed.txt` (채점 전에 확정, 근거는 `prep_samples.py`가 만든 `prep_functions.tsv`).
DR-ARM 평가가 끝난 뒤 `labels.txt`로 복사해야 평가 대상이 되며, 결과는 `output/evals/<샘플>/<모델>/`에 저장됩니다.
공식 정답이 아니라 함수 이름과 호출 관계를 보고 직접 정한 것입니다. 샘플은 실행하지 않고 정적 분석만 합니다.

## 특징 추출 속도 개선 (`extract_features_fast.py`)

`extract_features_fast.py`는 저자 추출기(`raw_feature_extraction_26oct2025.py`)를 그대로 실행합니다. 바꾼 건 betweenness 계산 하나로, 느린 networkx 대신 C로 구현된 igraph를 씁니다. 결과값은 저자 방식과 같습니다(`--verify`로 확인).

```bash
.venv/bin/python extract_features_fast.py --verify <elf> ...                # 저자 방식과 값 비교
.venv/bin/python extract_features_fast.py --input-dir <elf폴더> --output-dir <raw폴더>
```

모델 입력 블록 수 상한은 논문 5.3.6절대로 18,000개로 둡니다. 저자 실험 로그는 20,000개(DeepReflect 기본값)를 썼습니다.

## 결과 파일 (`output/`)

| 파일 | 내용 |
|---|---|
| `results.md` | 논문 수치와 재계산 값 비교표 |
| `fig10_bpfdoor_vex_roc.png`, `fig11_bofishy_vex_roc.png` | 제안 모델 ROC |
| `fig13_bpfdoor_roc.png`, `fig14_bofishy_roc.png`, `fig15_mirai_roc.png` | VEX-IR와 DR-MIPS/DR-ARM 비교 ROC |
| `bofishy_output_features17.csv` | Bofishy 기본 블록별 17차원 특징 |

## 재현되지 않는 부분

- **Table 8 ablation**: Bofishy 구조 특징 제거(no-structural) 결과 0.636만 기록이 있습니다.

Mirai(Table 5·6, Fig. 15)는 `23nov2025_testing_mirai_old_files.zip`에 든 블록 MSE, 함수 목록, 정답 파일로 계산해 재현했습니다. 계산 방식은 DeepReflect의 `roc.py`와 같습니다. Fig. 15의 DR-ARM/DR-MIPS 곡선은 제안 모델과 같은 점수에 정답 파일만 바꾼 결과와 일치합니다. 자세한 내용은 `output/results.md`의 "Fig. 15 데이터 출처 확인"에 있습니다.
- **모델 재학습**: 데이터셋과 학습된 `.h5` 모델이 저장소에 없습니다.
- **특징 범주 매핑**: 원본 `type/` 파일이 없어서 `vex_ir_demo.py`의 명령어/API 범주는 논문 5.3.2 정의를 바탕으로 다시 만들었습니다.
