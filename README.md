# ELFInsight 재현 코드: 실행 절차

이 폴더는 최종 보고서(`report/`)에 쓴 결과를 재현하는 코드입니다. 악성 샘플, 정상 데이터셋, 학습된 모델 가중치, VM 이미지는 **포함하지 않았습니다**(아래 "포함하지 않은 것" 참고). 코드의 경로는 서버 배치(`/data/lemon/...`)를 기준으로 적혀 있습니다.

## 0. 환경

| 항목 | 값 |
|---|---|
| OS | Ubuntu 22.04.5 LTS, kernel 6.8.0-60 |
| CPU | Intel Xeon Gold 5218R 2.10GHz, 2소켓, 80 스레드 |
| RAM | 503 GB |
| GPU | NVIDIA RTX A6000 49 GB × 3, driver 535.309.01, CUDA 12.2 driver |
| Python | 3.11.14 (`/data/lemon/venv`), GPU 학습과 CPU 평가 모두 이 환경 |
| 주요 패키지 | torch 2.9.1+cu126, numpy 2.4.6 (`ELFInsight_gpu/requirements.txt`) |
| 샘플 추출 | 오프라인 VM: QEMU/KVM, Ubuntu 22.04 cloud image, angr (VM 안에서만 사용) |

설치 예:

```bash
python3.11 -m venv venv
venv/bin/pip install "torch==2.9.1" --index-url https://download.pytorch.org/whl/cu126
venv/bin/pip install numpy
```

VM 실행에는 `qemu-system-x86`, `genisoimage`, `cloud-image-utils`가 필요하고, `/dev/kvm`에 접근할 수 있어야 합니다.

## 1. 정상 데이터(Debian) 만들기

1. `ELFInsight_gpu/code/collect_debian_benign.py`: Debian 12 armel·mipsel 패키지에서 ELF를 모읍니다(논문 5.1.2 필터: MD5 중복 제거, 1KB~5MB, ELF 검증). 인터넷이 필요합니다.
2. `ELFInsight_gpu/code/extract_dataset.py`: 블록별 17차원 특징(`vec17/`)과 저자 형식(`raw/`)을 만듭니다. 한 번에 두 형식을 저장합니다.
3. `ELFInsight_gpu/code/finalize_dataset.py exclude-failed | status | split | normalize`: 분석 실패 파일 제외, 패키지 단위 80:20 분할, 학습 세트의 최대값 계산.

## 2. 학습 (GPU)

```bash
ELFInsight_gpu/code/run_full.sh <GPU번호> <시드>     # 1,600개 세트, 6개 모델을 차례로 학습
```

- 모델: DR17 오토인코더(`ELFInsight_gpu/code/dr17_torch.py`, 파라미터 368,221,173개). DeepReflect `autoencoder.py`를 PyTorch로 옮긴 것입니다.
- 학습 설정: kernel 24, 블록 18,000개, batch 10, Adam(1e-4, 2에폭마다 1/10), MSE, 10에폭.
- 이미 학습을 마친 실행은 건너뜁니다. 중단되면 같은 명령으로 이어서 학습합니다.
- 결과: `ELFInsight_gpu/runs_gpu/full_<모델>_s<시드>_e10/` (`dr17_best.pt`, `train.log`).

## 3. 악성 샘플 특징 추출 (오프라인 VM)

샘플은 실행하지 않고, 네트워크와 GPU가 없는 VM에서 정적 분석만 합니다.

```bash
vm/run_offline.sh <작업이름> <입력폴더>       # 입력: <입력폴더>/<이름>/sample.elf 또는 sample.zip + zip_password.txt
```

결과 `out.tar`에는 `features/<이름>/vec17.npy`, `native17.npy`, `functions.json`, `meta.json`이 들어 있습니다.

## 4. 평가

| 목적 | 명령 | 위치 |
|---|---|---|
| 1,600 세트, 시드별 평가(예전 라벨) | `ELFInsight_gpu/eval_server_full/evaluate_full.py` | CPU |
| FirmAE 세트 평가 | `ELFInsight_gpu/eval_server_fw/evaluate_fw.py` | CPU |
| **최종 라벨 기준** 블록 오차 | `eval_merged/score_blocks.py` (`<part> <parts>`) | CPU |
| **최종 라벨 기준** 지표 | `eval_merged/evaluate_merged.py run`, `eval_merged/report.py` | CPU |
| 1,600 세트 시드 2027·2028 최종 라벨 | `eval_merged/score_full_seeds.py score` → `report` | CPU |

**주의**: 평가는 라벨 파일 `eval_merged/units.json`에 맞춰야 합니다. 이 파일은 해시로 잠겨 있고(`SELECTION_RULES_amendment4_final.md`), 스크립트가 해시를 확인합니다. Gafgyt 라벨은 수정 전(`eval_server_*`의 예전 결과)과 수정 후(`eval_merged`)가 다르므로, 보고서에는 `eval_merged`의 값만 쓰십시오.

결과 파일: `eval_merged/full_seeds_summary.csv`(실행·샘플별 지표), `eval_merged/full_seeds_report.md`(요약표).

## 5. elfscan (함수 순위 도구)

```bash
ELFSCAN_PYTHON=venv/bin/python elfscan/elfscan 샘플.zip --password-file 비밀번호.txt --top 10 --json 결과.json
```

VM에서 특징을 뽑고, 호스트에서 CPU로 함수별 점수를 매겨 순위를 냅니다. 샘플 파일은 호스트에서 읽지 않습니다.

## 6. 포함하지 않은 것

- **악성 샘플**: 포함하지 않았습니다. 해시와 선정 규칙은 `code/SELECTION_RULES_amendment4_final.md`와 `code/malware_selection_result.csv`에 있습니다. 샘플은 MalwareBazaar에서 같은 해시로 받아야 합니다(비밀번호 파일 필요).
- **정상 데이터(Debian 바이너리, FirmAE 펌웨어)와 특징 배열**: 용량 때문에 포함하지 않았습니다. 1번 절차로 다시 만들 수 있습니다.
- **학습된 가중치**(`dr17_best.pt`, 각 1.4GB)와 **VM 이미지**(`feat-vm.qcow2` 1.3GB, 기본 이미지 0.7GB): 링크로 따로 제공합니다. [링크 확인 필요]
- **zip 비밀번호 파일**: 포함하지 않았습니다.

## 7. 검증 상태

| 항목 | 상태 |
|---|---|
| 2026 시드 AUC를 저장된 평가와 다시 계산 | 일치 (133/133) |
| 기록된 FirmAE main 평가와 elfscan 출력 | 일치 (446개 함수, 순서·점수 동일) |
| elfscan 전체 경로(VM 추출 → 점수) | 샘플 1개로 확인 |
| 다른 PC에서 설치·실행 | **아직 안 함** (서버에서만 확인) |
| 정상 데이터 수집(Debian 인터넷 접속) | 이 제출물에서 다시 실행하지 않음 |
