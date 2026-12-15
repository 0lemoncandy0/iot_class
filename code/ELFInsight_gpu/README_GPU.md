# ELFInsight: GPU에서 DR-ARM · DR-MIPS 10에폭 학습

## 실행
```bash
unzip ELFInsight_code_data_results.zip && cd ELFInsight_gpu
nvidia-smi                                  # GPU와 다른 사람의 사용 여부 확인
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt             # 서버 CUDA 버전에 맞는 PyTorch가 이미 있으면 생략
python dr17_gpu.py bench --batch-size 2     # 속도와 GPU 메모리 확인
nohup bash run_gpu.sh > run.log 2>&1 &      # DR-ARM → DR-MIPS, 접속을 끊어도 계속 실행
tail -f run.log                             # 진행 상황
```
- 멈추면 `nohup bash run_gpu.sh > run.log 2>&1 &`를 다시 실행하면 됩니다. 마지막 저장 지점부터 이어집니다.
- GPU가 여러 개면 `CUDA_VISIBLE_DEVICES=1 nohup bash run_gpu.sh > run.log 2>&1 &`처럼 고릅니다.
- GPU 메모리가 부족하면 `run_gpu.sh`의 `--epochs 10` 앞에 `--micro 1`을 넣습니다. 배치 크기는 10으로 같습니다.
- 디스크는 모델당 약 6GB가 필요하고, 저장하는 동안에는 약 4.5GB가 더 필요합니다.

## 끝난 뒤 가져올 파일
`runs_gpu/dr_arm_e10/`, `runs_gpu/dr_mips_e10/` 폴더에서 `last.pt`를 뺀 나머지를 노트북의 `reproduction/runs/`에 넣으면
Bofishy와 Gafgyt 샘플을 노트북에서 평가할 수 있습니다. `dr17_best.pt`는 개당 약 1.5GB입니다.

## 폴더
| 위치 | 내용 |
|---|---|
| `dr17_gpu.py`, `run_gpu.sh`, `lists/` | GPU 학습 코드와 파일 목록 (본 모델과 같은 정상 파일 480 / 120개, 모델마다 절반) |
| `data/` | 정상 파일 600개의 특징: `vec17`(본 모델), `native17`(DR-ARM · DR-MIPS) |
| `code/` | 노트북에서 실행한 원본 코드 (경로가 노트북 기준이라 서버에서는 그대로 실행되지 않음) |
| `results/` | 학습 기록, 평가 결과, 웹페이지, 새 샘플의 정답과 함수 목록 |

## 알아둘 점
- 처음부터 10에폭을 학습합니다. 노트북에서 저장한 5에폭 모델에서 이어가지 않습니다.
- 모델 구조, 초기 가중치, 데이터 순서, 학습률은 노트북과 같습니다. 드롭아웃 난수와 GPU 계산 차이로 결과는 조금 다를 수 있습니다.
- GPU에서는 아직 실행해 보지 않은 코드입니다.
- 악성코드 샘플(Bofishy 1개, Gafgyt 6개)은 별도의 `ELFInsight_malware_samples.zip`(암호 `infected`)에 있습니다. **실제 악성코드이므로 절대 실행하지 마세요.** 학습에는 필요하지 않습니다.
- 저자 저장소(`ELFInsight_work`)는 넣지 않았습니다. 서버에서 평가하려면 저자 저장소와 angr 등이 더 필요하고 경로도 고쳐야 해서, 평가는 노트북에서 하는 것이 간단합니다.
