# 11. 참고자료

표시: **[확인]** = 2026-10-08 ~ 10-28 사이 에이전트가 웹에서 직접 열어 내용을 확인함 · **[원본]** = 2026-10-08 원본 문서(REFERENCES.md)에 있던 출처, 에이전트가 별도로 열어 보지 않음 · **[미확인]** = 에이전트 기억에 기댄 인용, 원문 확인 필요. 과목 규칙: 보고서에는 원문을 직접 확인한 것만 쓴다.

## 과목

- [확인] AI 에이전트와 함께하는 프로젝트 형상관리 (임베디드시스템설계 2026-2) — <https://yongsoojoo.github.io/esd2026-agent-workflow/>
- [확인] esd2026-starter 템플릿 (`AGENTS.md`, `topics/vision-laser.md`) — <https://github.com/yongsoojoo/esd2026-starter>
- [원본] 사례 저장소 esd2026-example-beam — <https://github.com/yongsoojoo/esd2026-example-beam>

## 궤적 생성 · 필터

- [원본] Berscheid & Kröger, *Jerk-limited Real-time Trajectory Generation with Arbitrary Target States*, RSS 2021 — <https://arxiv.org/abs/2105.04830> / <https://github.com/pantor/ruckig>
- [원본] Casiez, Roussel, Vogel, *1€ Filter*, CHI 2012 — <https://cristal.univ-lille.fr/~casiez/1euro> / <https://github.com/casiez/OneEuroFilter>

## 비전 서보 · 지연 보상

- [원본] Corke, *Controller Design for High-Performance Visual Servoing* — <https://www.academia.edu/20045890/Controller_Design_for_High_Performance_Visual_Servoing>
- [원본] *A Kalman-Filter-Based Method for Real-Time Visual Tracking of a Moving Object Using Pan and Tilt Platform* — <https://iust.ac.ir/files/ee/farrokhi_0a5f0/journal_papers/j28.pdf>
- [원본] Brashear, *Analysis of Dead Time and Implementation of Smith Predictor Compensation in Tracking Servo Systems for Small UAVs*, NPS — <https://apps.dtic.mil/sti/pdfs/ADA443426.pdf>
- [원본] *Realizing high-speed target tracking by using multi-rate feedforward predictive control for the ATP system*, Defence Technology 2025 — <https://www.sciencedirect.com/science/article/pii/S2214914725000832>
- [원본] *Vision-Based Geolocation of Moving Ground Targets Using Kalman Filtering with a Gimbal Camera on Board a UAV*, Aerospace 2025 — <https://www.mdpi.com/2226-4310/12/12/1065>

## 표적 이동 · 재현 평가 (2026-10-28 조사)

- [확인] Chen et al., *Reproducible Evaluation of Pan-Tilt-Zoom Tracking*, ICIP 2015 — <https://arxiv.org/abs/1505.04502> (온라인 추적은 재현 평가가 어렵다는 문제 제기, 가상 PTZ로 해결)
- [확인·초록] *Autonomous Target Tracking of UAV Using High-Speed Visual Feedback*, Appl. Sci. 2019 — <https://www.mdpi.com/2076-3417/9/21/4552> (로봇팔이 표적을 속도를 바꿔 가며 이동)
- [확인·초록] *Designing, modeling and controlling a novel autonomous laser weeding system* — <https://www.researchgate.net/publication/271432972_Designing_modeling_and_controlling_a_novel_autonomous_laser_weeding_system> (컨베이어로 화분 이동)
- [확인] HEXBUG 경로 예측 프로젝트 — <https://github.com/vivianhylee/robot-path-prediction> (1200초 영상 학습 → 2초 뒤 위치 예측, 예측기 평가 형식 참고)
- [확인] Plotclock (2서보 5절 링크) — <https://www.thingiverse.com/thing:248009>

## 레이저 점 · 빔 추적

- [원본] *Computer vision-based laser communication system for robust optical beam tracking and alignment*, Sci. Rep. 2025 — <https://www.nature.com/articles/s41598-025-17695-7>
- [원본] *Noise adaptive fading Kalman filter for free-space laser communication beacon tracking* — <https://pubmed.ncbi.nlm.nih.gov/27828126/>

## 고속 비전 (Ishikawa 연구실)

- [원본] Hayakawa et al., Optics Express 2015 — <https://opg.optica.org/oe/fulltext.cfm?uri=oe-23-25-31648&id=332945>
- [원본] *Millisecond insect tracking system* — <https://arxiv.org/pdf/2002.12100>

## 실제 시스템

- [원본] TRADOC Pam 34-3, *Joint Laser Designation Procedures* — <https://man.fas.org/dod-101/sys/smart/docs/p34-3.htm>
- [원본] 보어사이트 모듈 특허 — <https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/4649274>
- [원본] 고에너지 레이저 표적 추적 특허 (ATC/FTT/EKF) — <https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11513227>
- [원본] 3D 레이저 프로젝션 특허 — <https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/9423278>
- [원본] Carbon Robotics LaserWeeder — <https://futurefarming.com/crop-solutions/weed-pest-control/weeding-with-a-laser>
- [원본] Photonic Fence — <https://www.armytimes.com/articles/laser-zaps-mosquitoes-out-of-the-sky>

## 젯슨 · 하드웨어 · 도구

- [확인] NVIDIA SDK Manager 시스템 요구사항 — <https://docs.nvidia.com/sdk-manager/system-requirements/index.html>
- [확인] SDK Manager WSL 절차 — <https://docs.nvidia.com/sdk-manager/wsl-systems/index.html>
- [확인] Claude Code 설치 요구사항 — <https://code.claude.com/docs/en/setup>
- [확인·검색 요약] Ultralytics YOLO26 on NVIDIA Jetson — <https://docs.ultralytics.com/guides/nvidia-jetson>
- [확인] MG90S 데이터시트 (13.4g, 1.8/2.2 kgf·cm, 0.1s/60°) — <https://www.electronicoscaldas.com/datasheet/MG90S_Tower-Pro.pdf>
- [확인·검색 요약] MG90S가 50Hz에서 크게 벗어나면 오작동한 사례 — <https://hackaday.io/project/9735-t85-target/log/35346-an-update-on-dealing-with-servos>
- [원본] JetPack 다운로드 — <https://developer.nvidia.com/embedded/jetpack/downloads>
- [원본] Orin Nano 개발자 키트 시작 가이드 — <https://docs.nvidia.com/jetson/orin-nano-devkit/user-guide/latest/quick_start.html>
- [원본] JetPack 6.2.2 (JetsonHacks) — <https://jetsonhacks.com/2026/02/06/jetpack-6-2-2-for-jetson-orin/>
- [원본] Yahboom IMX219 카메라 — <https://category.yahboom.net/products/jetson-nano-camera>
- [원본] Yahboom JetBot 튜토리얼 — <http://www.yahboom.net/study/JETBOT>
- [원본] 책 예제 — <https://github.com/jetsonai/AILearningJetbot>, <https://github.com/jetsonai/DeepLearning4Projects>
- [원본] Benewake TF-Luna — <https://waveshare.com/TF-Luna-LiDAR-Range-Sensor.htm>

## 강화학습 (채택 안 함, 참고)

- [미확인] Johannink et al., *Residual Reinforcement Learning for Robot Control*, ICRA 2019
- [미확인] Silver et al., *Residual Policy Learning*, 2018

## 오픈소스 유사 프로젝트

- [원본] Tracking-Turret (RPi + PCA9685 + OpenCV) — <https://github.com/nullp2ike/Tracking-Turret>
- [확인·검색 요약] Cornell ECE5725 Autonomous Object Tracking Turret — <https://courses.ece.cornell.edu/ece5990/ECE5725_Spring2018_Projects/fy57_xz522_AutoTurret/index.html>
