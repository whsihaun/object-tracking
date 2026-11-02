# REFERENCES.md — 참고자료

## 궤적 생성 / 필터

- Berscheid & Kröger, *Jerk-limited Real-time Trajectory Generation with Arbitrary Target States*, RSS 2021 — https://arxiv.org/abs/2105.04830 / https://github.com/pantor/ruckig
- Casiez, Roussel, Vogel, *1€ Filter*, CHI 2012 — https://cristal.univ-lille.fr/~casiez/1euro / https://github.com/casiez/OneEuroFilter

## 비전 서보 / 지연 보상

- Corke, *Controller Design for High-Performance Visual Servoing* — https://www.academia.edu/20045890/Controller_Design_for_High_Performance_Visual_Servoing
- *A Kalman-Filter-Based Method for Real-Time Visual Tracking of a Moving Object Using Pan and Tilt Platform* — https://iust.ac.ir/files/ee/farrokhi_0a5f0/journal_papers/j28.pdf
- Brashear, *Analysis of Dead Time and Implementation of Smith Predictor Compensation in Tracking Servo Systems for Small UAVs*, NPS — https://apps.dtic.mil/sti/pdfs/ADA443426.pdf
- *Realizing high-speed target tracking by using multi-rate feedforward predictive control for the ATP system*, Defence Technology 2025 — https://www.sciencedirect.com/science/article/pii/S2214914725000832
- *Vision-Based Geolocation of Moving Ground Targets Using Kalman Filtering with a Gimbal Camera on Board a UAV*, Aerospace 2025 — https://www.mdpi.com/2226-4310/12/12/1065

## 레이저 점 / 빔 추적

- *Computer vision-based laser communication system for robust optical beam tracking and alignment*, Scientific Reports 2025 — https://www.nature.com/articles/s41598-025-17695-7
- *Noise adaptive fading Kalman filter for free-space laser communication beacon tracking* — https://pubmed.ncbi.nlm.nih.gov/27828126/

## 고속 비전 (Ishikawa 연구실)

- Hayakawa et al., Optics Express 2015 (갈바노 거울 모션 블러 보상) — https://opg.optica.org/oe/fulltext.cfm?uri=oe-23-25-31648&id=332945
- *Millisecond insect tracking system* — https://arxiv.org/pdf/2002.12100

## 실제 시스템

- TRADOC Pam 34-3, *Joint Laser Designation Procedures* — https://man.fas.org/dod-101/sys/smart/docs/p34-3.htm
- 보어사이트 모듈 특허 — https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/4649274
- 고에너지 레이저 표적 추적 특허 (ATC / FTT / EKF) — https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11513227
- 3D 레이저 프로젝션 / 객체 추적 특허 — https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/9423278
- Carbon Robotics LaserWeeder — https://futurefarming.com/crop-solutions/weed-pest-control/weeding-with-a-laser
- Photonic Fence — https://www.armytimes.com/articles/laser-zaps-mosquitoes-out-of-the-sky

## 젯슨 / 하드웨어

- JetPack 다운로드 — https://developer.nvidia.com/embedded/jetpack/downloads
- Orin Nano 개발자 키트 시작 가이드 — https://docs.nvidia.com/jetson/orin-nano-devkit/user-guide/latest/quick_start.html
- JetPack 6.2.2 (JetsonHacks) — https://jetsonhacks.com/2026/02/06/jetpack-6-2-2-for-jetson-orin/
- Yahboom IMX219 카메라 — https://category.yahboom.net/products/jetson-nano-camera
- Yahboom JetBot 튜토리얼 — http://www.yahboom.net/study/JETBOT
- 책 예제 (젯봇 모터·카메라 코드) — https://github.com/jetsonai/AILearningJetbot , https://github.com/jetsonai/DeepLearning4Projects
- Benewake TF-Luna — https://waveshare.com/TF-Luna-LiDAR-Range-Sensor.htm

## 오픈소스 유사 프로젝트

- Tracking-Turret (RPi + PCA9685 + OpenCV) — https://github.com/nullp2ike/Tracking-Turret
- Cornell ECE5725 Autonomous Object Tracking Turret — https://courses.ece.cornell.edu/ece5990/ECE5725_Spring2018_Projects/fy57_xz522_AutoTurret/index.html
