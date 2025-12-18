# 🧠 Deep Learning Concept & Architecture Study

이 저장소는 딥러닝의 핵심 요소인 **활성화 함수, 옵티마이저, 손실 함수**의 이론적 배경을 시각화하고, 다양한 **신경망 아키텍처(Architecture)**를 직접 구현하여 비교 실험하는 연구 공간입니다.

---

## 🏗️ 1. 모델 아키텍처 구현 (MNIST Classification)
표준 데이터셋인 MNIST를 활용하여 모델별 구조적 차이와 성능을 분석합니다.

| 분류 | 파일명 | 핵심 레이어 및 특징 |
| :--- | :--- | :--- |
| **MLP** | `mlp.py` | 3-layer Fully Connected Network (가장 기본적인 신경망 구조) |
| **CNN** | `cnn.py` | `Conv2d`, `MaxPool2d`를 통한 공간 특징 추출 및 이미지 처리 특화 |
| **RNN** | `rnn.py` | 이미지의 행(Row) 데이터를 시퀀스로 간주하여 순차적으로 처리 |
| **Transformer** | `transformer.py` | `Positional Encoding`을 포함한 Self-Attention 기반 이미지 분류 |



---

## 📈 2. 활성화 함수 (Activation Functions)
신경망에 비선형성(Non-linearity)을 부여하는 다양한 함수들의 특성을 연구합니다.

* **`activation.py`**: 각 함수의 수식 정의 및 그래프 시각화
    * *Classic:* Sigmoid, Tanh, ReLU
    * *Modern:* Swish, GELU, Mish, ELU, SELU
* **`activation_eval.py`**: 동일 모델 조건에서 함수별 **수렴 속도 및 최종 정확도** 성능 비교 평가.



---

## 📍 3. 최적화 알고리즘 (Optimizers) 시각화
비선형 함수(Beale function 등)에서 최적점(Global Minimum)을 찾아가는 경로를 분석합니다.

* **`optimizer2d.py`**: 2D 등고선(Contour) 기반의 알고리즘별 이동 경로 애니메이션.
* **`optimizer3d.py`**: 3D 표면(Surface) 그래프 위에서의 입체적 최적화 과정 시각화.
* **비교 대상**: `SGD`, `Momentum`, `RMSProp`, `Adam`, `Adagrad` 등.



---

## 📉 4. 손실 함수 (Loss Functions)
오차 측정 방식에 따라 모델에 부여되는 페널티의 특성을 그래프로 비교 분석합니다.

* **`loss_regression.py`**: 회귀 문제용 손실 함수 특성 비교.
    * **MSE (L2 Loss)**: $L = (y - \hat{y})^2$. 오차의 제곱에 비례하여 큰 오차에 민감하게 반응.
    * **MAE (L1 Loss)**: $L = |y - \hat{y}|$. 오차의 절대값에 비례하며 이상치(Outlier)에 강건함.
    * **Huber Loss**: 두 함수의 장점을 결합하여 일정 범위 안팎에서 유연하게 대응.

---

## 🚀 시작하기

### 환경 설치
먼저 아래 명령어를 통해 필요한 라이브러리를 설치해 주세요.
```bash
pip install -r requirements.txt
```

### 개별 실행 방법
각 스크립트는 독립적으로 실행 가능하며, 시각화 결과나 학습 로그를 즉시 확인할 수 있습니다.
```bash
# 예시: CNN 모델 학습 실행
python cnn.py

# 예시: 활성화 함수 그래프 시각화
python activation.py

# 예시: 옵티마이저 2D 시각화 실행
python optimizer2d.py
```

---
**Note:** 이 코드는 딥러닝의 수학적 근거를 시각적으로 이해하는 데 중점을 두고 설계되었습니다. 특정 알고리즘의 유도 과정이나 학술적 근거가 필요하시면 언제든 질문해 주세요.