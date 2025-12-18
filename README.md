# Deep Learning Study Code

이 폴더는 딥러닝의 핵심 개념(활성화 함수, 옵티마이저, 손실 함수)을 시각화하고, 다양한 신경망 아키텍처를 직접 구현하여 비교 실험하기 위한 코드들을 포함하고 있습니다.

## 1. 모델 아키텍처 구현 (MNIST Classification)
가장 기본적인 데이터셋인 MNIST를 사용하여 다양한 신경망 구조를 구현하고 학습시키는 예제입니다.

*   **`mlp.py`**: 기본적인 다층 퍼셉트론(MLP) 모델 구현 (3-layer Fully Connected Network).
*   **`cnn.py`**: 이미지 처리에 특화된 합성곱 신경망(CNN) 구현 (Conv2d, MaxPool2d 사용).
*   **`rnn.py`**: 순환 신경망(RNN)을 이미지(행 단위 시퀀스) 처리에 적용한 구현.
*   **`transformer.py`**: 자연어 처리에 주로 쓰이는 트랜스포머(Transformer) 인코더 구조를 이미지 분류에 적용 (Positional Encoding 포함).

## 2. 활성화 함수 (Activation Functions)
신경망의 비선형성을 담당하는 활성화 함수들을 연구하는 코드입니다.

*   **`activation.py`**: Sigmoid, Tanh, ReLU, Swish, GELU, Mish, ELU, SELU 등 다양한 활성화 함수의 수식을 정의하고 그래프로 시각화합니다.
*   **`activation_eval.py`**: 정의된 여러 활성화 함수들을 동일한 모델 구조에 적용하여, 실제 학습 시 정확도와 수렴 속도가 어떻게 다른지 비교 평가합니다.

## 3. 최적화 알고리즘 (Optimizers) 시각화
모델이 학습하며 최적점(Global Minimum)을 찾아가는 과정을 시각적으로 보여줍니다. (Beale function 사용)

*   **`optimizer2d.py`**: SGD, Momentum, RMSProp, Adam, Adagrad 등 다양한 옵티마이저가 2D 등고선 상에서 최솟값을 찾아가는 경로를 애니메이션으로 시각화합니다.
*   **`optimizer3d.py`**: 동일한 최적화 과정을 3D 표면 그래프 위에서 입체적으로 시각화합니다.

## 4. 손실 함수 (Loss Functions)
*   **`loss_regression.py`**: 회귀 문제에서 사용되는 손실 함수들(MSE, MAE, Huber Loss)의 오차에 따른 페널티 특성을 그래프로 비교합니다.

---
### 실행 방법
필요한 라이브러리를 먼저 설치해주세요.
```bash
pip install -r requirements.txt
```

각 파일은 독립적으로 실행 가능합니다.
```bash
python mlp.py
```