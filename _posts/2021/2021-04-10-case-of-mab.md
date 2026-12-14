---
layout: article
title: "MAB의 경우"
category: "ML"
tag: "ML"
header-includes:
  - \usepackage[fleqn]{amsmath}
mathjax: true
---

# [WIP]
### 앞서서
{{ site.baseurl }}{% link _posts/2021/2021-04-10-about-pattern-recognition.md %}
을 보고 오면 좋을 듯...해요...

> Concept가 $A \rightarrow p(r)$인 경우를 다룬다.
> Bernoulli 예시에서 $r\in\{0,1\}$이고, 정규분포 예시에서는 $r\in\mathbb R$이다.


### MAB의 독특한 점.
- MAB에서 reward는 얻은 보상이고, regret은 최적 행동에 비해 놓친 보상이다.
- MAB에서는 특정 observation $(a, r)$이 현재 가설 $h$에 의존적이다.
  - e.g., 가위바위보를 할 때, 가위만 내는 사람($h$)은 $(a=주먹, r)$인 data sample $x$를 관측할 수 없다.
- 좋은 action을 빨리 알아내는 목적이 있다.
  -  약간 편리하게 다시 얘기하자면,MAB는 손실 함수에 $m$: data sample의 숫자도 포함되어 있으며, 이 값이 T보다 크면 안된다거나, 이 값이 클 수록 Error가 크다고 생각할 수 있다.

편의상, concept $C$를 $r(\cdot)$으로 표현하는 것이 편리하다. 사실 얘는 함수는 아니다. 예를 들어서, 내가 복권을 사는 행동 $a_1$이 있다고 하자. 1등 당첨/1등 당첨이 아님 여부는 확률적이지만, 이를 함수로 표현하는 것이 표기상 보기 좋다. e.g., $r(a_1) = 0.9$ 더 표기법을 편리하게 만들려면, $r(a_i) = E_r[c(a_i)]$으로 적는 것이 제일 깔끔하다. 이런 경우 concept가 분포임은 암시적으로 표현된다.

### UCB/e-greedy를 사용하는 MAB의 경우
#### (1) 어떤 가설 집합을 사용할 것인지.
$$
  \mathcal{H} = A \rightarrow \text{reward } r \in [0, 1]
$$

#### (2) 어떻게 오차를 표현할 것인지.
$$
  mE_r[r(a')] - \sum_{i=1}^{m} E_r\left[r\left( f(h_i) \right)\right]
$$
$h_i$는 $1, 2, \dots, i-1$까지의 $(a_i, r_i)$를 관측하고 업데이트 된 hypothesis를 말한다.


#### (3) 오차를 어떻게 줄일 것인지.
UCB에선 어떤 데이터가 들어올 지 사전에 모르는 가정이다. 위에 적혀 있듯이, $r$의 Support만 알고 있다고 가정한다. (min(r), max(r)).

확률변수의 분포에 대해 거의 아는 것이 없는 상황에서도, UCB는 "보수적으로 생각했을 때 가장 좋은 선택"을 하는 방법을 제안했다.

이는 [Hoeffding/Macdirmid Inequality](https://people.eecs.berkeley.edu/~bartlett/courses/281b-sp08/13.pdf), [Azuma Inequality](https://en.wikipedia.org/wiki/Azuma%27s_inequality)의 힘이다.

WIP...


### Thompson Sampling의 경우

#### 어떤 가설 집합을 사용할 것인지
1. Conjugate Prior가 Beta-Bernoulli일 때
$$
  r\mid\theta\sim\operatorname{Bernoulli}(\theta) \\
  \theta \sim \text{Beta}(\alpha, \beta)
$$

2. Conjugate Prior가 Normal-Gamma일 때

$$
  r\mid\theta,\lambda\sim\mathcal N(\theta,\lambda^{-1}) \\
  \theta\mid\lambda \sim \mathcal N(\mu,(\kappa\lambda)^{-1}) \\
  \lambda \sim \operatorname{Gamma}(\alpha,\beta)
$$ where $\lambda^{-1} = (\sigma^2)$.

#### (2) 어떻게 오차를 표현할 것인지
UCB의 경우와 동일하다.
$$
  mE_r[r(a')] - \sum_{i=1}^{m} E_r\left[r\left( f(h_i) \right)\right]
$$

$h_i$는 $1, 2, \dots, i-1$까지의 $(a_i, r_i)$를 관측하고 업데이트 된 hypothesis를 말한다.

#### (3) Posterior와 Predictive Distribution
1. Beta-Bernoulli에서 $n$번 관측한 보상의 평균이 $\bar r$이면
$$
\theta\mid D\sim\operatorname{Beta}(\alpha+n\bar r,\beta+n(1-\bar r))
$$


2. Normal-Gamma에서는 $\lambda$를 정밀도, $\beta$를 Gamma 분포의 rate로 쓰자.

$$
\begin{aligned}
\kappa_n&=\kappa+n,\quad \mu_n=(\kappa\mu+n\bar r)/\kappa_n\\
\alpha_n&=\alpha+n/2,\quad \beta_n=\beta+\tfrac12\sum_i(r_i-\bar r)^2+\tfrac{\kappa n}{2\kappa_n}(\bar r-\mu)^2\\
\lambda\mid D&\sim\operatorname{Gamma}(\alpha_n,\beta_n)\\
\theta\mid\lambda,D&\sim\mathcal N(\mu_n,(\kappa_n\lambda)^{-1}).
\end{aligned}
$$

패러미터 전체를 $\eta$라고 하면 다음 보상의 예측 분포는

$$
p(r_{\rm new}\mid D)=\int p(r_{\rm new}\mid\eta)p(\eta\mid D)\,d\eta
\approx \frac1M\sum_{t=1}^M p(r_{\rm new}\mid\eta_t),\qquad \eta_t\sim p(\eta\mid D).
$$

Thompson Sampling은 각 arm의 posterior에서 한 번씩 뽑고, 그 패러미터에서 기대 보상이 가장 큰 arm을 고른다. Bernoulli라면 성공 확률 자체가 기대 보상이다.

```python
def choose_arm(arms, rng):
    # Each arm stores its posterior Beta parameters.
    scores = {a: rng.beta(params['alpha'], params['beta'])
              for a, params in arms.items()}
    return max(scores, key=scores.get)
```
