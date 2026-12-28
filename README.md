# 26CS738 – Deep Learning | Week 5 Laboratory

## Lab 05: Understanding and Experimenting with Activation Functions

**Course:** 26CS738 – Deep Learning  
**Programme:** M.Tech. CSE  
**Repository:** `26CS738_DL_Week5`

> **Mathematical notation:** This README uses GitHub-compatible Markdown math delimiters: `$...$` for inline equations and `$$...$$` for displayed equations.

## 1. Motivation

A neuron computes a weighted sum of its inputs and bias:

$$
z = \sum_{i=1}^{n} w_i x_i + b,\qquad a=f(z)
$$

An activation function transforms the weighted sum. It introduces non-linearity and influences the flow of gradients during learning.

In this lab, you will first implement activation functions **directly from their mathematical equations**, without calling activation functions from a deep-learning framework. You will then use framework-provided activations in an MLP and compare your observations.

## 2. Learning outcomes

By completing this lab, you should be able to:

1. Implement common activation functions from mathematical definitions.
2. Implement and visualise their derivatives.
3. Explain output range, saturation, zero-centred outputs and gradient behaviour.
4. Select suitable activation functions for hidden and output layers.
5. Use activation functions in an MLP implemented using TensorFlow/Keras or PyTorch.
6. Analyse and communicate experimental results.

## 3. Implementation requirements

- Use **NumPy and Matplotlib** for Part A.
- For Part B, choose **either TensorFlow/Keras or PyTorch**.
- Scikit-learn may be used for dataset generation, splitting and evaluation metrics.
- Do not use framework activation functions in Part A. Implement the equations yourself.
- In Part B, use the activation functions available in your chosen framework.
- State the framework and version in your notebook and README.
- Keep the dataset split, architecture, optimiser, learning rate and other settings consistent when comparing activations, wherever possible.

---

# Part A – Implement activation functions from equations

Implement the following functions using NumPy. Your functions should accept scalar values as well as NumPy arrays, where applicable.

### A1. Sigmoid

$$
f(z)=\frac{1}{1+e^{-z}}
$$

Derivative:

$$
f'(z)=f(z)(1-f(z))
$$

Investigate its output range and behaviour for very large positive and negative inputs.

### A2. Hyperbolic tangent (Tanh)

$$
f(z)=\tanh(z)
$$

Derivative:

$$
f'(z)=1-\tanh^2(z)
$$

Investigate why its output is zero-centred and where its gradient becomes small.

### A3. Rectified Linear Unit (ReLU)

$$
f(z)=\max(0,z)
$$

Derivative:

$$
f'(z)=
\begin{cases}
0, & z<0\\
1, & z>0
\end{cases}
$$

At \(z=0\), ReLU is not classically differentiable. Document the convention used in your implementation (commonly, the derivative is set to zero).

Investigate what happens when a neuron's pre-activation values remain negative.

### A4. Leaky ReLU

$$
f(z)=
\begin{cases}
z, & z\geq 0\\
\alpha z, & z<0
\end{cases}
\qquad \text{where typically } \alpha=0.01
$$

Derivative (away from zero):

$$
f'(z)=
\begin{cases}
1, & z>0\\
\alpha, & z<0
\end{cases}
$$

Investigate how its negative-side slope differs from ReLU.

### A5. Linear activation

$$
f(z)=z,\qquad f'(z)=1
$$

Explain why a linear activation is commonly used in the output layer of a regression model, and why stacking only linear transformations does not create a nonlinear model.

### A6. Softmax

For a vector of logits \(\mathbf z=[z_1,\ldots,z_K]\):

$$
f(z_i)=\frac{e^{z_i}}{\sum_{j=1}^{K}e^{z_j}}
$$

For numerical stability, implement it by subtracting the maximum logit before exponentiation:

$$
f(z_i)=\frac{e^{z_i-\max(\mathbf z)}}{\sum_{j=1}^{K}e^{z_j-\max(\mathbf z)}}
$$

The outputs sum to one. For an advanced investigation, derive or implement the Jacobian:

$$
\frac{\partial f(z_i)}{\partial z_j}
=f(z_i)(\mathbb{1}_{i=j}-f(z_j))
$$

Explain why softmax is suited to mutually exclusive multiclass classification.

## Part A activities

1. Implement all six activation functions.
2. Implement derivatives for sigmoid, tanh, ReLU, Leaky ReLU and linear. For softmax, implement the function; the Jacobian is an advanced task.
3. Plot each activation function over \(z\in[-10,10]\).
4. Plot the corresponding derivatives over the same interval. For softmax, investigate its output using a small vector of logits.
5. Evaluate the functions at \(z=-5,-2,0,2,5\) and present the results in a table.
6. Compare output ranges, saturation behaviour and derivative magnitudes.
7. Check at least one derivative numerically using a finite-difference approximation. Explain discrepancies near non-differentiable points.

**Important:** Do not call activation functions from TensorFlow, Keras or PyTorch in Part A. The purpose is to translate the equations into working implementations.

---

# Part B – Activation functions in a deep-learning framework

Choose **one** framework: TensorFlow/Keras or PyTorch.

## B1. MLP for nonlinear classification

Use a two-dimensional nonlinear dataset such as `make_moons()` from Scikit-learn.

Suggested architecture:

$$
2 \rightarrow 16 \rightarrow 8 \rightarrow 1
$$

Use your chosen framework's built-in hidden-layer activations and compare:

- Sigmoid
- Tanh
- ReLU
- Leaky ReLU

Use a valid binary-classification output/loss configuration. For example, use one output logit with binary cross-entropy with logits, or a sigmoid probability output with binary cross-entropy. Do not apply sigmoid twice.

Keep the data split, architecture, optimiser, learning rate, number of epochs and other settings fixed as far as possible. Record:

- Training and test accuracy
- Training and validation loss
- Training time, if practical
- Decision-boundary plots

Discuss whether one activation consistently performs best. Results depend on initialisation, architecture, optimiser, data and hyperparameters.

## B2. Output-layer activation choices

Explain and demonstrate the usual output choices:

| Task | Typical output activation | Explanation |
|---|---|---|
| Regression | Linear | Allows unrestricted real-valued predictions |
| Binary classification | Sigmoid, or logits with a logits-based loss | Represents a binary probability when sigmoid is applied |
| Mutually exclusive multiclass classification | Softmax, or logits with a suitable cross-entropy loss | Represents a distribution over classes |

Explain why the output activation and loss function must be chosen together.

## B3. Reflection questions

1. Why are activation functions needed in hidden layers?
2. How do the output ranges of sigmoid and tanh differ?
3. What is saturation, and how can it affect gradient-based learning?
4. Why can ReLU help gradient flow on its positive side?
5. What limitation can arise when a ReLU neuron's pre-activation values remain negative?
6. How does Leaky ReLU differ?
7. Why is softmax commonly used for mutually exclusive multiclass outputs?
8. Why is a linear output suitable for regression?
9. Did the activation function change the learned decision boundary in your experiment? Explain using your plots.

---

## 4. Expected notebook contents

Your `Lab_05.ipynb` should contain:

1. Title, name and roll number.
2. Environment and library versions.
3. Mathematical definitions.
4. Part A implementations, derivative implementations and plots.
5. Numerical comparison table and derivative check.
6. Part B framework implementation and experiments.
7. Results, plots, interpretation and reflection answers.
8. Conclusion.

## 5. Suggested submission structure

Create your own folder using your university roll number:

```text
submissions/
└── <YOUR_ROLL_NUMBER>/
    ├── README.md
    ├── Lab_05.ipynb
    └── results/
        ├── activation_functions.png
        ├── activation_derivatives.png
        ├── training_loss.png
        └── decision_boundaries.png
```

Your student-level README should state the framework and version, experiments completed, key observations and any known limitations.

## 6. GitHub submission workflow

1. Fork the instructor's repository.
2. Clone your fork.
3. Create `submissions/<YOUR_ROLL_NUMBER>/`.
4. Add your notebook, student README and relevant result files.
5. Commit and push your changes to your fork.
6. Open a Pull Request to the instructor's repository.
7. Complete the Pull Request template and respond to review comments.

Submit only your own work in your roll-number folder. Do not modify another student's folder.

## 7. Responsible use of AI coding assistants

AI coding assistants may be used as learning aids. Disclose their use in your student README. You must be able to explain the equations, implementation, derivative behaviour, framework configuration and experimental results. Verify generated code and execute the notebook before submitting.

## 8. Evaluation rubric – 30 marks

| Component | Marks |
|---|---:|
| Correct mathematical implementations | 6 |
| Derivatives, plots and gradient interpretation | 6 |
| Framework-based MLP experiment | 8 |
| Output activation and loss-function understanding | 4 |
| Experimental analysis, reflection and reproducibility | 4 |
| README, notebook quality and submission discipline | 2 |
| **Total** | **30** |

## 9. Final instruction

The objective is not simply to obtain the highest accuracy. The objective is to understand how activation functions transform a neuron's output, how their derivatives influence learning, and why different tasks require different output-layer choices.
