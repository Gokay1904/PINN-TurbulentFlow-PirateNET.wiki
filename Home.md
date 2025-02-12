
Welcome to the PINN-TurbulentFlow-PirateNET wiki!

# Estimation of Turbulent Flow Using Physics-Informed Neural Networks (PINNs)

## Introduction

Recent advancements in artificial intelligence and neural networks have facilitated the development of **Physics-Informed Neural Networks (PINNs)**. These networks integrate physical laws into data-driven learning methodologies, combining the representational power of neural networks with governing physical principles, such as the **Navier-Stokes equations** in fluid dynamics.

This study investigates the application of PINNs in solving the **Navier-Stokes equations** for fluid dynamics. A pre-existing dataset will be utilized, including data from four turbulence models: *k-ε, k-ε-ϕt-f, k-ω, and k-ω SST*. The implementation will employ **PirateNet**, a framework for Physics-Informed Deep Learning.

---

## What are Physics-Informed Neural Networks (PINNs)?

PINNs are an advanced machine learning approach designed to solve problems governed by **Partial Differential Equations (PDEs)**. Unlike traditional numerical methods, PINNs approximate PDE solutions by minimizing a loss function that integrates physical constraints. This enables:

- Accurate and physically plausible solutions
- Reduced reliance on extensive datasets
- Efficient approximation of complex PDEs

PINNs can address **both forward and inverse problems**, making them useful in various scientific and engineering fields, including **fluid mechanics, bioengineering, electromagnetics, and material science**.

---

## What are PirateNets (Physics-Informed Residual Adaptive Networks)?

**PirateNets** are a novel architecture for PINNs, designed to enhance deep learning models in solving **partial differential equations (PDEs)**. They optimize residual minimization by focusing on the differentiability of the model. Unlike traditional approaches like Multi-Layer Perceptrons (MLPs) and ResNET, **PirateNets exhibit superior performance in capturing complex physics**.

### Key Features of PirateNets:
- Adaptive learning process for better approximation
- **Density Blocks** to minimize PDE-related losses
- Adaptive skip connections for dynamic depth adjustment

The **Density Block Equations** are defined as follows:
```
f(l) = σ(W1(l) x(l) + b1(l))
...
x(l+1) = α(l) h(l) + (1 - α(l)) x(l)
```
where `σ` is the activation function, `W` denotes weight matrices, `b` are biases, and `U, V` are learnable parameters.

---

## Navier-Stokes Equations, RANS Equations, and Periodic Hills

The **Navier-Stokes equations** describe the motion of viscous fluid substances. Since direct solutions for turbulent flows are computationally expensive, **Reynolds-Averaged Navier-Stokes (RANS) equations** are used to simplify the calculations.

The **Periodic Hills case** is a standard benchmark problem in turbulence modeling, characterized by:
- **Flow separation and recirculation zones**
- Influence of turbulence models on predictive accuracy
- Applications in **aerodynamics, hydrodynamics, and engineering design**

---

## Scope of this Study

This study combines **PirateNET and turbulence modeling** to:
- Predict key **fluid characteristics** such as mean velocity
- Analyze how **hyperparameters** (e.g., activation functions, learning rates) affect model accuracy
- Compare different **turbulence models and neural network configurations**

The dataset is derived from OpenFOAM simulations, featuring **five distinct turbulence levels** under periodic boundary conditions.

---

## Setting Up the Model

The study implements **PirateNET** using **PyTorch**, with a focus on **velocity and pressure field visualization**. The **training process** involves monitoring loss functions:
- **PDE loss** (representing physical constraints)
- **Data loss** (representing prediction errors)

A **comparison between Adam and L-BFGS optimizers** is conducted to determine the best training approach.

---

## Model Results

### **1. PirateNET + Adam Optimizer (8000 iterations, lr=0.1)**
- **Loss fluctuates** due to Adam’s adaptive learning rate
- **Premature convergence** leads to stagnation in model performance

### **2. PirateNET + L-BFGS Optimizer (12000 iterations, lr=0.05)**
- **Better stability and faster convergence** than Adam
- **Reduced total loss from 10⁻² to 10⁻⁴**
- Improved **L2 Accuracy Scores** for turbulence prediction

---

## Conclusion

The results demonstrate that **PirateNETs** effectively model **fluid dynamics**, making them valuable for real-world engineering applications. The **L-BFGS optimizer** significantly improves training performance over Adam, ensuring better predictive accuracy. 

This study highlights the importance of **neural network architecture choices** and their impact on turbulence modeling, contributing to the growing field of **Physics-Informed Neural Networks**.

---

## References
[1] Maziar Raissi, Alireza Yazdani, and George Em Karniadakis. *Hidden fluid mechanics: Learning velocity and pressure fields from flow visualizations.* Science, 2020.  
[2] Luning Sun et al. *Surrogate modeling for fluid flows based on physics-constrained deep learning.* Computer Methods in Applied Mechanics and Engineering, 2020.  
[3] Abhilash Mathews et al. *Uncovering turbulent plasma dynamics via deep learning from partial observations.* Physical Review E, 2021.
