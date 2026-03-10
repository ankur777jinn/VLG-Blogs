# Understanding LoRA: A Breakthrough in Model Adaptation

Date: April 15,2025 | Author: Rachit Jani, Umang Goyal 

## Training of LLMs and the Need for Efficient Fine-Tuning

Training large language models (LLMs) involves two major steps:

1. **Pretraining** on large-scale general domain data.
2. **Fine-tuning** for specific tasks or domains.

Initially, techniques like full fine-tuning were used. However, this approach is computationally expensive, as it essentially involves updating nearly all model parameters. If the model is initialized with pretrained weights $\Phi_0$, fine-tuning requires updating it to $\Phi_0 + \Delta\Phi$ to maximize the conditional language modeling objective:

$$
\max_{\Phi} \sum_{(x,y)\in \mathcal{Z}} \sum_{t=1}^{|y|} \log \left( P_{\Phi}(y_t \mid x, y_{<t}) \right)
$$

Here, $\Delta\Phi$ has the same dimensionality as $\Phi_0$, making it parameter-inefficient and computationally heavy.

To address this challenge, several techniques have been proposed over time.

## **Techniques before LoRA**

Prior to the introduction of **LoRA (Low-Rank Adaptation)**, several alternative fine-tuning strategies were developed. Two notable approaches include:

### **1. Adapter Layers**

Adapter layers are a lightweight fine-tuning method that introduces small, trainable modules into each transformer block while keeping the original model weights frozen. This significantly reduces the number of trainable parameters.
While adapter-based methods are parameter-efficient, their major drawback is the **i**ncrease in inference latency. Large language models rely heavily on hardware parallelism for speed, but since adapter layers are applied sequentially, they can become a bottleneck during inference.

### **2. Optimizing Input Layer Activations (Prefix Tuning)**

Another approach is **Prefix Tuning**, where a fixed set of trainable tokens (called prefixes) are prepended to the input sequence. These prefix tokens act as soft prompts that condition the model’s behavior without modifying its internal parameters.

However, this method has its downsides:

- It reduces the effective sequence length available for the actual task, since part of the input space is reserved for prefixes.
- Prefix tuning is often harder to optimize, and performance may fluctuate unpredictably as the number of trainable parameters changes.

These limitations led to the need for a more efficient and scalable method of fine-tuning—one that preserves inference speed, minimizes parameter count, and remains effective across diverse tasks.

**Enter LoRA (Low-Rank Adaptation)**.

In the following sections, we’ll explore what LoRA is, how it evolved, its key variants, and its future potential in the field of parameter-efficient fine-tuning.

## What is Low-Rank Adaptation?

LoRA is a lightweight fine-tuning method that significantly reduces computational and memory requirements. It relies on the insight that **overparameterized models have a low intrinsic dimension**.

Instead of updating the full parameter set $\Delta\Phi$, LoRA encodes it using a much smaller parameter set $\Theta$, leading to a new optimization problem:

$$
\max_{\Theta} \sum_{(x,y)\in \mathcal{Z}} \sum_{t=1}^{|y|} \log \left( p_{\Phi_0 + \Delta\Phi(\Theta)}(y_t \mid x, y_{<t}) \right)
$$

In simpler terms, we freeze the pretrained weights and optimize smaller low-rank matrices for dense layers. These matrices have rank $r$ where $r \ll d$:

The weight update is expressed as:

$$
W=W0+ΔW=W0+BA
$$

or, in the context of forward pass computation:

$$
h =W0x+ Wx=W0x+BAx
$$

where:

- $W_0$ is the frozen weight matrix,
- $A \in \mathbb{R}^{r \times d} \quad \text{and} \quad B \in \mathbb{R}^{d \times r}$ are trainable low-rank matrices,
- $x$ is the input to the layer.

To ensure stable training:

- $A$ is randomly initialized (e.g., using a Gaussian distribution),
- $B$ is initialized to zero, so initially $BA = 0$ and the model behaves as if it’s purely pre-trained,
- A scaling factor $\frac{\alpha}{r}$ is applied to the $BA$ term, where $\alpha$ is a tunable hyperparameter, similar in function to a learning rate.

This strategy allows us to inject learnable behavior into the model while keeping the majority of parameters frozen, achieving high performance with minimal cost.

![Screenshot 2025-04-12 155712.png](Screenshot_2025-04-12_155712.png)

LoRA can be viewed as a generalization of full fine-tuning. In general, fine-tuning methods allow for updating a subset of the pre-trained parameters. Similarly, LoRA provides a way to selectively fine-tune the model by adjusting the rank of the low-rank matrices.

If we set the LoRA rank $r$ equal to the rank used in full fine-tuning (FFT), the model achieves the same expressive capacity as a fully fine-tuned one. Therefore, increasing the rank of LoRA causes it to converge to full fine-tuning in terms of performance.

Moreover, because gradient updates in LoRA are computed in parallel during the forward pass, it does **not introduce additional inference latency**, unlike methods that insert sequential layers.

## Advantages of LoRA :

- **No inference latency:** Unlike adapter layers, LoRA does not introduce sequential components.
- **Closer proximity to pretrained weights:** As shown by *Aghajanyan et al. (2020)*, fine-tuned weights tend to stay close to the original weights, making $W_0 x + BAx$ easier to optimize than prefix tuning.
- **Reusable base model:** One pretrained model can serve multiple tasks by swapping out only the small LoRA modules (A and B), significantly reducing storage and task-switching overhead.
- **Lower hardware requirements:** Optimizing only two low-rank matrices reduces the training burden and speeds up the process.

## Understanding Low Rank Updates:

Low-rank updates not only reduce the hardware barrier to entry, enabling multiple experiments in parallel, but also provide better interpretability—specifically in understanding how the adapted weights correlate with the pre-trained weights.

This section focuses on the **GPT-3 175B** model, where the most significant reduction in trainable parameters was achieved.

The paper investigates three key questions:

1. **Given a parameter budget constraint, which subset of weight matrices in a pre-trained Transformer should we adapt to maximize downstream performance?**
2. **Is the "optimal" adaptation matrix  $W$ truly low-rank? If so, what is a good rank to use in practice?**
3. **What is the relationship between $W$ and $W_0$? Does W highly correlate with $W_0$? How large is $W$ compared to  $W_0$?**

Given a limited parameter budget, the authors focused primarily on **a**dapting the weights of the self-attention module. With a parameter budget of 18M (35 MB), they experimented by adapting the attention matrices for ranks $r=8$ and $r=4$ across all 96 layers.

![Screenshot 2025-04-16 143711.png](910edee1-d766-4eb9-9a0e-e1b764ac4261.png)

From the results above, it's clear that **a**dapting only a single matrix doesn't yield optimal performance. The best results were achieved by adapting both $W_q$ and $W_v$.

To evaluate model performance at different ranks and choose the most meaningful rank, various types of adaptations were compared:

![image.png](927ff0c3-d890-4ba4-80e6-9c09be08c0f7.png)

### Do Low-Rank Matrices Capture the Most Important Directions?

To answer this, the authors:

1. Performed SVD decomposition on both high-rank and low-rank matrices,
2. Selected the top iii singular vectors from each,
3. Measured how similar the subspaces spanned by these vectors are, using Grassmann Distance.

The singular value decomposition (SVD) is defined as:

$$
A = U\sum V^T
$$

In LoRA, the right singular vectors V are of interest, as they represent the most significant directions of variation. The top-$i$ and top-$j$ singular vectors from two matrices $A_{r=8}$ and $A_{r=64}$ are denoted as $U_{A_{r=8}}^i$ and $U_{A_{r=64}}^j$, respectively.

We compute the subspace similarity using:

$$
\phi(A_{r=8}, A_{r=64}, i, j) = \frac{\left\|{U_{A_{r=8}}^i}^\top U_{A_{r=64}}^j \right\|_F^2}{\min(i, j)} \in [0, 1]
$$

### Grassmann Distance

The Grassmannian is the space of all the $k$-dimensional subspaces of $R^n$
The Grassmann distance quantifies the distance between two subspaces based on principal angles between them.

![image.png](22efeb76-1b58-4e4b-8bca-688d31ed87df.png)

The heatmap shows the similarity $\phi(A_{r=8}, A_{r=64}, i, j)$. Each cell displays how similar the top $i$ directions of $A_{r=8}$ are to the top $j$ directions of $A_{r=64}$.

The bright lower-left triangle in the heatmap indicates significant overlap, confirming that the important directions in smaller-rank matrices align with those in higher-rank matrices. This reinforces the core idea of LoRA:

**Most useful adaptations lie in a low-rank subspace.**

### How Does the Adaptation Matrix $\Delta W$ Relate to the Original Matrix $W$?

Next, we analyze whether $\Delta W$ merely copies the dominant directions of $W$, or if it uncovers underutilized directions.

The method involves:

1. Performing SVD on $\Delta W$:

$$
\Delta W=U\sum V^T \\

$$

Projecting the original matrix $W$ onto the subspace spanned by $U$ and $V$:

$$
\left\| U^\top W V \right\|_F
$$

Here, the Frobenius norm ****quantifies the overlap between $W$ and the subspace defined by $\Delta W$. A high value suggests alignment in directional subspaces.

![image (2).png](c2869822-6db0-40be-bbc7-bec4d74cbaff.png)

### Limitations of LoRA

Despite its efficiency, LoRA does introduce some memory overhead:

- Applying LoRA with rank 16 to GPT-3’s query and value layers can consume up to 288MB (in FP32),
- Scaling to 1 million fine-tuned models could require up to 275TB of storage.

Additionally, LoRA often achieves slightly lower accuracy compared to full fine-tuning, motivating the development of newer variants.

## Variants of LoRA:

### 1. AdaLoRA

In standard LoRA, the rank $r$ of each incremental matrix $\Delta$ is pre-specified identically across all layers. This ignores the fact that the importance of weight matrices can vary significantly across modules and layers. Assigning more trainable parameters to the more critical weights can boost performance, but doing the same for less important modules can be wasteful.

**AdaLoRA** addresses this by **dynamically allocating a fixed parameter budget** across layers. Specifically, it adjusts the rank of the incremental matrices based on importance scores. To do this, it parameterizes the weight update as $\Delta = P \Lambda Q$ to mimic a singular value decomposition (SVD), where:

- $P$ and $Q$ are the left and right singular vectors, and
- $\Lambda$ is the diagonal matrix of singular values.

AdaLoRA divides the incremental matrix into triplets  $G_i$, where each triplet contains the $i$-th singular value and its corresponding vectors. A novel importance metric is proposed to score these triplets based on their contribution to the model's performance (*Sanh et al., 2020; Liang et al., 2021; Zhang et al., 2022*). Triplets with lower scores are pruned by setting their singular values to zero, effectively reducing the rank for less important layers.

### 2. VeRA

Studies such as *Aghajanyan et al., 2020* have reported that the actual number of parameters required for effective adaptation is often much lower than what LoRA uses. This opens up possibilities for further parameter reduction.

**VeRA**  builds on this by sharing frozen matrices across layers and learning only a small set of diagonal scaling vectors. It is expressed as: 

$$
h = W_0 x + \Delta W\, x = W_0 x + \Lambda_b B \Lambda_d A x
$$

Here:

- $A \in \mathbb{R}^{r \times n}$ and $B \in \mathbb{R}^{m \times r}$ are frozen, randomly initialized, and shared across layers,
- $\Lambda_d \in \mathbb{R}^{1 \times r} and$  and $\Lambda_b \in \mathbb{R}^{1 \times r}$ are trainable diagonal matrices.

![Screenshot 2025-04-14 164343.png](39f393f4-193f-4446-a440-85764a211e34.png)

We use $L_t$ to denote the number of finetuned layers and $d_m$ to represent the dimension of these
layers. The number of trainable parameters in VeRA is then governed by $|Θ| = L_t×(d_m +r)$,
contrasting with LoRA’s $|Θ| = 2 × L_t × d_m × r.$

### 3. DoRA

All previous variants of LoRA primarily focus on reducing the number of trainable parameters, yet still often fall short of fully matching the capacity of full fine-tuning (FFT). This limitation is frequently attributed to the constrained parameter count, without deeper analysis of other underlying causes.

DoRA takes a different approach. Drawing inspiration from weight normalization, the authors decompose model weights into two distinct components:

- **Magnitude**
- **Direction**

They then analyze how these two components are affected during fine-tuning.

While LoRA tends to adjust both magnitude and direction proportionally, it lacks the flexibility to make independent, fine-grained updates. Specifically, LoRA struggles to:

- Perform significant changes in magnitude while keeping direction relatively constant, or
- Apply **s**ubtle directional changes with minimal magnitude adjustment

These capabilities are better handled by full fine-tuning (FFT), which allows more nuanced updates. DoRA attempts to bridge this gap by explicitly learning **s**eparate magnitude and direction adjustments, improving both flexibility and expressiveness in the adaptation process.

![image.png](image.png)

DoRA addresses this by explicitly optimizing direction vectors while minimizing the number of trainable parameters. It leverages LoRA for directional updates, which improves training stability and learning capacity without introducing inference overhead.

This targeted focus allows DoRA to consistently outperform standard LoRA on models such as LLaMA, LLaVA, and VL-BART.

![image.png](image%201.png)

### 4. LoRA-XS

**LoRA-XS**  takes parameter efficiency even further by rethinking the architecture of the adaptation module itself.

Instead of learning two separate low-rank matrices A and B like in standard LoRA, LoRA-XS uses SVD decomposition of the original weight matrix: $W=U \Sigma V^T$

From this, it constructs:

- $A= U_r \Sigma_r$
- $B$=$V_r^T$

It then introduces a trainable matrix **$R \in \mathbb{R}^{r \times r}$** in the middle, allowing updates in a much smaller parameter space. The final adaptation becomes:

$\Delta W = A R B$

This setup drastically reduces the number of trainable parameters to: $2 \times L \times r$

Where:

- L is the number of layers being fine-tuned,
- r is the chosen low-rank value.

![image (1).png](image_(1).png)

## QLoRA: Efficient Fine Tuning of Quantized LLMs

One of the major breakthroughs after LoRA was QLoRA. While LoRA made fine tuning more parameter efficient and other researches were also working on the same . **QLoRA** builds upon the foundation of LoRA by making fine-tuning not only parameter-efficient but also memory-efficient using quantization technique**s**—making it ideal for fine-tuning large models on consumer-grade hardware.

![image.png](image%202.png)

QLORA introduces multiple innovations designed to reduce memory use without sacrificing performance:

1. **4-bit NormalFloat Quantization**

QLoRA introduces a new data type called **NormalFloat (NF4)**, which is based on quantile quantization. This method ensures minimal information loss by mapping weights into bins (quantiles), optimized for the distribution of weight values.

Weights are assumed to follow a zero-centered normal distribution. To quantize them, we match the distribution range of the data to the range of the NF4 data type:

$$
q_i = \frac{1}{2} \left( Q_X\left( \frac{i}{2^k + 1} \right) + Q_X\left( \frac{i + 1}{2^k + 1} \right) \right)
$$

- Here, $k=4$ (4-bit quantization),
- $Q_X$ denotes the quantiles of the input data,
- $qi$ are the representative quantized values.

2. **Double Quantization**

Quantization constants themselves can consume significant memory. Double quantization compresses these constants by applying a second-level quantization:

- First, quantization constants $c^{\text{FP32}}$ are quantized into 8-bit floats: $c^{\text{FP8}}$,
- Then, a second-level constant $c^{\text{FP32}}_1$ is used to dequantize the above,
- This reduces the overhead from 0.5 bits/parameter to 0.127 bits/parameter, resulting in significant memory savings.

3. **Paged Optimizers**

QLoRA uses NVIDIA’s Unified Memory to enable paged optimization:

- Memory is dynamically swapped between GPU and CPU,
- Prevents out-of-memory errors on large models.

Using the above components, a single QLoRA-enhanced linear layer is defined as:

$$
\mathbf{Y}^{\text{BF16}} = \mathbf{X}^{\text{BF16}} \, \text{doubleDequant}(c_1^{\text{FP32}}, c_2^{\text{k-bit}}, \mathbf{W}^{\text{NF4}}) + \mathbf{X}^{\text{BF16}} \mathbf{L}_1^{\text{BF16}} \mathbf{L}_2^{\text{BF16}}
$$

Where:

- $\mathbf{W}^{\text{NF4}}$ is the quantized base model weight matrix,
- $\mathbf{L}_1,\mathbf{L}_2$ are LoRA adapter matrices,
- doubleDequant performs nested dequantization:

$$
\text{doubleDequant}(c_1^{\text{FP32}}, c_2^{\text{k-bit}}, \mathbf{W}^{\text{k-bit}}) = \text{dequant}(\text{dequant}(c_1^{\text{FP32}}, c_2^{\text{k-bit}}), \mathbf{W}^{\text{4bit}}) = \mathbf{W}^{\text{BF16}}
$$

 

![image.png](image%203.png)

QLoRA enables state-of-the-art performance on large models with lower cost and memory usage, making it a game-changer for resource-efficient fine-tuning.

## Conclusion

LoRA isn’t just a clever optimization trick—it’s a shift in how we think about fine-tuning large language models. By focusing on the most meaningful directions in weight space, LoRA and its variants challenge the assumption that full model fine-tuning is always necessary. Instead, they open the door to efficient, scalable, and interpretable adaptation, even in resource-constrained settings.

As we've seen, techniques like AdaLoRA and QLoRA build upon this foundation, pushing the boundaries of what’s possible with low-rank adaptation. Whether it's reducing memory overhead, adapting ranks dynamically, or fine-tuning models at scale with commodity hardware, these methods are redefining accessibility in AI research and deployment.

The future of fine-tuning may not lie in brute force, but in smart approximations—and LoRA is a strong step in that direction.

## References

- **LoRA: Low-Rank Adaptation of Large Language Models**
    
    *Authors:* Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen
    
    *Link:* [arXiv](https://arxiv.org/abs/2106.09685?utm_source=chatgpt.com)
    
- **AdaLoRA: Adaptive Budget Allocation for Parameter-Efficient Fine-Tuning**
    
    *Authors:* Qingru Zhang, Minshuo Chen, Alexander Bukharin, Nikos Karampatziakis, Pengcheng He, Yu Cheng, Weizhu Chen, Tuo Zhao
    
    *Link:* [arXiv](https://arxiv.org/abs/2303.10512?utm_source=chatgpt.com)
    
- **VeRA: Vector-based Random Matrix Adaptation**
    
    *Authors:* Dawid J. Kopiczko, Tijmen Blankevoort, Yuki M. Asano
    
    *Link:* [arXiv](https://arxiv.org/abs/2310.11454?utm_source=chatgpt.com)
    
- **DoRA: Weight-Decomposed Low-Rank Adaptation**
    
    *Authors:* Shih-Yang Liu, Chien-Yi Wang, Hongxu Yin, Pavlo Molchanov, Yu-Chiang Frank Wang, Kwang-Ting Cheng, Min-Hung Chen
    
    *Link:* [arXiv](https://arxiv.org/abs/2402.09353?utm_source=chatgpt.com)
    
- **LoRA-XS: Low-Rank Adaptation with Extremely Small Number of Parameters**
    
    *Authors:* Klaudia Bałazy, Mohammadreza Banaei, Karl Aberer, Jacek Tabor
    
    *Link:* [arXiv](https://arxiv.org/abs/2405.17604?utm_source=chatgpt.com)
    
- **QLoRA: Efficient Finetuning of Quantized LLMs**
    
    *Authors:* Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, Luke Zettlemoyer
    
    *Link:* [arXi](https://arxiv.org/abs/2305.14314?utm_source=chatgpt.com)v
    
- **AdapterHub: A Framework for Adapting Transformers**
    
    *Authors:* Jonas Pfeiffer, Andreas Rücklé, Clifton Poth, Aishwarya Kamath, Ivan Vulić, Sebastian Ruder, Kyunghyun Cho, Iryna Gurevych
    
    *Link:* [arXiv](https://arxiv.org/abs/2007.07779?utm_source=chatgpt.com)
    
- **Prefix-Tuning: Optimizing Continuous Prompts for Generation**
    
    *Authors:* Xiang Lisa Li, Percy Liang
    
    *Link:* [arXiv](https://arxiv.org/abs/2101.00190?utm_source=chatgpt.com)