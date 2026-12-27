# Boti — An Educational Language Model

Boti is an English language model built in PyTorch and trained from scratch on **10 billion tokens**. It has **488,686,592 parameters**. The project follows one model from random initialization through text prediction and instruction tuning, so you can see which abilities emerge at each stage and which mistakes remain.

**Want to chat?** Start with `model.pt`. The two other checkpoints are for comparison. You do not need to train Boti or download its training data to use it.

[How to run Boti](#download-and-run-on-windows) · [Architecture](#architecture) · [Training](#how-boti-was-trained) · [Results](#what-improved) · [Math and correction formulas](#the-math-behind-boti) · [Troubleshooting](#troubleshooting)

## Download and run on Windows

1. On the repository's **Code** tab, choose **Code → Download ZIP**. In File Explorer, right-click the ZIP and select **Extract All**.
2. Open **Releases** on the repository page. Expand **Assets** for the release that matches your code. Download the model files listed below. GitHub's automatic **Source code (zip)** only contains files committed to the repository.
3. Put the downloaded files in the extracted folder **beside** `chat.py`. If you already have `Boti_Complete_3_Versions.zip`, extract it and skip the separate downloads.
4. Open the folder containing `chat.py`. On Windows, double-click `Start_Boti.bat`. If the window closes or you want to install the dependencies yourself, use PowerShell below.

| File | Approximate size | What it contains |
| --- | ---: | --- |
| `model.pt` | 932 MiB | The instruction-tuned version for conversation |
| `base10B.pt` | 1.82 GiB | The pretrained model before chat tuning |
| `random.pt` | 932 MiB | Untrained weights for a baseline |

For the complete three-version setup, download all three files. The weights alone occupy about 3.64 GiB. Allow additional space for Python, PyTorch and the extracted files.

### Manual setup in PowerShell

Install **64-bit Python 3.12** with the Windows Python launcher. Open the extracted folder in File Explorer, type `powershell` in the address bar and press Enter. Run these commands one at a time.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe chat.py
```

If the program asks which version to use, choose the trained chat model. Wait for the input prompt, then type a question in English. To start another session later, open PowerShell in the same folder and run only the last command.

### Manual setup on Linux or macOS

With Python 3.12 and a compatible PyTorch build available, the equivalent commands are below. The Windows batch file is unnecessary on these systems. These platforms have not been verified with the packaged launcher.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python chat.py
```

### First questions to try

```text
What is a donut?
My name is Michael. My brother's name is Daniel. What is my name?
A Flumbex has six legs. A Zorvex has eight legs. How many legs does a Flumbex have?
If I have 17 apples and give away 8, how many remain?
```

Swap Michael and Daniel and ask again. A model that follows the speaker should change its answer. Then change “What is my name?” to “What am I called?” to see how much the wording matters.

## What's in the project?

| File | Purpose |
| --- | --- |
| `boti.py` | Defines the Transformer and its computations |
| `chat.py` | Runs the interactive chat |
| `tokenizer.json` | Maps text to the token IDs the model learned |
| `requirements.txt` | Lists Python dependencies |
| `Start_Boti.bat` | Windows launcher |
| `README.txt` | Notes included with the three-version bundle |
| `*.pt` | Model weights at different stages |

Keep the tokenizer and checkpoints from the same release together. Changing the tokenizer can change what each token ID means.

## How Boti writes an answer

Suppose you type **“The capital of Italy is”**. The tokenizer breaks the text into pieces called tokens. Boti looks up a list of 1,024 numbers for each piece. Its 24 layers process those numbers, using earlier words to help interpret later ones.

The model then scores every possible next token. If it selects “ Rome”, that token becomes part of the text for the next prediction. The process repeats until a stopping condition or length limit is reached. A likely continuation can still be factually wrong.

The **context** is the text available for the current prediction. The **weights** are the numbers learned during training. A chat program can include earlier messages in the context. Answering a message alone does not permanently update Boti's weights.

## Architecture

Boti is a dense, decoder-only Transformer. It predicts one token at a time.

| Component | Configuration |
| --- | --- |
| Trainable parameters | 488,686,592 |
| Transformer blocks | 24 |
| Vocabulary | 65,536 tokens, byte-level byte pair encoding (BPE) |
| Maximum architectural context | 4,096 tokens, including the generated continuation |
| Hidden width | 1,024 |
| Attention | 16 query heads, 4 key/value heads, 64 dimensions per head |
| Position encoding | Rotary position embeddings (RoPE) |
| Feed-forward network | SwiGLU, intermediate width 4,864 |
| Normalization | Pre-RMSNorm and a final RMSNorm |
| Input and output | Shared embedding weights |

**Causal attention** lets a token use the text up to its own position. **Grouped-query attention** lets four query heads share each key/value head. This reduces the amount of information stored during generation. A **KV cache** reuses earlier attention calculations as the answer grows.

**RoPE** represents the relative positions of tokens. **SwiGLU** controls which features pass through the feed-forward network. **Residual connections** let each block add its changes to the information already present. The chat application may use a shorter context than the architecture allows.

## How Boti was trained

### 1. Pretraining from scratch

Boti started with randomly initialized weights. It learned to predict the next token from English text in [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu). Training ran on an NVIDIA GeForce RTX 5090. The 10 billion figure counts tokens processed during pretraining, not parameters or unique documents.

| Training setting | Value |
| --- | --- |
| Objective | Next-token cross-entropy |
| Effective batch | 16 sequences × 4,096 tokens = 65,536 tokens per optimizer update |
| Optimizer | AdamW with betas 0.9 and 0.95 and weight decay 0.1 |
| Learning rate | Peak 0.0003, 2% warmup and cosine decay |
| Gradient clipping | Maximum gradient norm of 1.0 |
| CUDA training | Mixed precision with bfloat16 and gradient accumulation |

The training code packed documents into sequences and saved checkpoints so a run could resume. Validation loss measured how well Boti predicted tokens in held-out text. Lower loss means better prediction on that text. It does not directly measure the percentage of questions answered correctly.

| Pretraining milestone | Validation loss |
| --- | ---: |
| 1 billion tokens | 3.4032 |
| 2 billion tokens | 3.2518 |
| 3 billion tokens | 3.1820 |
| 5 billion tokens | 3.0756 |
| 10 billion tokens, last evaluation | 2.9276 |

The best recorded loss during this run was **2.9078**. A run's best checkpoint and its final checkpoint can differ.

### 2. Supervised fine-tuning (SFT)

Training on question-and-answer examples taught Boti to respond to instructions. One full-model run updated all 24 blocks on **93,040 examples**, including arithmetic, word problems, logic, contextual recall, identity, unknown answers and general instructions. The custom question set contributed 9,540 training examples, with another 1,060 reserved for validation.

A later instruction-tuning run used the following public datasets alongside selected earlier examples. Each dataset link leads to its source and terms.

| Dataset | Skill practiced |
| --- | --- |
| [Smol-SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) | Short instructions and dialogue |
| [Everyday Conversations](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k) | Everyday conversation |
| [Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | Explanations, summaries and writing |
| [BoolQ](https://huggingface.co/datasets/google/boolq) | Yes/no answers grounded in passages |
| [SQuAD 2.0](https://huggingface.co/datasets/rajpurkar/squad_v2) | Reading comprehension and unanswerable questions |
| [OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa) | Science questions |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | Arithmetic word problems |

### 3. Feedback and experiments

The project compared several approaches on separate model copies. These experiments describe the development process. The chat download does not necessarily include every research script or experimental weight update.

- **Human feedback.** Boti generated several answers. A reviewer could rate each one, reject weak answers or write a correction. Saving a rating queued it for training.
- **Weighted SFT.** Experiments gave human corrections more influence. Matching a corrected answer more closely did not guarantee success on a reworded question.
- **DPO and LiPO.** Direct preference optimization compared preferred and rejected answers. Listwise preference optimization used ranked groups. Neither showed a clear overall advantage in the small feedback trials.
- **Answer scoring.** Multiple-choice experiments compared ordinary answer likelihood with reverse scoring, combined scoring and different prompt wordings.
- **Calibration and abstention.** Rescaling scores changed reported confidence. A threshold let Boti skip uncertain questions. Accuracy among the remaining answers could rise while fewer questions were answered.

## What improved?

These results compare the same internal test sets immediately before and after the **93,040-example full-model SFT run**. They describe that experiment, not a benchmark of the final downloadable checkpoint.

| Task | Before | After |
| --- | ---: | ---: |
| Arithmetic | 51/1,000 (5.1%) | 262/1,000 (26.2%) |
| Contextual recall | 104/200 (52%) | 200/200 (100%) |
| Template-based logic | 65/200 (32.5%) | 200/200 (100%) |

Boti learned the tested recall and logic patterns well. It still missed 738 of the 1,000 arithmetic questions. In a separate comparison on 200 ARC-Easy multiple-choice questions, combined scoring rose from 124 correct at 3 billion tokens to 128 near 10 billion. Four additional correct answers on this sample are a small difference.

For a fair comparison, use the same prompts, tokenizer, generation settings and answer criteria across checkpoints. Check new names, new numbers and unfamiliar wording. Record errors as well as improvements.

## The math behind Boti

**What actually corrects a mistake?** Training measures how unlikely the desired answer was, works backward to find which parameters influenced that error, and updates them. A rating supplies evidence for the next training run. Changing a confidence threshold only changes which answers the program shows.

The equations below cover the model, pretraining and the separate Teacher and calibration experiments. They describe different code paths. All logarithms are natural unless a base is shown.

### 1. How a correction becomes a learning signal

Suppose the intended next token is “ Rome”. The following numbers are illustrative. If Boti gives that token a probability of 0.10, the error is larger than if it gives it 0.80.

$$
\ell=-\ln p_{\mathrm{target}},\qquad
-\ln(0.10)\approx2.303,\qquad -\ln(0.80)\approx0.223
$$

For a sequence of $N$ scored tokens, the training loss is the average of these errors. The model sees only the prefix when predicting token $x_t$.

$$
L_{\mathrm{CE}}=-\frac{1}{N}\sum_{t=1}^{N}\ln p_\theta(x_t\mid x_{<t})
$$

Here $\theta$ means all trainable parameters. For a single prediction, the derivative with respect to the raw score $z_j$ of token $j$ is

$$
\frac{\partial\ell}{\partial z_j}=p_j-\mathbf{1}[j=\mathrm{target}]
$$

At 10% probability, the target's derivative is $0.10-1=-0.90$. A wrong token at 60% has derivative $+0.60$. A step against these derivatives would raise the target score and lower the wrong one. Backpropagation uses the chain rule to transfer this signal to shared weights. Other examples also influence the update.

$$
\frac{\partial L}{\partial\theta_k}
=\frac{1}{N}\sum_{t=1}^{N}\sum_j
\left(p_{t,j}-\mathbf{1}[j=x_t]\right)
\frac{\partial z_{t,j}}{\partial\theta_k}
$$

This explains why a corrected answer can become more likely while the first word Boti actually chooses stays the same.

### 2. How text becomes prediction scores

Boti's byte-level BPE tokenizer repeatedly merges frequent adjacent pieces while building its vocabulary. At inference it applies the learned merge rules. A token ID selects a row from the shared embedding matrix $E$.

$$
E\in\mathbb{R}^{65536\times1024},\qquad h_t^{(0)}=E[x_t]
$$

**RMS normalization.** Each block normalizes the size of its input before attention and again before its feed-forward network. The learned scale is $\gamma$ and $d=1024$.

$$
\mathrm{RMSNorm}(h)=\gamma\odot
\frac{h}{\sqrt{\frac{1}{d}\sum_{j=1}^d h_j^2+10^{-5}}}
$$

**Attention.** Let $U=\mathrm{RMSNorm}(H)$ for the current sequence of hidden states. Three projections form queries, keys and values.

$$
Q=UW_Q,\qquad K=UW_K,\qquad V=UW_V
$$

Rotary position embeddings rotate pairs of coordinates in each query and key. For position $t$ and pair $i=0,\ldots,31$, the implementation pairs coordinates $i$ and $i+32$.

$$
\phi_{t,i}=t\,10000^{-2i/64},\qquad
(a',b')=(a\cos\phi-b\sin\phi,\ a\sin\phi+b\cos\phi)
$$

Each attention head compares rotated queries and keys. The causal mask $M$ is zero for visible positions and $-\infty$ for future positions. Dividing by $\sqrt{64}=8$ scales the scores.

$$
A=\mathrm{softmax}\left(\frac{Q'K'^{\mathsf T}}{8}+M\right)V
$$

Four query heads share each key/value head. After joining all 16 head outputs, Boti adds the result back to the original input.

$$
H'=H+\mathrm{Concat}(A_1,\ldots,A_{16})W_O
$$

**SwiGLU.** The next part of the block computes a gate and a value. The symbol $\odot$ means element-by-element multiplication.

$$
U'=\mathrm{RMSNorm}(H'),\qquad
\mathrm{SiLU}(x)=\frac{x}{1+e^{-x}}
$$

$$
H_{\mathrm{next}}=H'+
\left[\mathrm{SiLU}(U'W_g)\odot(U'W_v)\right]W_d
$$

Boti repeats the block 24 times. The final normalized state uses the same embedding table to score all possible next tokens.

$$
z=\mathrm{RMSNorm}(h^{(24)})E^{\mathsf T},
\qquad p_j=\frac{\exp(z_j)}{\sum_k\exp(z_k)}
$$

**Parameter count.** Each block has attention projections, three feed-forward matrices and two learned normalization scales. The key/value projection width is $4\times64=256$.

$$
P_{\mathrm{attention}}=1024(1024+2\cdot256)+1024^2=2{,}621{,}440
$$

$$
P_{\mathrm{FFN}}=3\cdot1024\cdot4864=14{,}942{,}208
$$

$$
P_{\mathrm{block}}=2{,}621{,}440+14{,}942{,}208+2\cdot1024=17{,}565{,}696
$$

$$
P_{\mathrm{total}}=65536\cdot1024+24P_{\mathrm{block}}+1024=488{,}686{,}592
$$

The final 1,024 parameters belong to the last RMSNorm. Sharing the embedding table avoids counting a second vocabulary matrix.

### 3. How training updates the weights

The pretraining code initializes matrix entries from a normal distribution with standard deviation 0.02. Attention output and feed-forward down projections use the smaller scale $0.02/\sqrt{2\cdot24}$.

**Gradient accumulation and clipping.** For a full pretraining step, $N=16\cdot4096=65{,}536$ tokens. A microbatch with $n_b$ tokens contributes its proportional share of the gradient. Clipping limits its combined norm before AdamW runs.

$$
g=\sum_b\frac{n_b}{N}\nabla_\theta L_b,\qquad
g_t=g\min\left(1,\frac{1}{\lVert g\rVert_2+10^{-6}}\right)
$$

**AdamW.** The optimizer tracks a running average of gradients and of squared gradients. These start at zero. Products and squares below operate separately on each parameter.

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2
$$

$$
\hat m_t=\frac{m_t}{1-\beta_1^t},\qquad
\hat v_t=\frac{v_t}{1-\beta_2^t}
$$

$$
\theta_t=(1-\eta_t\lambda)\theta_{t-1}
-\eta_t\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
$$

Pretraining used $\beta_1=0.9$, $\beta_2=0.95$, $\lambda=0.1$ and the AdamW default $\epsilon=10^{-8}$. The learning rate $\eta_t$ controls step size. The decay term gently shrinks weights independently of the gradient.

**Learning rate.** With $n$ tokens processed, target $B=10^{10}$ and warmup $W=0.02B$, the pretraining schedule was

$$
u=\min\left(1,\max\left(0,\frac{n-W}{B-W}\right)\right)
$$

$$
\eta(n)=0.0003\min(1,n/W)\left[0.55+0.45\cos(\pi u)\right]
$$

The rate peaks after 200 million tokens and ends at 0.00003. The later instruction run used a separate schedule. For step $s$ out of $S$, with $w=\max(1,\lfloor S/20\rfloor)$, it used

$$
\eta_{\mathrm{chat}}(s)=2\cdot10^{-6}\min(1,s/w)
\left[0.55+0.45\cos(\pi s/S)\right]
$$

### 4. How Boti learns from human corrections

For question $q_i$ and answer $a_i$ containing $n_i$ target tokens, define the answer log-likelihood and mean error as

$$
\ell_\theta(a_i \mid q_i) = \sum_{t=1}^{n_i} \ln p_\theta(a_{i,t} \mid q_i, a_{i,1:t-1})
$$

Here $a_{i,1:t-1}$ means all answer tokens before position $t$. Dividing the negative log-likelihood by the answer length gives the mean error per token.

$$
L_i = -\frac{\ell_\theta(a_i \mid q_i)}{n_i}
$$

**Supervised fine-tuning.** The question supplies context. The training code scores the answer tokens and ignores prompt and padding positions. Averaging within each answer first keeps a long response from automatically dominating a short one.

$$
L_{\mathrm{SFT}}=\frac{1}{|C|}\sum_{i\in C}L_i
$$

**Teacher V5 weighting.** The experiment assigned a multiplier $w_i$ to each human correction and 1 to ordinary examples. It compared multipliers of 1, 2, 3, 5 and 8. The normalizer uses all $N$ training rows. The update uses the current chunk $C$.

$$
\bar w=\frac{1}{N}\sum_{i=1}^{N}w_i,\qquad
L_{\mathrm{weighted}}=\frac{\sum_{i\in C}w_iL_i}{|C|\bar w}
$$

For example, consider 17 human corrections and 114 other examples with no replay. At 5× weighting, the corrections receive $85/(85+114)=42.7\%$ of the total assigned weight. Adding 32 ordinary replay examples would reduce that share to $85/231=36.8\%$. A 5× multiplier does not guarantee a fivefold improvement in accuracy.

**DPO.** The preference experiment compares the trainable model with a frozen reference. For each candidate answer, the score measures how much its full log-likelihood changed relative to that reference.

$$
s_i=0.1\left[\ell_\theta(a_i\mid q)-\ell_{\mathrm{ref}}(a_i\mid q)\right]
$$

For a preferred answer $+$ and a rejected answer $-$, the loss decreases as the preferred answer gains ground.

$$
L_{\mathrm{DPO}}=-\ln\sigma(s_+-s_-)
=\ln(1+\exp(s_--s_+))
$$

Teacher V4 used a preferred rating of 4 or 5 and a rejected rating of 1 or 2. A rating of 0 meant “unrated.”

**LiPO experiment.** Teacher V4 compared several answers to the same question using a LambdaRank-style weighting. Let $g_i$ be the human grade and $r_i$ the current model rank, starting at zero for the highest score. Ranks are held fixed during each gradient computation.

$$
G_i=2^{g_i-1}-1,\qquad D_i=\frac{1}{\log_2(r_i+2)}
$$

$$
w_{ij}=\max(G_i-G_j,0)\,|D_i-D_j|
$$

$$
L_{\mathrm{LiPO}}=
\frac{\sum_{i,j}w_{ij}\ln(1+\exp(s_j-s_i))}
{\max(10^{-8},\sum_{i,j}w_{ij})}
$$

Equal grades have zero pair weight. A swap matters more when the grade difference is large and one answer ranks near the top.

### 5. How the generator chooses a token

For positive sampling temperature $T$, Boti rescales the scores before sampling. The zero-temperature branch chooses the largest score directly.

$$
p_j(T)=\frac{\exp(z_j/T)}{\sum_k\exp(z_k/T)},\qquad
j_{\mathrm{greedy}}=\arg\max_j z_j
$$

The original generator applied a repetition penalty once to each distinct token among the last 64 generated tokens. Other scores stayed unchanged.

$$
z'_j=\begin{cases}
z_j/1.1 & z_j>0\\
1.1z_j & z_j\le0
\end{cases}
$$

When sampling, the original generator used a cumulative probability cutoff of 0.92. Teacher V4 instead kept the top 60 scores before softmax and used a cutoff of 0.94. For probabilities sorted from largest to smallest, the retained set and sampling distribution are

$$
K=\left\{j:\sum_{k<j}p_{(k)}\le \rho\right\},\qquad
\tilde p_{(j)}=\frac{p_{(j)}\mathbf{1}[j\in K]}{\sum_{k\in K}p_{(k)}}
$$

The token that crosses the cutoff is included. These settings vary by script. Sampling can produce a different answer without teaching Boti a new fact.

### 6. How answers were scored and calibrated

The ARC-Easy calibration experiment scored four supplied choices per question. Let $F_i$ be the answer log-likelihood under the full question prompt, $G_i$ the same score under a shorter prompt and $R_i$ the log-likelihood of the question given the answer. Here $G_i$ is unrelated to the ranking gain above.

$$
F_i=\ell_\theta(a_i\mid q),\qquad R_i=\ell_\theta(q\mid a_i)
$$

$$
S_i^{\mathrm{forward}}=F_i,\qquad
S_i^{\mathrm{combined}}=F_i+R_i,\qquad
S_i^{\mathrm{two}}=(F_i+G_i)/2
$$

The two-prompt experiment averaged **log scores**. Averaging probabilities would give a different result. A separate Teacher V4 ARC check used $F_i/n_i$ to normalize by answer length.

**Temperature scaling.** The calibration script chose the scoring method using the first 40% of the calibration set. It used the remaining 60% to fit a temperature for each method, then evaluated on separate questions.

$$
p_{i,c}(T)=\frac{\exp(S_{i,c}/T)}{\sum_{j=1}^4\exp(S_{i,j}/T)}
$$

$$
T^*=\arg\min_{T\in\mathcal T}\left[-\frac1N\sum_{i=1}^N\ln p_{i,y_i}(T)\right],
\qquad \mathcal T=\{10^{-1+3k/300}:k=0,\ldots,300\}
$$

Here $y_i$ is the correct choice. For a fixed scoring method, positive temperature scaling preserves the top choice. In the 3B-token experiment, the selected combined method used $T=6.31$. Accuracy remained 62%, while average confidence fell from 83.44% to 44.05%. The model went from overconfident to underconfident on average.

**Uncertainty.** For one question, sort the four probabilities from highest to lowest. Confidence is the largest probability. The margin measures how close the runner-up was. Normalized entropy approaches 1 when the choices are equally likely.

$$
c=p_{(1)},\qquad m=p_{(1)}-p_{(2)},\qquad
H=-\frac{\sum_{j=1}^4 p_j\ln p_j}{\ln 4}
$$

**Abstention.** The strict experiment required all three scoring methods to agree and the selected method's confidence to reach 70%. Let $A_i$ be 1 for an accepted answer and 0 otherwise, and $b_i$ be 1 for a correct prediction and 0 otherwise.

$$
\mathrm{coverage}=\frac{\sum_i A_i}{N},\qquad
\mathrm{accepted\ accuracy}=\frac{\sum_i A_ib_i}{\sum_i A_i}
$$

If no question is accepted, accepted accuracy is undefined. In one run, 9 of 10 accepted answers were right, but 190 of 200 questions were skipped. That is **90% accuracy at 5% coverage**.

### 7. How progress was measured

For $N$ evaluation questions, let $p_{i,j}$ be the predicted probability for choice $j$ and $c_i$ the confidence in the top choice.

$$
\mathrm{accuracy}=\frac1N\sum_i b_i,\qquad
\mathrm{mean\ confidence}=\frac1N\sum_i c_i
$$

**Negative log-likelihood** penalizes assigning very little probability to the correct choice. The **Brier score** measures how far the whole probability distribution is from the correct one-hot answer.

$$
\mathrm{NLL}=-\frac1N\sum_i\ln p_{i,y_i},\qquad
\mathrm{Brier}=\frac1N\sum_i\sum_{j=1}^4(p_{i,j}-\mathbf{1}[j=y_i])^2
$$

**Expected calibration error** compares average confidence and accuracy within ten equal-width confidence bins $B_k$. Empty bins contribute zero.

$$
\mathrm{ECE}=\frac1N\sum_{k=1}^{10}
\left|\sum_{i\in B_k}(b_i-c_i)\right|
$$

In the same 3B-token combined run, NLL fell from 1.7189 to 1.0897, Brier from 0.5952 to 0.5842 and ECE from 0.2210 to 0.1795. The probability estimates improved on these measures even though the number of correct answers stayed the same.

**Checkpoint comparisons** count both newly correct and newly incorrect answers on the same questions.

$$
\Delta\mathrm{accuracy}=\frac{N_{\mathrm{newly\ correct}}-N_{\mathrm{newly\ incorrect}}}{N}
$$

In the 3B versus near-5B comparison, 20 answers improved and 18 regressed. The net change was $(20-18)/200=0.01$, or one percentage point.


## Limitations

Boti can invent facts, repeat phrases, confuse people in a conversation and produce incorrect calculations. It can sound confident while doing so. Verify important claims independently. The project is intended for learning and experimentation.

The runnable bundle contains model files and inference code. Reproducing every training experiment would also require the corresponding training scripts, data splits, feedback records and settings.

## Troubleshooting

| Problem | What to check |
| --- | --- |
| Windows cannot find `py` | Install Python 3.12 with the launcher, or use `python -m venv .venv` if `python --version` already shows 3.12. |
| Python cannot open `chat.py` | Run `dir` in PowerShell. Navigate into the extracted folder that contains the script. |
| A checkpoint is missing | Download the missing file from Releases. Keep its exact name and place it beside `chat.py`. |
| A Python module is missing | Install requirements with the same virtual environment's Python executable used to start the chat. |
| The batch window closes immediately | Use the manual PowerShell commands so the error stays visible. |
| Output looks random | Check that you selected the trained model and used its matching tokenizer. Random output is expected from `random.pt`. |

Only load checkpoints from a source you trust. Check the original dataset terms before redistributing training data.

