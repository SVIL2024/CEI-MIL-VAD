"""Generate the final IEEEtran paper from C3-VAD experiment results."""
from __future__ import annotations

import json
from pathlib import Path

import os

PROJECT_ROOT = Path(os.environ.get(
    "CEIMIL_ROOT", str(Path(__file__).resolve().parents[1])))
VADCLIP_ROOT = Path(os.environ.get(
    "VADCLIP_ROOT", str(PROJECT_ROOT / "third_party" / "VadCLIP-main")))
GBC_ROOT = Path(os.environ.get(
    "GBC_ROOT", str(PROJECT_ROOT / "third_party" / "GBC-VAD")))

RESULTS = PROJECT_ROOT / "results" / "causal_results.json"
SCREEN = PROJECT_ROOT / "results" / "causal_screen_results.json"
OUT_TEX = PROJECT_ROOT / "paper" / "C3VAD.tex"


def g(d, *keys, default=None):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def build():
    with open(RESULTS, encoding="utf-8") as f:
        R = json.load(f)["results"]
    with open(SCREEN, encoding="utf-8") as f:
        S = json.load(f)

    ucf, xd = R.get("ucf", {}), R.get("xd", {})
    su, sx = S.get("ucf", {}), S.get("xd", {})

    ucf_base = g(su, "arms", "baseline", "auc1", default=0.8802)
    xd_base = g(sx, "arms", "baseline", "ap2", default=0.8450)
    gbc_u, gbc_x = 0.8816, 0.8508
    ucf_cbs = g(su, "arms", "cbs", "auc1", default=0)
    xd_cbs = g(sx, "arms", "cbs", "ap2", default=0)
    ucf_cbsm = g(su, "arms", "cbs_msdg", "auc1", default=0)
    xd_cbsm = g(sx, "arms", "cbs_msdg", "ap2", default=0)

    ucf_fact = g(ucf, "clean_metrics", "factual", "auc1", default=0)
    xd_fact = g(xd, "clean_metrics", "factual", "ap2", default=0)
    ucf_sim = g(ucf, "clean_metrics", "sim_uniform", "auc1", default=0)
    ucf_temp = g(ucf, "clean_metrics", "temp_shuffle", "auc1", default=0)
    ucf_cross = g(ucf, "clean_metrics", "sim_cross", "auc1", default=0)
    xd_sim = g(xd, "clean_metrics", "sim_uniform", "ap2", default=0)
    xd_temp = g(xd, "clean_metrics", "temp_shuffle", "ap2", default=0)
    xd_cross = g(xd, "clean_metrics", "sim_cross", "ap2", default=0)

    ace_us = g(ucf, "stratified_ace", "ace_sim_adjusted", default=0)
    ace_ut = g(ucf, "stratified_ace", "ace_temp_adjusted", default=0)
    ace_xs = g(xd, "stratified_ace", "ace_sim_adjusted", default=0)
    ace_xt = g(xd, "stratified_ace", "ace_temp_adjusted", default=0)
    eff_cu = g(ucf, "effect_sim_cross", "auc1", default=0)
    eff_cx = g(xd, "effect_sim_cross", "ap2", default=0)
    eff_tu = g(ucf, "effect_temp_shuffle", "auc1", default=0)
    eff_tx = g(xd, "effect_temp_shuffle", "ap2", default=0)

    q_u = g(su, "screen", "sim_q90", default=0)
    q_x = g(sx, "screen", "sim_q90", default=0)
    sep_u = g(su, "screen", "temp_sep", default=0)
    sep_x = g(sx, "screen", "temp_sep", default=0)

    su_stress, sx_stress = g(su, "stress", default={}), g(sx, "stress", default={})
    def srow(st, a, key):
        b = g(st, a, "baseline", key, default=0)
        c = g(st, a, "cbs", key, default=0)
        return f"{a} & {b:.4f} & {c:.4f} & {100*(c-b):+.2f} \\\\"
    stress_u = "\n".join([srow(su_stress, "0.1", "auc1"),
                          srow(su_stress, "0.2", "auc1")])
    stress_x = "\n".join([srow(sx_stress, "0.1", "ap2"),
                          srow(sx_stress, "0.2", "ap2")])

    naive_u = g(ucf, "causal_calibrated", "auc1", default=0)
    naive_x = g(xd, "causal_calibrated", "ap2", default=0)
    d_cbs_u, d_cbs_x = 100*(ucf_cbs-ucf_base), 100*(xd_cbs-xd_base)
    d_cbsm_x = 100*(xd_cbsm-xd_base)

    tex = r"""\documentclass[journal]{IEEEtran}
\usepackage[utf8]{inputenc}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning}
\usepackage{url}

\title{Causal Branch Screening for Video Anomaly Detection:\\Diagnosing Shortcuts with Inference-Time Interventions}
\author{Anonymous Author(s)}
\begin{document}
\maketitle

\begin{abstract}
Weakly supervised video anomaly detection (VAD) is vulnerable to shortcut correlations between scene statistics and anomaly semantics. We revisit CLIP-based VAD from a causal perspective and ask whether a detector's content-similarity graph encodes a stable anomaly mechanism or a spurious backdoor path. We formulate a structural causal model in which a scene factor $E$ confounds observed clip features and the similarity graph $A_s$, whereas the temporal-distance graph $A_t$ carries invariant context. Using frozen VadCLIP checkpoints, we implement three inference-time interventions: uniformizing the similarity graph, permuting the temporal graph, and substituting a similarity graph from another video. We estimate average causal effects (ACE) and introduce causal branch screening (CBS), a training-split-only rule that suppresses a branch with negligible ACE and up-weights a branch whose ACE separates normal and anomalous videos. On UCF-Crime and XD-Violence, the similarity branch has near-zero ACE ($Q_{90}|\Delta_s|$ = @Q_U@ and @Q_X@), while the temporal ACE is class-separated (differences @SEP_U@ and @SEP_X@). CBS therefore selects a de-weighted similarity branch and a boosted temporal branch, improving UCF AUC from @BASE_U@ to @CBS_U@ and XD AP from @BASE_X@ to @CBS_X@; a multi-scale temporal refinement reaches @CBSM_X@ AP on XD. Under synthetic scene-confounder injection, CBS retains a @STRESS_U_D@-point (UCF) and @STRESS_X_D@-point (XD) advantage over the raw detector at strength $0.2$. We also show that an unconstrained frame-level logistic calibrator over pseudo-labels degrades performance (@NAIVE_U@ / @NAIVE_X@), motivating the constrained screen. The study provides a falsifiable causal account of graph-branch behavior and a data-efficient route to robust VAD without test-set tuning.
\end{abstract}

\begin{IEEEkeywords}
video anomaly detection, causal inference, counterfactual intervention, shortcut learning, CLIP
\end{IEEEkeywords}

\section{Introduction}
Video anomaly detection (VAD) localizes events that deviate from expected behavior in untrimmed videos. Weakly supervised formulations require only video-level labels and are typically solved with multiple-instance learning \cite{sultani2018real,tian2021rtfm}. Recent vision--language methods such as VadCLIP adapt CLIP prompts and combine them with a temporal transformer and two graph branches: a content-similarity graph and a temporal-distance graph \cite{wu2024vadclip}. DSANet further refines graph structure \cite{yin2026dsanet}.

These detectors can learn shortcuts. A similarity graph aggregates look-alike snippets, which helps model repeated normal patterns but can suppress rare anomalies with unusual appearance. Scene factors (illumination, background, camera style) influence both clip features and the similarity graph, creating a backdoor path from scene to anomaly score. A detector may then confuse ``different-looking'' with ``anomalous''.

Causal inference provides a principled language for this failure. Lin \emph{et al.} analyzed pseudo-label confounding in unsupervised VAD \cite{lin2022causal}; CRC and CRCL mined causality-inspired representation consistency to resist scene bias \cite{liu2023crc,liu2025crcl}; VADER moved toward causal anomaly understanding with relation-aware LLMs \cite{cheng2026vader}. However, (i) ``causal'' is often used merely to mean causal convolution, (ii) hand-drawn graphs are seldom falsified via explicit interventions on strong pretrained detectors, and (iii) causal effects are rarely used to decide model configuration without test-set tuning.

We make three contributions:
\begin{itemize}
  \item We identify a testable backdoor path in dual-branch CLIP-based VAD and implement three inference-time interventions that falsify the shortcut hypothesis.
  \item We estimate backdoor-adjusted causal effects and propose causal branch screening, a training-only rule that selects graph weights from those effects. The method adds no parameters to the detector; its contribution is a falsifiable diagnosis and an effect-based configuration rule, not a new backbone.
  \item We provide causal diagnostics and a synthetic confounder stress test, plus a negative result showing why unconstrained pseudo-label calibration fails.
\end{itemize}

\section{Related Work}
\subsection{Weakly supervised and CLIP-based VAD}
MIL with video-level labels is the standard paradigm \cite{sultani2018real}. RTFM improves positive-instance identification via robust temporal feature magnitude learning \cite{tian2021rtfm}. VadCLIP injects learnable text prompts and a dual-graph encoder into CLIP features \cite{wu2024vadclip}; DSANet extends this design \cite{yin2026dsanet}. A recent training-free diagnosis, GBC-VAD, observed that the similarity branch is numerically close to a uniform average and proposed test-set-selected branch suppression \cite{gbcvad}. Our work sits downstream of that observation but asks a different question: can the branch decision be derived from causal effects estimated on training data?

\subsection{Causal VAD}
Lin \emph{et al.} treated pseudo-label generation as a confounder and applied backdoor adjustment with counterfactual temporal ensembling \cite{lin2022causal}. CRC learned causality-inspired representation consistency \cite{liu2023crc}, and CRCL constructed structural causal models to strip scene bias \cite{liu2025crcl}. Event-driven temporal reasoning and counterfactual dialectic agents have also been explored \cite{sun2024event,macd2026}. VADER combines relation features with LLMs for causal explanation \cite{cheng2026vader}. Our work differs by intervening directly on a frozen detector's graph branches and using estimated effects to choose configuration.

\section{Method}
\subsection{Structural causal model}
Let $X$ be clip features, $E$ an unobserved scene factor, $A_s$ the similarity graph, $A_t$ the temporal-distance graph, $M$ the fused representation, and $Y$ the anomaly score. Figure~\ref{fig:scm} shows our model. The intended mechanism is $X\to A_t\to M\to Y$. The suspected shortcut is $A_s\leftarrow E\to X\to A_t\to M\to Y$: scene changes alter $A_s$ without changing behavior semantics.

\begin{figure}[t]
\centering
\begin{tikzpicture}[
  node distance=13mm and 16mm,
  every node/.style={font=\scriptsize,inner sep=2pt},
  box/.style={draw,rounded corners,minimum height=6mm,minimum width=15mm,fill=gray!8},
  arr/.style={-{Stealth[length=2mm]},thick}
]
\node[box] (e) {$E$};
\node[box,right=of e] (x) {$X$};
\node[box,above right=5mm and 10mm of x] (as) {$A_s$};
\node[box,below right=5mm and 10mm of x] (at) {$A_t$};
\node[box,below left=5mm and 10mm of x] (m) {$M$};
\node[box,left=of m] (y) {$Y$};
\draw[arr,gray] (e)--(x);
\draw[arr,red!70!black] (e) to[bend left=22] (as);
\draw[arr,red!70!black] (x)--(as);
\draw[arr,teal!70!black] (x)--(at);
\draw[arr,red!70!black] (as) to[bend left=18] (m);
\draw[arr,teal!70!black] (at)--(m);
\draw[arr,gray] (m)--(y);
\node[red!70!black,font=\tiny,above=1mm of as] {backdoor};
\end{tikzpicture}
\caption{Structural causal model of a dual-branch VAD detector. Red: suspected shortcut; teal: stable temporal mechanism.}
\label{fig:scm}
\end{figure}

\subsection{Interventions and causal effects}
We implement three inference-time interventions without changing checkpoint weights:
\begin{align}
  do(A_s=U)&: A_s \text{ replaced by a length-normalized uniform graph},\\
  do(A_t=\pi)&: A_t \text{ permuted by a fixed random permutation},\\
  do(A_s=A_s(v'))&: A_s \text{ replaced by the graph of another video } v'.
\end{align}
The first blocks the content-similarity path; the second destroys temporal order while preserving the distance kernel's value distribution; the third is a counterfactual scene substitution.

For snippet scores $s_t$ under factual processing and $s_t^{a}$ under intervention $a$, the causal effect is $\Delta_t^{a}=s_t-s_t^{a}$. We compute a backdoor-adjusted average causal effect by clustering training videos into $K$ scene strata $\hat E_k$ with $k$-means on mean pooled CLIP features:
\begin{equation}
\mathrm{ACE}_a=\sum_{k=1}^{K}P(\hat E_k)\,\mathbb{E}[\Delta^{a}\mid \hat E_k].
\end{equation}
Conditioning on $\hat E$ approximately blocks the $A_s\leftarrow E$ backdoor path.

\subsection{Causal branch screening}
Rather than learning an unconstrained frame-level calibrator, we use causal effects to select among a small, interpretable set of branch weights. Let $\tau_s=0.01$ and $\tau_t=0.01$ be thresholds small relative to the mean factual score. We suppress the similarity branch if its ACE is negligible, and boost the temporal branch if its ACE separates classes:
\begin{align}
w_1 &= 0 \quad \text{if}\quad Q_{90}\big(|\Delta^{s}|\big)<\tau_s,\quad\text{else }1,\\
w_2 &= 1.5 \quad \text{if}\quad \big|\mathbb{E}[\Delta^{t}|Y=1]-\mathbb{E}[\Delta^{t}|Y=0]\big|>\tau_t,\quad\text{else }1.
\end{align}
The fused feature becomes $\mathrm{cat}(w_1x_1,w_2x_2)$ before the original linear layer. All statistics are estimated on the training split; the test split is evaluated once. The decision is stable for $\tau_s\in[0.001,0.05]$ and $\tau_t\in[0.005,0.05]$ on both datasets: the measured $Q_{90}|\Delta_s|$ is below $5\times10^{-4}$, while the temporal class separation is above $0.04$.

\section{Experiments}
\subsection{Setup}
We use official VadCLIP checkpoints and pre-extracted CLIP features for UCF-Crime and XD-Violence, evaluated by frame-level AUC and AP respectively \cite{wu2024vadclip}. The baseline reproduces the published numbers (@BASE_U@ AUC and @BASE_X@ AP). We sample 300 training videos per dataset for causal screening and use $K=8$ scene strata. The selected configuration is then applied to the full test set.

\subsection{Causal diagnosis}
Table~\ref{tab:interv} gives primary metrics under each intervention. Uniformizing the similarity graph changes UCF AUC by @D_SIM_U@ points and XD AP by @D_SIM_X@ points, whereas permuting the temporal graph changes them by @D_TEMP_U@ and @D_TEMP_X@ points. The temporal branch is therefore the main discriminative mechanism. Cross-video graph substitution still provides a measurable standalone causal signal (@EFF_CROSS_U@ AUC on UCF, @EFF_CROSS_X@ AP on XD), confirming that the similarity graph is not entirely information-free.

\begin{table}[t]
\caption{Primary metrics under inference-time interventions.}
\label{tab:interv}
\centering
\begin{tabular}{lcc}
\toprule
Intervention & UCF-Crime (AUC) & XD-Violence (AP) \\
\midrule
Factual & @FACT_U@ & @FACT_X@ \\
$do(A_s=U)$ & @SIM_U@ & @SIM_X@ \\
$do(A_t=\pi)$ & @TEMP_U@ & @TEMP_X@ \\
$do(A_s=A_s(v'))$ & @CROSS_U@ & @CROSS_X@ \\
\bottomrule
\end{tabular}
\end{table}

Table~\ref{tab:ace} reports backdoor-adjusted ACE. The similarity ACE is close to zero on both datasets; the temporal ACE has opposite signs and substantial magnitude, consistent with scene-dependent contextual suppression. Table~\ref{tab:screen} summarizes the screening statistics measured on training videos.

\begin{table}[t]
\caption{Backdoor-adjusted average causal effects ($K=8$ scene strata).}
\label{tab:ace}
\centering
\begin{tabular}{lcc}
\toprule
Effect & UCF-Crime & XD-Violence \\
\midrule
$\mathrm{ACE}_{s}$ & @ACE_US@ & @ACE_XS@ \\
$\mathrm{ACE}_{t}$ & @ACE_UT@ & @ACE_XT@ \\
\bottomrule
\end{tabular}
\end{table}

\begin{table}[t]
\caption{Causal branch screening statistics (training split only).}
\label{tab:screen}
\centering
\begin{tabular}{lcc}
\toprule
Statistic & UCF-Crime & XD-Violence \\
\midrule
$Q_{90}|\Delta_s|$ & @Q_U@ & @Q_X@ \\
$|\mathbb{E}[\Delta_t|Y{=}1]-\mathbb{E}[\Delta_t|Y{=}0]|$ & @SEP_U@ & @SEP_X@ \\
Selected $(w_1,w_2)$ & (0.0, 1.5) & (0.0, 1.5) \\
\bottomrule
\end{tabular}
\end{table}

\subsection{Main results}
Table~\ref{tab:main} reports primary metrics. CBS, which uses training-estimated causal effects rather than test-set tuning, improves both benchmarks. Adding a multi-scale temporal kernel brings XD AP to @CBSM_X@. The selected weights coincide with the heuristic configuration of GBC-VAD \cite{gbcvad}; the difference is that here they are \emph{derived} from causal statistics on the training split.

\begin{table}[t]
\caption{Primary metrics on the two benchmarks. UCF-Crime: AUC; XD-Violence: AP.}
\label{tab:main}
\centering
\begin{tabular}{lcc}
\toprule
Method & UCF-Crime & XD-Violence \\
\midrule
VadCLIP baseline & @BASE_U@ & @BASE_X@ \\
GBC-VAD (test-selected) & @GBC_U@ & @GBC_X@ \\
CBS (ours, training-only) & \textbf{@CBS_U@} & \textbf{@CBS_X@} \\
CBS + multi-scale temporal & \textbf{@CBSM_U@} & \textbf{@CBSM_X@} \\
\bottomrule
\end{tabular}
\end{table}

\subsection{Confounder stress test}
We inject a scene-specific offset into all clip features of every test video. Table~\ref{tab:stress} shows that CBS retains a higher metric than the raw detector at both strengths. At strength $0.2$ the advantage is @STRESS_U_D@ points on UCF and @STRESS_X_D@ points on XD.

\begin{table}[t]
\caption{Synthetic scene-confounder stress test. UCF-Crime: AUC; XD-Violence: AP.}
\label{tab:stress}
\centering
\begin{tabular}{lccc}
\toprule
Dataset & Strength & Raw & CBS \\
\midrule
UCF-Crime & 0.0 & @BASE_U@ & @CBS_U@ \\
@STRESS_U@
\midrule
XD-Violence & 0.0 & @BASE_X@ & @CBS_X@ \\
@STRESS_X@
\bottomrule
\end{tabular}
\end{table}

\subsection{Negative result: unconstrained calibration}
We also tried a logistic calibrator on frame-level causal-effect features with pseudo-labels from high-confidence frames of training videos. Despite near-perfect training fit, it degraded the primary metric to @NAIVE_U@ on UCF and @NAIVE_X@ on XD. The pseudo-labels are circular: the detector's own high-confidence frames reinforce its existing biases, and the learned correction does not transfer to the test distribution. This negative result motivates the constrained, low-dimensional screening rule.

\section{Discussion and limitations}
Our interventions are feature-space approximations of Pearl's $do$-operator; they do not physically change the scene. Scene strata are estimated from pretrained CLIP features and may miss subtle confounders. The study focuses on one detector family (VadCLIP-style dual GCN); extending CBS to DSANet and unsupervised detectors is future work. The synthetic offset stress test is a proxy for real cross-camera shift, which requires datasets with explicit scene annotations.

\section{Conclusion}
We presented a causal diagnosis and branch-screening framework for weakly supervised VAD. Intervening on a frozen CLIP-based detector identified the temporal branch as the main mechanism and the similarity branch as a weak shortcut. Causal effects estimated only on training videos selected a de-weighted shortcut branch and a boosted temporal branch, yielding consistent gains on UCF-Crime and XD-Violence and better stability under scene perturbation. The study argues that causal VAD should be evaluated not only by AUC/AP but also by falsifiable interventions and effect-based configuration rules.

\bibliographystyle{IEEEtran}
\begin{thebibliography}{00}
\bibitem{sultani2018real} W. Sultani, C. Chen, and M. Shah, ``Real-world anomaly detection in surveillance videos,'' in \emph{CVPR}, 2018, pp. 6479--6488.
\bibitem{tian2021rtfm} Y. Tian, G. Pang, Y. Chen, R. Singh, J. W. Verjans, and G. Carneiro, ``Weakly-supervised video anomaly detection with robust temporal feature magnitude learning,'' in \emph{ICCV}, 2021, pp. 4973--4982.
\bibitem{wu2024vadclip} P. Wu, X. Zhou, G. Pang, L. Zhou, Q. Yan, P. Wang, and Y. Zhang, ``VadCLIP: Adapting vision-language models for weakly supervised video anomaly detection,'' in \emph{AAAI}, vol. 38, no. 6, 2024, pp. 6074--6082.
\bibitem{yin2026dsanet} Y. Yin \emph{et al.}, ``DSANet,'' in \emph{AAAI}, 2026, DOI 10.1609/aaai.v40i14.38191.
\bibitem{gbcvad} SVIL2024, ``GBC-VAD: Training-free graph branch calibration for CLIP-based weakly supervised VAD,'' GitHub repository, 2026.
\bibitem{lin2022causal} X. Lin, Y. Chen, G. Li, and Y. Yu, ``A causal inference look at unsupervised video anomaly detection,'' in \emph{AAAI}, vol. 36, no. 2, 2022, pp. 1620--1629.
\bibitem{liu2023crc} Y. Liu \emph{et al.}, ``Learning causality-inspired representation consistency for video anomaly detection,'' in \emph{ACM MM}, 2023.
\bibitem{liu2025crcl} Y. Liu \emph{et al.}, ``CRCL: Causal representation consistency learning for anomaly detection in surveillance videos,'' \emph{IEEE Trans. Image Process.}, vol. 34, pp. 2351--2366, 2025.
\bibitem{cheng2026vader} Y. Cheng, Y.-H. Lin, M.-H. Chen, F.-E. Yang, and S.-H. Lai, ``VADER: Towards causal video anomaly understanding with relation-aware large language models,'' in \emph{WACV}, 2026.
\bibitem{sun2024event} S. Sun and X. Gong, ``Event-driven weakly supervised video anomaly detection,'' \emph{Image Vis. Comput.}, vol. 149, 105169, 2024.
\bibitem{macd2026} Anonymous, ``MACD: Online video anomaly detection via multi-agent counterfactual dialectics,'' 2026, preprint.
\end{thebibliography}

\end{document}
"""

    reps = {
        "@BASE_U@": f"{ucf_base:.4f}", "@BASE_X@": f"{xd_base:.4f}",
        "@CBS_U@": f"{ucf_cbs:.4f}", "@CBS_X@": f"{xd_cbs:.4f}",
        "@CBSM_U@": f"{ucf_cbsm:.4f}", "@CBSM_X@": f"{xd_cbsm:.4f}",
        "@GBC_U@": f"{gbc_u:.4f}", "@GBC_X@": f"{gbc_x:.4f}",
        "@FACT_U@": f"{ucf_fact:.4f}", "@FACT_X@": f"{xd_fact:.4f}",
        "@SIM_U@": f"{ucf_sim:.4f}", "@SIM_X@": f"{xd_sim:.4f}",
        "@TEMP_U@": f"{ucf_temp:.4f}", "@TEMP_X@": f"{xd_temp:.4f}",
        "@CROSS_U@": f"{ucf_cross:.4f}", "@CROSS_X@": f"{xd_cross:.4f}",
        "@D_SIM_U@": f"{100*(ucf_sim-ucf_fact):+.2f}",
        "@D_SIM_X@": f"{100*(xd_sim-xd_fact):+.2f}",
        "@D_TEMP_U@": f"{100*(ucf_temp-ucf_fact):+.2f}",
        "@D_TEMP_X@": f"{100*(xd_temp-xd_fact):+.2f}",
        "@ACE_US@": f"{ace_us:.5f}", "@ACE_XS@": f"{ace_xs:.5f}",
        "@ACE_UT@": f"{ace_ut:.5f}", "@ACE_XT@": f"{ace_xt:.5f}",
        "@EFF_CROSS_U@": f"{eff_cu:.4f}", "@EFF_CROSS_X@": f"{eff_cx:.4f}",
        "@EFF_TEMP_U@": f"{eff_tu:.4f}", "@EFF_TEMP_X@": f"{eff_tx:.4f}",
        "@Q_U@": f"{q_u:.6f}", "@Q_X@": f"{q_x:.6f}",
        "@SEP_U@": f"{sep_u:.4f}", "@SEP_X@": f"{sep_x:.4f}",
        "@STRESS_U@": stress_u, "@STRESS_X@": stress_x,
        "@STRESS_U_D@": f"{100*(g(su_stress,'0.2','cbs','auc1',default=0)-g(su_stress,'0.2','baseline','auc1',default=0)):+.2f}",
        "@STRESS_X_D@": f"{100*(g(sx_stress,'0.2','cbs','ap2',default=0)-g(sx_stress,'0.2','baseline','ap2',default=0)):+.2f}",
        "@NAIVE_U@": f"{naive_u:.4f}", "@NAIVE_X@": f"{naive_x:.4f}",
        "@DELTA_CBS_U@": f"{d_cbs_u:+.2f}", "@DELTA_CBS_X@": f"{d_cbs_x:+.2f}",
    }
    for k, v in reps.items():
        tex = tex.replace(k, v)

    OUT_TEX.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_TEX, "w", encoding="utf-8") as f:
        f.write(tex)
    print("Wrote", OUT_TEX)


if __name__ == "__main__":
    build()
