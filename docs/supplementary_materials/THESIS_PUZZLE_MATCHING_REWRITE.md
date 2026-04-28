# Puzzle Matching Rewrite

Only the puzzle matching section is rewritten below. The vision module and MuJoCo execution section are intentionally omitted.

```tex
\subsection{Puzzle Matching Algorithm}

The goal of the puzzle matching module is to recover adjacency relationships between fragments from local geometric information and to construct a globally consistent puzzle layout. The overall framework consists of two levels. First, pairwise compatibility scores are computed between puzzle-piece edges to form a compatibility graph. Second, a global assembly strategy is applied on top of this graph to recover the full puzzle layout. This design follows the general paradigm of local compatibility estimation combined with global optimization \cite{5540212,8}.

\subsubsection{Edge Compatibility Scoring}

An accurate evaluation of edge compatibility is critical for puzzle reconstruction. Unlike appearance-driven methods that rely mainly on color, texture, or gradient continuity \cite{3}, the proposed system focuses on boundary geometry, which is more suitable for irregular jigsaw pieces whose discriminative information is concentrated on the contour.

Let $e_a$ and $e_b$ denote two candidate edges represented by the normalized point sequences produced by the preceding vision module. Before fine-grained scoring, several hard filtering rules are applied to remove clearly infeasible pairs. First, two edges from the same puzzle piece are never matched. Second, flat edges are excluded from non-flat matching, and pairs with incompatible edge types such as tab--tab or blank--blank are rejected. Third, coarse geometric filtering is performed using the arc-length ratio and the chord-length ratio. In the current implementation, a pair is discarded if either ratio exceeds $1.8$. These rules substantially reduce the number of pairs that enter the more expensive registration stage.

After filtering, the geometric compatibility between two edges is evaluated by rigid curve alignment. For edge $e_a$, let $\mathbf{u}=\{u_i\}_{i=1}^{n}$ denote its normalized point sequence, and for edge $e_b$, let $\mathbf{v}=\{v_i\}_{i=1}^{n}$ denote the reversed normalized sequence. To account for residual endpoint uncertainty, the algorithm searches over a discrete shift window $d \in [-12,12]$. For each shift, the overlapping subsequences are extracted, subject to a minimum overlap of $\max(20,0.75n)$ points. A rigid transformation $(R,t)$ is then estimated by the Kabsch alignment procedure, and the shape discrepancy is measured by the root mean square error (RMSE):
\[
S_{\mathrm{shape}}(e_a,e_b)
=
\min_{d,R,t}
\sqrt{
\frac{1}{m_d}
\sum_{i=1}^{m_d}
\left\|Ru_i+t-v_i\right\|_2^2
},
\]
where $m_d$ is the number of overlapping points under shift $d$. This term is the dominant component of the final compatibility score.

To suppress scale-inconsistent matches, a length-consistency term is introduced:
\[
S_{\mathrm{len}}(e_a,e_b)
=
0.8\left|\log\frac{L_a}{L_b}\right|
+
0.2\left|\log\frac{C_a}{C_b}\right|,
\]
where $L_a$ and $L_b$ are the arc lengths of the two edges, and $C_a$ and $C_b$ are their chord lengths. This term penalizes pairs with similar local shape but inconsistent physical extent.

A curvature-consistency term is also computed on the aligned overlap. For a point sequence $\mathbf{p}$, the discrete turning curvature at location $i$ is defined as
\[
\kappa_i
=
\operatorname{atan2}
\left(
(\mathbf{p}_i-\mathbf{p}_{i-1}) \times (\mathbf{p}_{i+1}-\mathbf{p}_i),
(\mathbf{p}_i-\mathbf{p}_{i-1}) \cdot (\mathbf{p}_{i+1}-\mathbf{p}_i)
\right).
\]
The curvature mismatch is then measured by the RMSE between the two signed curvature sequences after orientation reversal:
\[
S_{\mathrm{curv}}(e_a,e_b)
=
\operatorname{RMSE}\!\left(\kappa(\mathbf{u}),-\kappa(\mathbf{v})\right).
\]
If curvature cannot be reliably evaluated because the aligned overlap is too short, a fixed fallback penalty is used.

Finally, a soft type penalty is introduced when one or both edge types are uncertain. If an edge is labeled as \textit{unknown}, the penalty is scaled by the mean type confidence:
\[
S_{\mathrm{type}}(e_a,e_b)
=
\lambda_u
\left(
1-\frac{c_a+c_b}{2}
\right),
\]
where $\lambda_u=0.30$ in the current implementation, and $c_a,c_b \in [0,1]$ are the type-confidence values of the two edges. For known compatible types, this term is zero.

The final edge compatibility score is computed as
\[
S_{\mathrm{total}}
=
0.80\,S_{\mathrm{shape}}
+
0.15\,S_{\mathrm{len}}
+
0.05\,S_{\mathrm{curv}}
+
0.05\,S_{\mathrm{type}}.
\]
Lower values indicate better compatibility. In addition to the raw score, a similarity value $\exp(-S_{\mathrm{total}})$ is stored for ranking. For the standard candidate graph used in the assembly stage, only the top-$k$ neighbors of each edge are retained, with $k=30$ in the current implementation.

\subsubsection{Global Assembly Framework}

Given the pairwise edge scores, puzzle solving is formulated as a constrained layout optimization problem. Let $\mathcal{S}$ denote the set of puzzle slots, and let each assignment be written as $x_s=(p,r)$, where $p$ is the piece identity and $r \in \{0,1,2,3\}$ is the rotation. For two neighboring slots $s$ and $t$, the assembly-stage pairwise cost is defined as
\[
C(x_s,x_t)
=
S_{\mathrm{total}}(e_s,e_t)
+
\pi_{\mathrm{type}}(e_s,e_t)
+
0.08\left|\log\frac{\ell_s}{\ell_t}\right|,
\]
where $e_s$ and $e_t$ are the contacting edges induced by the current rotations, $\pi_{\mathrm{type}}$ is an additional type penalty used during layout search, and $\ell_s,\ell_t$ are the corresponding edge lengths. The total layout score is then computed by summing all horizontal and vertical adjacency costs:
\[
E(X)=\sum_{(s,t)\in\mathcal{N}} C(x_s,x_t),
\]
where $\mathcal{N}$ is the set of adjacent slot pairs. In the implementation, this score is further decomposed into a boundary score and an interior score in order to analyze whether reconstruction errors mainly originate from the perimeter stage or from the interior stage.

All small- and medium-scale methods in this work follow a perimeter-first two-stage framework. In the first stage, pieces classified as corners and borders are assigned to perimeter slots to recover the outer ring of the puzzle. In the second stage, the interior slots are filled under the constraints imposed by the recovered boundary. During this process, an outward-flat orientation penalty is used to discourage invalid rotations, and local slot evaluation is based on the average compatibility with already placed neighbors. Candidate interior placements are generated from neighboring assignments using the retained edge-candidate lists, so the search remains guided by local geometric consistency rather than by exhaustive permutation search.

\subsubsection{Compared Assembly Strategies for Small and Medium Puzzles}

For small- and medium-scale puzzles, five global assembly variants are compared: \textit{paper}, \textit{hybrid}, \textit{proposed}, \textit{sparse}, and \textit{ann}. All five variants share the same low-level edge representation and the same compatibility scoring function. Their differences arise from the candidate graph used for assembly, the perimeter solver, and the second-stage interior completion strategy.

\paragraph{paper}
The \textit{paper} method is the most search-intensive baseline. In the perimeter stage, it first constructs a directional boundary transition matrix between boundary pieces. This matrix is built by testing outward-flat hypotheses and evaluating clockwise boundary transitions using shape-dominant compatibility costs. Based on this matrix, the algorithm generates multiple candidate perimeter cycles using nearest-neighbor initialization, $2$-opt refinement, and stochastic restarts. In parallel, it also performs a slot-aware beam search under hard corner-slot constraints. For each candidate cyclic order, the piece rotations around the perimeter are assigned by dynamic programming while enforcing flat-side and corner-slot consistency.

After a candidate perimeter layout is obtained, each seam is evaluated and classified as correct, incorrect, or undecidable. This classification is then fed back to the boundary transition matrix: reliable seams are reinforced, incompatible seams are suppressed, and row/column exclusion is applied to lock highly confident matches. The perimeter solver iterates between cycle generation, slot-constrained assignment, seam classification, and matrix update until convergence or until the search budget is exhausted.

In the second stage, \textit{paper} uses a $k$-best interior search. Multiple partial layouts are maintained in a beam, and at each step several candidate piece--rotation pairs are considered for the next interior slot. The best layout is selected according to accumulated local costs. Therefore, \textit{paper} emphasizes global consistency and relatively exhaustive search, but at the cost of significantly higher runtime.

\paragraph{hybrid}
The \textit{hybrid} method uses exactly the same perimeter solver as \textit{paper}, so boundary recovery remains strong and globally constrained. Its difference lies in the second stage. Rather than stopping after the basic $k$-best interior initialization, \textit{hybrid} continues with a lightweight refinement pipeline composed of greedy interior completion, removal and reinsertion of high-cost interior slots, and local rotation refinement. Therefore, \textit{hybrid} should be understood as a \textit{paper}-style perimeter solver followed by a more efficient second-stage repair process, rather than as a complete replacement of the $k$-best strategy.

\paragraph{proposed}
The \textit{proposed} method is the main efficiency-oriented variant in this work. In the perimeter stage, it uses a localized greedy solver. Starting from each feasible corner initialization, pieces are assigned sequentially along the perimeter slots by selecting the currently best piece--rotation pair according to local edge compatibility and outward-orientation consistency, without performing the heavier loop search used by \textit{paper}. After a complete perimeter is obtained, its quality is evaluated by the number of incompatible seams and the average perimeter cost. If the initial perimeter is not sufficiently reliable, the algorithm automatically falls back to the \textit{paper} perimeter solver. In the current implementation, this fallback is triggered when the number of incompatible seams exceeds $2$ or when the average perimeter cost is greater than $0.08$.

After perimeter construction, \textit{proposed} applies the same second-stage pipeline as \textit{hybrid}, namely $k$-best interior initialization, greedy completion, high-cost slot repair, and local rotation refinement. As a result, \textit{proposed} is best characterized as a fast greedy-first solver with a robust global fallback mechanism.

\paragraph{sparse}
The \textit{sparse} method does not primarily modify the global solver itself. Instead, it compresses the candidate graph before assembly. For each edge, only a small subset of promising neighbors is retained according to a best-buddy style pruning rule. In the current implementation, at most six neighbors are preserved per edge. Preference is given to the top-ranked candidates, mutual best-buddy pairs, candidates whose scores are within a small absolute margin of the best score, and candidates that remain sufficiently better than the second-best alternative. After this pruning step, assembly is still performed using the \textit{paper} perimeter solver and the same second-stage refinement pipeline as \textit{hybrid}. Thus, \textit{sparse} is more accurately described as a candidate-graph compression variant than as a fundamentally different layout optimizer.

\paragraph{ann}
The \textit{ann} method also modifies the candidate graph, but it does so through descriptor-based retrieval rather than best-buddy pruning. Each non-flat edge is represented by a compact descriptor constructed from resampled boundary geometry. In the current implementation, this descriptor consists of resampled height values, their first-order differences, and several global edge statistics. For each source edge, compatible target edges are first shortlisted in descriptor space, and only the best retrieved neighbors are retained for the assembly graph. The final shortlist size is $10$ per edge, with an over-query factor of $4$ before final pruning.

Importantly, \textit{ann} does not replace the earlier edge-scoring stage. Instead, it uses descriptor retrieval to construct a smaller candidate graph, and whenever an exact compatibility score is already available, that exact score is reused during ranking. The resulting assembly is then performed using the \textit{paper} perimeter solver and the same second-stage refinement pipeline as \textit{hybrid}. Therefore, \textit{ann} should be regarded as a retrieval-enhanced candidate-selection variant rather than as a completely independent assembly framework.

Overall, the differences among \textit{paper}, \textit{hybrid}, \textit{proposed}, \textit{sparse}, and \textit{ann} do not arise from different front-end visual features. Instead, they arise from different ways of organizing perimeter recovery, candidate compression, interior completion, and local refinement on top of the same underlying edge compatibility model.

\subsubsection{Large-Scale Assembly Strategy}

When the puzzle size increases further, the direct extension of the small- and medium-scale perimeter-first pipeline becomes less stable because the search space grows rapidly and local mistakes are harder to correct. For this reason, a specialized large-scale strategy is adopted.

The large-scale method still follows the boundary-first then interior reconstruction principle, but strengthens both stages. In the boundary stage, the system augments the boundary score table with dense exact rescoring among non-flat boundary edges and then applies a scaled \textit{paper}-style frame solver with a larger search budget. This makes the perimeter stage more conservative and more robust for large puzzles, where early boundary errors can severely affect the downstream solution space.

In the interior stage, the system no longer relies on a single deterministic filling path. Instead, it maintains multiple candidate layouts in a frontier-based $k$-best search. At each iteration, the next slot is selected from the current frontier, several candidate piece--rotation pairs are expanded, and only the best partial layouts are kept according to accumulated local cost. Additional greedy completion, high-cost slot repair, and local rotation refinement are then applied. In the current implementation, several large-puzzle variants with different frontier widths and repair budgets are evaluated, and the final output is selected according to the resulting total layout score.

Therefore, the key characteristic of the large-scale strategy is that it explicitly preserves multiple candidate branches while simultaneously strengthening global structural constraints at the perimeter. Compared with purely local greedy assembly, this design is more computationally involved, but it provides substantially better robustness for puzzles with hundreds of pieces.

In summary, the puzzle matching module combines local geometric compatibility estimation with globally constrained layout optimization. For small- and medium-scale problems, the framework emphasizes efficient perimeter-first heuristic assembly and compares several variants built on the same compatibility model. For large-scale problems, it adopts a more conservative branch-preserving strategy with stronger boundary constraints and multi-candidate interior exploration. This unified formulation makes it possible to analyze how different assembly designs affect runtime, scalability, and reconstruction quality under a common matching backbone.
```
