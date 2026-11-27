# Dyadic Organism: DNA That Learns How to Make DNA

Technical blueprint · v0.1 · proposed design

## 1. Architecture

One organism carries two inherited records. The **solution genome** encodes a candidate answer. The **recipe genome** encodes how to generate, rank, and revise candidates, including candidates for the recipe itself. Both can mutate. A fixed runner interprets both as data and owns the task, verifier, budgets, scoring and checkpoints. Start with local, finite math tasks. No generated code, network access or deployment is required.

A recipe earns its place by producing better descendants **from the same starting genomes under the same budget**, not by inheriting the champion.

## 2. The mod-2 tower

At depth k the strand encodes two residues (x,y) modulo 2^k. The four lifts are:

    (x,y) → (x + a·2^k, y + b·2^k), a,b ∈ {0,1}
    00 → A, 01 → C, 10 → G, 11 → T

Read from the least significant bits upward: x = Σ a_i·2^i and y = Σ b_i·2^i. Appending one letter fixes one new bit in each coordinate without altering previous bits. Removing the last letter reduces both coordinates modulo the previous power of two. At fixed depth N the 4^N strands are in one-to-one correspondence with pairs of N-bit integers. Store depth separately: trailing A letters change the resolution even when the integers stay the same.

Example: GC encodes (1,2) mod 4. Its four children at depth 3 are GCA=(1,2), GCC=(1,6), GCG=(5,2), and GCT=(5,6). A **lift** preserves GC; rewriting one of its letters changes an earlier decision.

Encode the recipe using the same alphabet: serialize a versioned vector of fixed-width integer fields, pack the resulting bits in pairs, and decode each pair as a letter. This is a reversible representation, not a claim that a bit can recover arbitrary information.

## 3. What the recipe learns

| Field | What it controls |
|---|---|
| lift_weights | Four letter weights per depth bucket and last letter; include a root entry |
| operator_weights | Choose lift, rewrite, truncate, crossover, or fresh start |
| edit_depth_weights | Prefer changes near the root, middle, or tip |
| attempts_per_parent | Allocate trials between parents or promising prefixes |
| exploration_rate | Mix policy choices with uniform choices, with a fixed nonzero floor |
| recipe_edit_weights | Choose which recipe fields to mutate and by how much |

In v1 use byte weights and normalize each choice group, falling back to uniform if all weights are zero. Clamp valid ranges after mutation, allow only operators legal at the current depth, and charge rejected proposals to the budget. Crossover at depth k keeps the lower k letters of one parent and the remaining letters of the other. Cross recipe strands at field boundaries. Do not let the recipe change the evaluator, hard budgets or promotion criteria.

The parent's recipe_edit_weights help propose its children's recipes. Those weights can themselves change in the children. Test each child recipe in matched episodes before it may become the parent. That closes the learning loop without requiring the organism to rewrite its own runtime.

## 4. Evaluation and credit

Compare solutions lexicographically by:

    (passes_all_required_checks, cases_passed, -operation_count, -encoded_size)

Only a passing solution can become the released champion. For problems without a complete finite check, keep proof verification distinct from passing sampled cases. Operation count is the v1 primary speed metric; record wall time separately.

For every recipe comparison, clone the same seed pools, match task batches and RNG seed schedules, and impose equal work budgets. Charge proposal generation, decoding and verification, not just the runtime of the winning candidate. Compare each recipe's best result at the cutoff:

    recipe_value = (wins + 0.5·ties) / paired_episodes

A win means the best result beats the comparator's under the fixed score. Rank trial recipes against a fixed baseline and require a separate paired comparison with the incumbent before promotion. Record paired speed and correctness deltas as well as wins. Keep a locked final test set separate from training and promotion.

## 5. One generation

    load checkpoint or initialize
    propose child recipes from incumbent and archived recipes
    assign each recipe the same starter pools, tasks and budgets
    for each recipe and each episode:
        copy the starter pool
        while budget remains:
            propose a solution genome using the recipe
            evaluate it and record cost, outcome and lineage
            retain elite candidates and diverse prefixes
        record the best result and work to reach it
    compare results and rejoin distinct records in one archive
    promote a recipe only after paired verification
    promote a solution only if it passes the required checks
    commit checkpoint atomically

Canonical candidate identity is a hash of (schema, depth, strand). Store ancestry edges separately so that a duplicate from multiple parents does not erase lineage. Evaluation receipts also include task and evaluator versions, budget, seed, and measured results. Merge worker records in a fixed order. Checkpoint the archive, incumbent, generation, evaluator and task-split hashes, remaining budget, and RNG state; resume reproducibly. Use a finite run budget and an operator-controlled stop.

## 6. What makes the tower exact

At depth N set V(p)=S(p), the verified terminal score. At smaller depths:

    V(p) = max(V(pA), V(pC), V(pG), V(pT))

If shorter genomes are allowed, add the option of stopping and scoring the prefix itself. The learner can rank children by promise. It can skip a branch **with a guarantee** only when a valid upper bound on every completion is below the incumbent's score. For example, if the objective is negative Hamming distance to a known target strand, the mismatches already fixed by a prefix give such a bound. A prediction alone is not a bound. Without exploitable structure, exact search can still require all 4^N leaves.

## 7. First build and pass criteria

1. **Codec:** Exhaustively round-trip all strands through depth 4. Check all four lifts reduce to their parent, including strands ending in A.
2. **Toy benchmark:** Use target strands with hidden answers and score queries. Include both direct Hamming-distance tasks and tasks that score after a deterministic nonlocal permutation of the encoded index. Enumerate small trees to establish ground truth. Test provable pruning separately on instances that expose an admissible prefix bound.
3. **Recipe test:** Compare against uniform proposals, fixed mutation, and an ablation with recipe_edit_weights frozen. Report valid-solution rate, median and tail work to target, and total work with recipe training included. Test on unseen instances.
4. **Persistence test:** Interrupt and resume a run; compare the final archive and receipts with an uninterrupted run. Verify malformed genomes and invalid certificates are rejected and that the recipe cannot edit the scoring rules.

The first meaningful result is a recipe that makes better genomes on unseen tasks and beats the frozen-recipe version after counting its own training cost. Save the winning strands, decoder version and receipts together.
