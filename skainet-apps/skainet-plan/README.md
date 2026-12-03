# skainet-plan — know before you load

`skainet plan` answers *will this model's weights fit on this device?* from a GGUF **header
alone** (shapes and encodings; no tensor bytes are read). It is the milestone-M0 sample of the
SKaiNET memory architecture (SKEEP-003, #1001/#1013).

The engine knows no model architecture, so this tool plans **weights only**. What a model allocates
besides its weights (caches, activations) is not in the total. For a plan that includes them, use
the tool of the architecture library: the `skainet` CLI of SKaiNET-transformers prints one before
it loads a model.

```
$ ./gradlew :skainet-apps:skainet-plan:run --args="Llama-3.2-1B-Instruct-Q4_K_M.gguf --budget 1.3G"
Llama-3.2-1B-Instruct · llama · ctx 131072
  weights   heap-staged, packed             762 MB   resident
  heap      headroom                         64 MB
  total                                     826 MB   of 1.3 GB  ✔ fits
  weights only: what the model allocates besides its weights is not planned here

$ … --budget 0.7G
  total                                     826 MB   of 716 MB  ✘ does not fit
  suggestions: a smaller model: weights must shrink by ≥ 109 MB (…)

$ … --list 'blk.3.*'
  —   Float32/Q4_K      n=4194304       2 MB   ← blk.3.attn_q.weight
  —   Float32/Q4_K      n=1048576     576 KB   ← blk.3.attn_k.weight
  …
```

Options: `--ctx N` (shown in the report; default: the header's context length, else 2048) ·
`--budget 1.3G|900M|bytes` (default: the JVM's max heap minus the 700 MB reserve of the 2 GB device
profile) · `--profile mobile|desktop|native|browser` · `--list <glob>` over checkpoint tensor names ·
`--no-budget`. Exit code 1 when the plan does not fit the budget.

The planner itself (`sk.ainet.lang.memory.plan`, `StreamingGGUFReader.planInput`) is `commonMain`
code usable from Android and Kotlin/Native directly; this module is the JVM command line. The
weights are priced exactly from the header. A caller that knows the architecture passes a
`RuntimeCostModel` to `planInput` and gets the model's other costs planned too; milestone M1's
plan-vs-actual check compares the plan with what a run allocated.
