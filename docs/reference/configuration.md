# Typed SSD settings v1

`engine/ggml/src/ggml-ssd/settings/registry.def` is the authoritative settings registry.
The C++ schema/help and packaged Python schema are generated from that table;
the cross-language contract compares the actual C++ output with the installed
Python resource. There are no environment mirrors or legacy-name aliases.

| Key | Kind / unit | Default literal | Producer | Scope | Backend |
|---|---|---|---|---|---|
| `expert.source` | paths / path | `[]` | plan | all |  |
| `expert.parallel` | integer / GPUs | `1` | launch | all | CUDA, ROCm |
| `cpu.io_cpus` | cpus / CPU ID | `empty` | plan | all |  |
| `cpu.decode_participants` | integer / compute participants | `0` | plan | all |  |
| `prefetch.depth` | integer / predicted experts | `64` | plan | all |  |
| `place.costs` | costs / named us and GB/s terms | `empty` | plan | all |  |
| `prefill.lookahead` | integer / boolean | `1` | plan | all |  |
| `vram.budget` | budget / bytes | `auto` | plan | all |  |
| `vram.max_slots` | integer / slots | `0` | plan | all | CUDA, ROCm, Vulkan |
| `vram.reserve_mib` | integer / MiB | `0` | launch | all | CUDA, ROCm, Vulkan |
| `host.headroom_mib` | integer / MiB | `512` | plan | all |  |
| `host.budget_mib` | integer / MiB | `0` | plan | darwin, windows |  |
| `kv.spill_directory` | paths / path | `[]` | launch | all |  |
| `model.engram_prefetch` | integer / boolean | `0` | model | all |  |
| `model.hc_fused` | integer / boolean | `1` | model | all |  |

These are conservative parser defaults and retained policy priors, not claimed
per-device performance optima. The framework must provide its measured CPU,
cache and placement configuration. The platforms are `linux`, `darwin` and
`windows`; a scope is `all` or the platforms it lists. A backend lists the GPU
backends whose expert tier a key configures: the key parses on every platform, and
an engine built or running without that tier refuses it when it is set. Expert compute runs on
ggml's threads (`-t`, `-tb`, `-C`, `-Cb`, `--cpu-strict`; see
[how it works](../architecture/overview.md#threads)); `cpu.io_cpus` places the executor's
own I/O, prefetch and watch threads, and macOS, which cannot pin threads, only
validates it. Zero decode participants computes each decode phase on every decode thread; a
positive value counts the leading ggml threads of each decode phase, and a
decode call with fewer threads fails. Non-applicable platform keys cannot be
explicitly set. The `vram.*` keys size the expert VRAM tier, which CUDA, ROCm (HIP builds the same sources), and
discrete Vulkan GPUs provide. Its slots each hold
one expert and are sized for the model's largest, so a model that quantizes its
layers differently keeps experts of every layer there. `vram.budget = auto`
gives the tier all the room
the GPU admits; on a GPU that shares the host's memory, such as GB10, that is
the host memory envelope below less the slots the next-layer prefetch lands in,
which are all the RAM cache keeps beside a tier there (with `vram.budget = 0`
the RAM cache takes the envelope). Auto enables no resident VRAM tier where no
CUDA, ROCm, or discrete Vulkan backend runs. On unified-memory Vulkan and Metal GPUs,
the [GPU lane](../architecture/overview.md#the-gpu-lane) can run heavy prompt experts
and supported decode batches from host memory, and Metal computes decode's experts
[in the RAM cache](../architecture/overview.md#decode-in-the-ram-cache). Neither holds a
resident expert cache across layers. A nonzero budget or `auto` enables them, and
`vram.budget = 0` keeps expert compute on the CPU. Without a GPU tier or lane, the CPU sink computes
every routed expert and an explicit nonzero budget is an error.

A byte value for `vram.budget` is the size the tier starts at, not a limit. The
first decode token grows the tier from there into the VRAM that is free. Two
keys bound that growth. `vram.reserve_mib` is the VRAM the tier leaves free for
other processes: growth stops there (with a small margin above it for the
driver), and at a token boundary a tier that finds less than the reserve free
gives its last block back. `vram.max_slots` is the most expert slots the tier
holds; zero sets no limit of its own, and a value below the starting size keeps
the starting size. To keep part of a card for something else, set one of these
rather than a smaller budget.

`expert.parallel` is opt-in and defaults to `1` (disabled). Setting it to `N > 1`
shards each routed MoE layer's experts modulo `N` across `N` discrete GPUs of
the same CUDA or ROCm backend chosen in order from the model's eligible device
list (`--device` when given) while dense weights and attention stay on the
single primary GPU (`--split-mode none`). Each peer GPU runs its own SSD expert
executor and VRAM tier outside the dense graph scheduler, shares the process
host-memory arbiter and CPU thread pool, and sums per-rank partial outputs on
the host. When `cpu.decode_participants` is nonzero with `expert.parallel > 1`,
it caps the total decode compute threads partitioned across active ranks (excess
ranks run sequentially on thread 0; values above the decode thread count are
refused before execution).

On a discrete GPU with growable host buffers, context fitting admits a larger logical
window using available host RAM even when `kv.spill_directory` is empty: layers stay
resident in VRAM when they fit, and any overflow layers—either at initial allocation when
even the first growth step exceeds tight VRAM or as context grows—spill to host RAM,
staging their attention inputs back to the layer's GPU and restoring them when context
shrinks.

For Qwen4-35B-A3B with F16 K and V, `LLAMA_KV_DYNAMIC_Q8=0` disables automatic KV
compression. On a single sequence without MTP, CUDA can keep 4,096 selected rows per
spilled attention layer in a CLOCK cache during single-token decode. This requires
pinned host KV, sparse index output, GPU FlashAttention and enough free KV budget
for both the mirror and compact inputs. The CPU keeps every row. At release,
`[ssd_kv_hot]` reports CLOCK directory hits, misses and allocated device bytes.
If a selection repeats a cold row, the directory counts one miss even though
each occurrence reads host memory. Prefill, CPU attention, quantized caches and
SSD-backed layers use their existing paths.

`kv.spill_directory` accepts one existing local SSD directory. With a growable attention
cache — either a single sequence or a unified multi-sequence cache (`kv_unified`) —
context fitting admits a larger logical window when the SSD has room for the cache and
the original devices can stage the active layers. Layers stay resident in VRAM and host
RAM while they fit; any overflow layers—whether at initial allocation under tight memory
or as context grows past what VRAM and host RAM hold—move to private temporary storage
while the remaining layers stay resident in memory, staging spilled attention inputs back
to their existing devices. Multi-sequence unified caches use sparse on-demand SSD backing so disk space is consumed as cells are reserved and written rather
than upfront for the full logical window. Explicitly setting `kv.spill_directory` for a
non-unified multi-sequence context is rejected; backends that cannot grow their cache
keep their normal fitted context. (The separate single-sequence limit for SSD CPU
experts still applies.)

```sh
inferssd serve -m /path/to/model.gguf --set 'kv.spill_directory=["/path/to/kv-ssd"]'
```

Dense attention can read the entire active KV of spilled layers on each decode token, so
generation throughput after spill depends on how many layers stay resident in VRAM/host
memory and how much of the SSD mapping stays cached in memory. The temporary file is
released when the engine exits or no layer remains on SSD.

`vram.reserve_mib` is VRAM that prefill and decode leave free for other processes.
On a discrete GPU it is kept against what this process holds, not against what the
card has free: another process using the reserve takes nothing from the tier, and
one going beyond it fails its own allocation. When other processes release memory
beyond the reserve, the tier grows into it. The tier also leaves 64 MiB above the
reserve for the driver's own memory. A reserve too large for the model fails at
launch. The framework chooses 1024 MiB when other compute processes are on the GPU
at launch, and 0 otherwise; a setting of yours replaces that choice. On a GPU that
shares the host's memory, the reserve adds to the host memory floor below, and the
tier gives memory back under pressure from any process.

In decode, each layer's graph also predicts the next layer's experts, best first, and
the experts of its first `prefetch.depth` ranks that neither the GPU tier nor the
RAM cache holds are read into that layer's RAM cache slots while the drive would
otherwise wait for the next router. It reads them likeliest first, each while its
read pays: a read the drive finishes in the gap saves a read if the expert is used;
one the gap ends during saves the part it has read if the expert is used and takes
the rest of its drive time from the next layer's reads if not, so it pays when the
expert's chance of use is above the share of its read left at the gap's end; one
the gap ends before it starts is dropped. The chance of use is how often the next
layer selected that rank's predictions so far, the gaps and an expert's read time
are measured as decode runs. A read takes the slot of a less likely entry, never
one of another predicted expert. `0` turns the prefetch off.

`prefill.lookahead = 1` keeps the drive reading through the gap between two layers
of a prompt pass, while the GPU computes the next layer's attention and routing.
Each layer's graph also applies the next layer's router to its input, which
predicts the next layer's experts for every token; an expert's chance of use comes
from how often each rank of the prediction was right so far. The experts the
prediction names that neither the GPU tier nor the RAM cache holds are read into
that layer's RAM cache slots, likeliest first, weighed by the decode prefetch's
rule over the gaps the pass has had so far. A completed read saves the next
layer a drive access if it uses the expert. If the gap ends during a read,
the planner subtracts the fraction of the read still outstanding. Unissued
reads cost nothing. The plan keeps the sequence of reads with the highest
total value across the measured gaps.

Within the target layer, a read takes an empty resident slot first,
then a RAM copy of an expert the GPU tier holds, then the coldest entry
the prediction does not name, and finally a slot without
committed memory. The RAM cache commits a slot's memory when decode first admits an
expert into it, and on unified memory beside a GPU tier it has no slots before the
first decode token. The read-ahead commits such a slot as a decode admission does,
after the same host-memory check, and reads nothing into it when the check finds no
room. When the target layer runs out of slots, the read-ahead first uses zero-loss
sources in order: idle empty resident slots from other layers (except the layer
currently computing), RAM copies of experts the GPU tier also holds (within each
group preferring the smallest slot that fits the target layer's expert), and
already-resident free slots in a bounded transient staging pool. When more slots
increase the plan's total value over the observed gaps, the read-ahead next
grows the transient staging pool strictly from free host-ledger headroom without
touching the persistent RAM cache. Staging slots hold whole experts sized to the
largest layer and ping-pong across two consecutive layers (the current layer
consuming landed hits while the next layer reads ahead), so the virtual pool is
bounded by two layers of experts and a 256 MiB ceiling matching the sink's
per-region host-import limit and Windows working-set headroom. Before the first
gap is observed, initial staging growth is capped to one full I/O ring wave of
whole experts; once gaps are measured, the value rule sizes demand directly.
Only persistent zero-residency in-place backends register staging slots with the
GPU; all other backends keep staging slots pageable and commit/populate newly
admitted slots lazily on the I/O thread only when their reads are actually
issued. Staging slots are recycled across layers, shed incrementally from the
tail under host pressure before persistent cache is shrunk, and released when
decode begins.

If free headroom or the staging limit leaves the plan short, the read-ahead
may borrow the coldest unique entries from finished layers. This requires at
least four active cache layers and one measured gap in the pass. Unique entries
of unreached layers are never borrowed. For mixed strides, the planner prefers
donors large enough for every remaining layer so later layers can reuse them.
For each plan, the planner estimates how many reads pay off in the lower
median of the gaps observed so far. Once two or more gaps are observed, the
plan length is capped at the count that pays off in
`min(p90_gap, 2 * median_gap)` plus one I/O ring wave so recurring heavy-layer
gaps can still use zero-loss slots while isolated outlier stalls cannot feed
back and over-plan later layers. For loans of unique entries from finished
layers, the planner doubles the steady count to cover the current and next
layers, subtracts compatible empty and lent slots and all resident or in-flight
staging slots, and caps each individual layer's new loans at the single-layer
steady count so one layer cannot starve the next. Each borrowed slot returns
empty after use and can refill during prefill admission or decode without
discarding and repopulating its pages.
Reads into the layer's own slots stay cached.
The planner stops issuing reads when the next layer's call starts. A reserved
slot keeps its original entry unless a read into it was issued. Lookahead
requires a RAM cache that the prompt pass reads. `0` disables it for A/B timing.

At load, once the server's first pass is done and before any request, the expert
caches take their experts from the drive. No request has named an expert yet, so
each layer's experts are taken in their order: the GPU tier's empty slots, shared
alike among the layers, take each layer's first experts, and the RAM cache's empty
slots the next ones. Nothing from earlier runs is kept or used. A prompt's seeds
and decode's admissions treat a slot holding an unused preloaded expert like
an empty slot. Within that expert's own layer, the read-ahead can reuse its
slot if the prediction leaves it out. At the next prompt, the GPU tier treats
experts loaded during the previous prompt the same way if decode never used
them. They stay cached until something takes their slot. On a
discrete GPU the tier is made at load and first grows into the card, once the
load's pass has shown that the device memory other work holds has
settled. The load then leaves the graph reserved for decode's single token, as a
request's prefill does, so the tier grows into the memory a prompt's graph does
not need; each prompt's prefill reserves its own graph and takes back what that
needs from the tier. Every device allocation is admitted against the card's free
memory before it is made, and the tier gives back what it needs: on Windows an
allocation past the free memory would not fail (WDDM backs the excess with host
memory, read over the link and charged to commit). Whenever the tier gives memory back, it keeps its most
valuable experts: the ones in the block it frees move into the slots of the
least used ones first.

The host memory ledger has two terms on every platform, and they size the expert
caches. The envelope is a finite limit on this process's memory less a 512 MiB
reserve: on Linux the tightest cgroup v2 `memory.max`; on Windows a memory limit
of the process's job, when the job sets one, against commit; and on macOS and
Windows `host.budget_mib` against the process's host memory (macOS phys_footprint;
Windows PrivateUsage less the video memory the process holds on discrete GPUs,
which WDDM charges to commit without taking host memory, so the framework's job
limit is the memory budget plus the discrete GPUs' dedicated memory). With `host.budget_mib = 0` and no job limit, the limit is
the machine's physical memory, the budget the framework passes by default. The
system term is the memory available now less the floor, which is at least
`host.headroom_mib` and the reserve: Linux MemAvailable, Windows the smaller of available physical
memory and the commit still available (including what the paging files may grow
by, less the video memory the process may still allocate on the discrete GPUs it
uses, which WDDM will charge to commit; a job limit counts that memory as used
too), macOS what a new allocation takes before the kernel
compresses anything, by its own live thresholds: the free pages above its free
target, the file-backed pages above its file cache minimum
(`vm.vm_page_filecache_min`), and the purgeable pages. Reusable pages are not
counted: they stay resident while the kernel compresses other memory. So a slot
the RAM cache gives back is freed at once on every OS (macOS: each slot is its
own mapping, replaced by a fresh one), except while a GPU actively maps the
cache for decode: a mapped slot given back mid-token is removed from use
immediately and its pages are discarded once the mapping is replaced at the next
token or dropped before a prompt. The RAM
expert cache admits only under a readable envelope. On a GPU that shares the
host's memory (unified memory, such as GB10), the Linux envelope counts any
portion of the CUDA expert tier's and homed layers' storage not already offset
by this process's own leaf `memory.stat` unattributed `kernel` pages as used
beside `memory.current`, so the GPU caches and the RAM cache share one envelope
without double-counting on kernels and drivers that charge GPU allocations to
the cgroup, and the tier also stays within MemAvailable less the floor. Every
other allocation, such as a compute or work buffer, a scratch
buffer or a server checkpoint, is one the run needs. When it does not fit both
terms it first takes room back from the expert caches: on unified memory from
the GPU tier, whose blocks also answer any CUDA allocation that would fail while
no layer holds them, then from the RAM cache's coldest slots. Then it goes
ahead unless it would exceed one of the limits above itself. The reserve, the
floor and the memory available now only decide how much the caches hold, so a
machine short of memory runs with smaller caches instead of failing.

## File and CLI contract

```text
inferssd-settings 1
cpu.io_cpus = "3"  # source=derived; input=measured CPU placement
cpu.decode_participants = 2
expert.source = ["/path/to/index # 1.tsv", "/path/to/other.tsv"]
place.costs = "cpu_fixed_us=204,link_gbps=12.3"
vram.budget = auto
```

Integers are unsigned decimal literals, not quoted strings. Source lists are
JSON arrays of nonempty UTF-8 strings; `#` inside a quoted path is preserved.
CPU lists accept ordered comma-separated IDs and inclusive ranges. Cost tables
accept the twelve schema-listed `name=value` terms separated by commas or
whitespace; values must be finite, nonnegative and at most 1e6, with positive
`link_gbps`. Omitted cost terms retain the executor priors until measured.

The precedence is command line > file > registry defaults. A launch
fills keys still at their registry default with choices for the machine (see
[machine profile](machine-profile.md#launches)) before it writes the native
file. A file must have
exactly the v1 header. Duplicate file keys, unknown keys, wrong types, bad ranges
and dependency errors fail with key/source context; later CLI occurrences win.
Older files may contain `prefill.cpu_max_tokens`. The file reader warns and skips
this retired prefill limit. Remove it when updating the file.
Trailing file comments are retained exactly after the `#` byte. CLI overrides
receive `origin=cli`; file and default values retain their own location/receipt.
Each context owns a copy of the immutable snapshot; no mutable global or ambient
environment is consulted during parsing.

The C++ `ssd::settings` API returns `[[nodiscard]] result<T>` and status/error
values. No parser, loader or telemetry error is thrown across its public boundary.
Typed accessors return const pointers, including null for an absent/wrong kind,
and never perform an unchecked `std::get`. `load` reads a file; `parse` accepts
explicit content, source name, overrides and platform. `schema_json`, `help`,
`cli_option` and `cli_override` use the same registry. The startup retired-prefix
guard accepts an explicit list of environment names and rejects the declared old
prefixes plus `TASK[0-9]+_`; it accepts `TASKRC` and `TASKDATA`.

`inferssd serve` and `cli` take a file with `--settings settings.ssd` and single
values with `--set key=value`:

```sh
inferssd serve -hf REPO --settings settings.ssd --set prefetch.depth=4
```

The launch checks both before it starts the server, and an invalid file or value
stops it with the key and its source. The table above lists every setting; the
machine-readable schema is `framework/src/inferssd/configuration/schema.json`.
Settings are never translated to environment variables. The launch
passes the settings file to the server with `--ssd-settings`, and each setting
with a command-line origin as the matching `--ssd-*` option. CPU thread counts and
placement are server threadpool arguments, not settings; the launch chooses them
for the machine (see the [framework guide](../../framework/README.md)).
