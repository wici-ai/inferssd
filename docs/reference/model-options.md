# Models in a file listing

[Back to documentation](../README.md)

A desktop app that lets a person add a model, from a folder on their computer or from a Hugging Face
repository, needs to know which files make up a model: which GGUFs are main weights, how shards group into one
set, which quantizations there are, which vision projector goes with each, and which files are draft or
multi-token-prediction heads a person may download with them. The engine already decides this
when it downloads with `-hf`, so it answers the question for a host too, from a list of file names, and the host
keeps no copy of the rules.

## The query

```
inferssd model-options LISTING
```

`LISTING` is a JSON file, or `-` for standard input, that names the files of one folder or one repository
revision, relative to it, with `/` between directories:

```json
{"files": ["README.md", "mmproj-Model-F16.gguf", "mtp-Model-Q4_0.gguf", "Model-Q8_0.gguf",
           "Q4_0/Model-Q4_0-00001-of-00002.gguf", "Q4_0/Model-Q4_0-00002-of-00002.gguf"]}
```

The command prints one line of JSON and exits 0:

```json
{"options":[{"quant":"Q8_0","model":["Model-Q8_0.gguf"],"projector":["mmproj-Model-F16.gguf"]},
            {"quant":"Q4_0","model":["Q4_0/Model-Q4_0-00001-of-00002.gguf","Q4_0/Model-Q4_0-00002-of-00002.gguf"],"projector":["mmproj-Model-F16.gguf"]}],
 "drafts":[{"files":["mtp-Model-Q4_0.gguf"]}]}
```

It reads no file and makes no network request: a host lists a folder or a repository itself and gives the names.
Sizes and checksums are the host's to read as well. On a malformed listing it prints `inferssd: <reason>` to
standard error and exits 2. An `inferssd` from before this command exits 2 with argparse's
`invalid choice: 'model-options'`, which a host can take to mean the engine needs an update.

The command passes the listing to the server's `inferssd-server --ssd-hub-options`, which reads the same JSON
from standard input and writes the same answer. Like the other queries the server answers from its own facts
(`--ssd-hub-plan`, `--ssd-model-facts`), it is answered before any compute backend loads.

## Options

There is one option for each complete set of main weights: one GGUF, or every shard of one split
(`<name>-00001-of-0000N.gguf` up to `N`), in the order the listing gives their first files.

| Field | Meaning |
| --- | --- |
| `quant` | The tag that selects exactly this set: given back as `quant` with `"require_unique": true` to `--ssd-hub-plan`, or after the repository in `-hf REPO:TAG`, it picks these files and no others. It is the part of the name the options do not share (`UD-Q4_K_XL` from `Model-UD-Q4_K_XL` beside `Model-Q8_0`), or for a single option the quantization at the end of its name, taken further left a part at a time while that part alone would also match another set. A tag always has the form `-hf REPO:TAG` takes: a letter or digit, then letters, digits, `_`, `.` and `-`. Empty when no part of the name in that form tells the set apart, as for two files of the same name in different directories or a name such as `Model-Q4_K_M+LoRA`: select such a set by its first file (`-hff`, or `filename` to `--ssd-hub-plan`). |
| `model` | The set's files, the first shard first. The first one is what `-m` takes. |
| `projector` | The vision projector the server's `-hf` download pairs with this set when it picks one itself, the same choice: among compatible projectors in the model's directory, a directory above it, or a `vision/` child directory of those directories (matching the model's family tokens, naming the model's base family after a modality prefix, or generic repo-scoped `mmproj` / `mmproj-model` files; named projectors for a different model family or variant are rejected), preferring exact family matches, then family-prefix matches, then prefixed base-model matches, then generic projectors, then the deepest directory, then the closest bit width. Empty when there is none, or when that projector is a split with a shard missing, which an `-hf` download refuses; the other options and the drafts are listed as usual. The `inferssd serve` and `cli` launchers download no projector (they plan with `auto_projector` off). |

A file is no option when its name gives it another role, as `-hf` decides it: a projector (`mmproj` in the
name, or a file under `vision/` ending in a `vision` token before its quantization), a draft or multi-token-prediction head (`mtp-`, `draft-`, `dspark`, `dflash`, `dflash2`, `eagle3`,
`lilicorr`, a `gemma-4-…-assistant-` file), an attachment (`engram-`, `ple-`, `lora-`, files under `tts/` ending in `tts`/`projector`, or files under `audio/` ending in `audio`/`whisper`/`projector` before their quantization), a vocoder (`vocoder-`, `wavtokenizer-`, or files under `token2wav/` / `token2wav-gguf/`) or an
importance matrix (`imatrix`). Neither is a split with a shard missing, nor a file that does not end in `.gguf`.

Attachments are left out of the options on purpose: the engine loads an Engram or per-layer embedding table only
when the launch names it with `--shard`/`--ple`, never by finding it beside the model, so a host that adds a
model from its options gets the model the engine would load from `-m` alone.

## Drafts

`drafts` lists every complete set of draft-role files in the listing, one GGUF or every shard of one split, in
the order the listing gives their first files, each as `{"files": [...]}` with the first shard first. A file has
the draft role by the same name rules as above (`mtp-`, `draft-`, `dspark`, `dflash`, `dflash2`, `eagle3`,
`lilicorr`, a `gemma-4-…-assistant-` file), the role the downloader selects from a `--spec-draft-hf` repository.

The list belongs to the listing, not to an option: the query does not say which draft goes with which
quantization, nor whether one will make decoding faster. A host that downloads drafts keeps each at its path in
the listing, beside the model's own files, and the launch decides which of the drafts it finds it uses.

A listing with no main weights gives `"options":[]`, and one with no draft-role files `"drafts":[]`.
