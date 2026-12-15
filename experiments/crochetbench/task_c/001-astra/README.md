# CrochetBench Task C pilot

How well can GPT-6.3 Astra infer a crochet pattern from a single photo, and what shape does its hand translation produce in CrochetSim?

Ten hand-selected test images favor round constructions, baskets and toys. The zero-based indices in [run.py](run.py) refer to [CrochetBench's pinned test split](https://github.com/Peiyu-Georgia-Li/crochetBench/tree/8187e0872c516a86cbdbf51db07e9c8d4402d481/split_dataset). The sample cannot estimate performance on the full 877 projects.

## Replay the original translations offline

From the repository root with CrochetSim installed in the active environment, run the following commands. A clean checkout generates a two-view gallery using just the committed DSL. The gallery adds photos, responses and scores when present locally. The workbench command opens one example with the optional GUI.

```sh
pilot=experiments/crochetbench/task_c/001-astra
python "$pilot/render.py"
open "$pilot/local/index.html"  # macOS, or open the HTML file in a browser
crochetsim workbench "$pilot/patterns/730.crochet"
```

[The frozen record](baseline.json) identifies the original simulator revision and gives per-item SHA-256 digests, scores, stitch counts, convergence, intersecting triangle pair counts and maximum residual force in newtons. Rendering writes only to `local/`. Compare new results with the snapshot, allowing for numerical variation across platforms.

## Generate new responses

Use a separate working copy to preserve the original local files. These commands fetch the dataset and photos and use subscription quota for missing responses. They require a recent Codex CLI with ChatGPT sign-in, curl and uv. A new generation will still display the pilot's hand translations, with mismatch warnings. To evaluate new translations, create a separate run.

```sh
pilot=experiments/crochetbench/task_c/001-astra
codex login status
python "$pilot/run.py"
uv run --no-project "$pilot/score.py"
python "$pilot/render.py"
```

Generation requires access to GPT-6.3 Astra through ChatGPT. The runner checks login status, forces ChatGPT login, removes API-key environment variables and ignores user configuration. It uses three concurrent ephemeral read-only Codex CLI sessions at most, with shell disabled and a fresh temporary directory per image. No local wrapper or Pi installation is needed. Existing pattern files are skipped. Move the local directory aside before a fresh run.

The adapter reads the system prompt as a literal from the pinned [GPT-4o script](https://github.com/Peiyu-Georgia-Li/crochetBench/blob/8187e0872c516a86cbdbf51db07e9c8d4402d481/benchmark_task/task_c_gpt4o.py). Each request supplies its user prompt and one RGB JPEG. Titles, references and existing generations are withheld. Codex CLI 0.169.0-alpha.11.1 used medium reasoning and its own output limit in place of the upstream 1,024-token cap. CLI framing and possible image resizing also differ.

## Reading the results

The original run averaged sentence BLEU 0.0596, ROUGE-1/2/L F1 0.489/0.200/0.280 and chrF 36.27. These follow [the upstream evaluation](https://github.com/Peiyu-Georgia-Li/crochetBench/blob/8187e0872c516a86cbdbf51db07e9c8d4402d481/benchmark_task/eval_task_c.py) for these five metrics. BLEU and ROUGE use 0–1, chrF uses 0–100. Text overlap alone cannot establish stitch correctness. Scoring is optional.

Each [translation](patterns) was written manually from the corresponding model output. The opening comment records substitutions. New generations can differ. The gallery checks [input and response hashes](baseline.json) and flags mismatches. Translate new responses and adapt display colors in the new run before drawing conclusions.

All ten compiled. Five met solver tolerances (98, 121, 239, 695, 730). Only 98 and 730 also had zero detected triangle intersections. Even 98 curled instead of forming a flat disk after replacing double crochet with single crochet. The pot cover (730) retained the major color bands and flared profile. The penguin (474) illustrates uncertain accessory placement. Contacts include sewn edges. These results measure the whole translation and simulation pipeline.

Rendering uses default material, seed 0 and no pressure. Separate pumpkin origins prevent overlap. Display colors are assigned from the generated instructions outside the DSL. The workbench uses its own default colors and placement. Compare shape, not absolute size. The solver has no physical stuffing or collision response.

Downloaded data, photos, responses, scores, and gallery stay under ignored `local/`. CrochetBench credits Yarnspirations and specifies [CC BY-NC 4.0 for its dataset](https://github.com/Peiyu-Georgia-Li/crochetBench#license). Review those terms before redistributing data.
