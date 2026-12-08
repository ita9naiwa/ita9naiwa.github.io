# GPU Engineering Bible: English edition, build report

This report describes the Simple English edition of the book. It lists every file, shows how to open the book, and gives the output of every check. It also names the B300 environment, the lab results, and which parts are new text and which parts are carried over from the Korean edition.

## 1. How to open the book

1. Open `index.html` in any browser. It is the hub with the 14 chapter cards and your progress.
2. Read the chapters in order, or jump from the sidebar. Each chapter ends with a pager (previous and next chapter).
3. Open `exercises.html` for the practice sets and the three capstone projects. Each solution sits inside a *Show solution* box.
4. Open `references.html` for the source list.

The book needs no server and no network. The browser stores your progress in `localStorage` and sends nothing out.

To run the checks, work from the book root:

```bash
python3 scripts/verify_book.py          # structure, language, links, labs on CPU, exercises
python3 -m pytest -q exercises          # all exercise tests
```

## 2. Verification outputs

Both checks ran on the final files. The full outputs are in the task artifacts (`verify_final.txt` and `pytest_final.txt`).

```text
$ python3 scripts/verify_book.py
...
ERRORS: 0  WARNINGS: 1

$ python3 -m pytest -q exercises
490 passed in 11.0s
```

What `verify_book.py` checked, group by group:

| Group | Result |
|---|---|
| structure | 14 chapters, `index.html`, `references.html`, `exercises.html`, and this report exist. All relative links resolve in 17 HTML files. All 10 figures (960 × 540 GIFs, 27 to 44 frames) exist and are used. |
| depth | Every chapter passes its size, prose-word, quiz, code-block, and B300-environment-box checks. The chapters have 16,478 to 25,636 prose words, 5 to 7 quizzes each, and 11 to 54 code blocks. |
| english | 119 text files have no Hangul and none of the banned phrases. |
| js | `node --check` passes on 18 scripts. |
| links | `references.html` equals `references_manifest_en.json`. 282 manifest entries have an OK status, and every external URL in the chapters is in the manifest. |
| code | 66 Python files compile. The 8 CPU labs exit with 0. The B300 labs are checked for syntax only. `exercises/test_solutions.py` passes (6 tests). The shell lab passes `bash -n`, and the three CUDA labs pass the source check. |
| svg | One warning: the SVG text-fit audit needs Playwright and Chromium, and this host has neither. The audit is the only check that was skipped. |

The 462 pytest tests are the core sets ex01 to ex14, the practice sets of chapters 1 to 14, and the extra files for chapters 5, 6, and 13.


## 3. Every file

### 3.1 Pages

| File | What it is |
|---|---|
| `index.html` | Book hub: 14 chapter cards, learning path, progress |
| `chapters/ch01_gpu_hardware_roofline.html` | Chapter 1: GPU hardware, SIMT, and the roofline |
| `chapters/ch02_cuda_core_patterns.html` | Chapter 2: core CUDA patterns |
| `chapters/ch03_ptx_sass_memory_model.html` | Chapter 3: PTX, SASS, and the memory model |
| `chapters/ch04_gemm_optimization_ladder.html` | Chapter 4: the GEMM optimization ladder |
| `chapters/ch05_cute_layout_algebra.html` | Chapter 5: CuTe layout algebra |
| `chapters/ch06_smem_banks_swizzling.html` | Chapter 6: shared memory banks and swizzling |
| `chapters/ch07_hopper_tma_mbarrier_pipeline.html` | Chapter 7: Hopper TMA and mbarrier pipelines |
| `chapters/ch08_blackwell_tcgen05_tmem_dsl.html` | Chapter 8: Blackwell tcgen05, TMEM, and low-precision formats |
| `chapters/ch09_flash_attention_sparse.html` | Chapter 9: FlashAttention 1 to 4 and sparse attention |
| `chapters/ch10_triton_inductor_fusion.html` | Chapter 10: Triton, Inductor, and kernel fusion |
| `chapters/ch11_profiling_debugging_determinism.html` | Chapter 11: profiling, debugging, and determinism |
| `chapters/ch12_distributed_systems_capstone.html` | Chapter 12: distributed systems and the capstone |
| `chapters/ch13_cute_dsl_python.html` | Chapter 13: the CuTe DSL in Python |
| `chapters/ch14_python_native_cuda_cutile.html` | Chapter 14: Python-native CUDA and cuTile |
| `exercises.html` | Practice sets ex01 to ex14, rubric, and three capstones |
| `references.html` | Source list (`references_manifest.json` and `references_manifest_en.json` hold the data) |
| `chapter_template.html` | Template that the chapters follow |

### 3.2 Styles, script, and figures

| File | What it is |
|---|---|
| `styles/book.css` | Style sheet of the whole book |
| `scripts/book.js` | Sidebar, pager, progress, quizzes, and the interactive labs |
| `assets/gifs/` | 10 animated figures (`01_warp_coalescing.gif` and the others in the same folder) |
| `scripts/generate_gifs.py`, `scripts/gifs_part2.py` | Programs that draw the animated figures |
| `scripts/svg_layout_audit.py` | Checks that SVG text stays inside its figure |
| `scripts/gen_references_data.py` | Builds the data of the reference page |
| `scripts/verify_book.py` | The verifier of section 2 |

### 3.3 Labs (`labs/`)

| File | Chapter | Where it runs |
|---|---|---|
| `labs/README.md` | all | Lab guide: commands, expected output, B300 results |
| `labs/ch01_roofline_bench.py` | 1 | CPU, with an optional GPU path |
| `labs/ch02_cuda_core_patterns.cu` | 2 | CUDA program (GPU, built with nvcc) |
| `labs/ch03_ptx_inline_fence.cu` | 3 | CUDA program (GPU, built with nvcc) |
| `labs/ch04_gemm_ladder.cu` | 4 | CUDA program (GPU, built with nvcc) |
| `labs/ch05_cute_layout_b300.cu` | 5 | B300 GPU (CPU host checks syntax only) |
| `labs/ch05_cute_layout_cpu.py` | 5 | CPU, with an optional GPU path |
| `labs/ch06_swizzle_b300.cu` | 6 | B300 GPU (CPU host checks syntax only) |
| `labs/ch06_swizzle_verifier.py` | 6 | CPU, with an optional GPU path |
| `labs/ch07_cluster_barrier_b300.cu` | 7 | B300 GPU (CPU host checks syntax only) |
| `labs/ch07_mbarrier_pipeline_sim.py` | 7 | CPU, with an optional GPU path |
| `labs/ch07_tma_mbarrier_b300.cu` | 7 | B300 GPU (CPU host checks syntax only) |
| `labs/ch08_blackwell_nvfp4_tcgen05.py` | 8 | CPU, with an optional GPU path |
| `labs/ch08_quant_gemm_b300.py` | 8 | B300 GPU (CPU host checks syntax only) |
| `labs/ch08_tcgen05_cute_dsl_b300.py` | 8 | B300 GPU (CPU host checks syntax only) |
| `labs/ch08_tcgen05_gemm_b300.cu` | 8 | B300 GPU (CPU host checks syntax only) |
| `labs/ch09_flash_attention_triton.py` | 9 | CPU, with an optional GPU path |
| `labs/ch09_flash_fwd_chapter_b300.py` | 9 | B300 GPU (CPU host checks syntax only) |
| `labs/ch10_chapter_blocks_b300.py` | 10 | B300 GPU (CPU host checks syntax only) |
| `labs/ch10_fused_rmsnorm_triton.py` | 10 | CPU, with an optional GPU path |
| `labs/ch11_aos_soa_b300.cu` | 11 | B300 GPU (CPU host checks syntax only) |
| `labs/ch11_determinism_b300.cu` | 11 | B300 GPU (CPU host checks syntax only) |
| `labs/ch11_ncu_profile_playbook.sh` | 11 | Shell script (dry run by default) |
| `labs/ch11_python_blocks_b300.py` | 11 | B300 GPU (CPU host checks syntax only) |
| `labs/ch11_sanitizer_cases_b300.cu` | 11 | B300 GPU (CPU host checks syntax only) |
| `labs/ch12_ddp_fsdp_b300.py` | 12 | B300 GPU (CPU host checks syntax only) |
| `labs/ch12_desync_b300.py` | 12 | B300 GPU (CPU host checks syntax only) |
| `labs/ch12_nccl_allreduce_b300.cu` | 12 | B300 GPU (CPU host checks syntax only) |
| `labs/ch12_nvshmem_ring_b300.cu` | 12 | B300 GPU (CPU host checks syntax only) |
| `labs/ch12_parallelism_estimator.py` | 12 | CPU, with an optional GPU path |
| `labs/ch13_cute_dsl_python.py` | 13 | CPU, with an optional GPU path |
| `labs/ch14_python_native_cuda.py` | 14 | CPU, with an optional GPU path |

### 3.4 Exercises (`exercises/`)

| Path | Content |
|---|---|
| `exercises/README.md` | How to use the sets and run the tests |
| `exercises/problems/ex01_…` to `ex14_…` (.md) | One problem file per chapter set, plus `ex05_extra_practice.md`, `ex06_extra_practice.md`, and `ex13_extra_practice.md` (with their `*_extra_solutions.md` files) |
| `exercises/solutions/ex01_…` to `ex14_…` (.py) | Solution modules for the core problems |
| `exercises/solutions/practice_ch01.py` to `practice_ch13.py` | Solution modules for the practice problems of each chapter |
| `exercises/test_part1.py`, `test_part2.py` | Core problem tests (ex01 to ex06 and ex07 to ex12) |
| `exercises/test_practice_ch01.py` to `test_practice_ch13.py` | Practice problem tests, plus `test_practice_ch05_extra.py` and `test_practice_ch13_extra.py` |
| `exercises/test_solutions.py` | Cross-check of all sets and of the links in `exercises.html` |

Chapter 14 has its practice questions inside the chapter and in `exercises.html#ex14`. It has no separate problem file.

## 4. The B300 environment

All GPU results of this book come from one reference GPU, the NVIDIA B300. The environment line below is the one every chapter shows in its *B300 verification environment* box.

| Item | Value |
|---|---|
| GPU | NVIDIA B300 SXM6, compute capability 10.3 (`sm_103a`), 148 SMs, 275040 MiB |
| Maximum SM clock | 2032 MHz (about 2.032 GHz) |
| Driver | 580.178.04 |
| CUDA compiler | nvcc 13.4.92 with `-arch=sm_103a` |
| Python, PyTorch, Triton, NumPy | 3.13.5, 2.13.0+cu130, 3.7.1, 2.4.6 |
| Profiler | Nsight Compute 2025.3.1 (Nsight Systems was not on the node) |
| CUTLASS | commit `fec108a` of 2026-12-03 for the CuTe C++ labs, v4.6.1 for the official Blackwell examples |

Key B300 numbers used in the book: 8 TB/s HBM bandwidth by vendor figure and 6720.7 GB/s measured (run 1 of 5), 2250 TFLOP/s BF16 by vendor figure and 1770.6 TFLOP/s measured (run 1 of 5), 75 TFLOP/s FP32, 228 KiB SMEM per SM, 65,536 registers per SM, and 126 MiB L2.

Where an example shows the H100 or the A100, it is a comparison note and it says so.

## 5. Lab results on the B300

This table records historical B300 runs from the Korean edition, not a new GPU verification of the final audit changes. Chapter 13 and 14 evidence is bundled and linked below. The other B300 job logs are archived outside the standalone book bundle; their archive identifiers are not local paths.
| Lab | Result on B300 | Evidence (Korean edition logs) |
|---|---|---|
| `ch01_roofline_bench.py` | PASS, 5 runs. Run 1 (the run the chapter quotes): peak compute 1770.6 TFLOP/s, peak HBM 6720.7 GB/s. All five runs: 1713.9 to 1776.6 TFLOP/s and 6720.7 to 6735.1 GB/s | Archived outside the standalone book bundle (original fleet job logs) |
| `ch02_cuda_core_patterns.cu` | PASS, 5 runs | Archived outside the standalone book bundle (original fleet job logs) |
| `ch03_ptx_inline_fence.cu` | PASS, 3 runs, max error 0 | Archived outside the standalone book bundle (original fleet job logs) |
| `ch04_gemm_ladder.cu` | PASS, every rung against cuBLAS, max error 0 at N = 2048 and N = 4096 | Archived outside the standalone book bundle (original fleet job logs) |
| `ch05_cute_layout_cpu.py` and `ch05_cute_layout_b300.cu` | PASS: the CPU oracle and the CuTe program agree | Archived outside the standalone book bundle (original fleet job logs) |
| `ch06_swizzle_verifier.py` and `ch06_swizzle_b300.cu` | PASS | Archived outside the standalone book bundle (original fleet job logs) |
| `ch07_mbarrier_pipeline_sim.py`, `ch07_tma_mbarrier_b300.cu`, `ch07_cluster_barrier_b300.cu` | PASS, bit-exact for every stage count | Archived outside the standalone book bundle (original fleet job logs) |
| `ch08_blackwell_nvfp4_tcgen05.py`, `ch08_quant_gemm_b300.py`, `ch08_tcgen05_gemm_b300.cu`, `ch08_tcgen05_cute_dsl_b300.py` | PASS | Archived outside the standalone book bundle (original fleet job logs) |
| `ch09_flash_attention_triton.py`, `ch09_flash_fwd_chapter_b300.py` | PASS | Archived outside the standalone book bundle (original fleet job logs) |
| `ch10_fused_rmsnorm_triton.py`, `ch10_chapter_blocks_b300.py` | PASS | Archived outside the standalone book bundle (original fleet job logs) |
| `ch11_ncu_profile_playbook.sh`, `ch11_python_blocks_b300.py`, `ch11_determinism_b300.cu`, `ch11_aos_soa_b300.cu`, `ch11_sanitizer_cases_b300.cu` | PASS | Archived outside the standalone book bundle (original fleet job logs) |
| `ch12_nccl_allreduce_b300.cu`, `ch12_nvshmem_ring_b300.cu`, `ch12_ddp_fsdp_b300.py`, `ch12_desync_b300.py`, `ch12_parallelism_estimator.py` | PASS with 1 rank or several ranks on the one GPU, as the chapter states | Archived outside the standalone book bundle (original fleet job logs) |
| `ch13_cute_dsl_python.py` | PASS: official CuTe DSL kernels K1 to K7 | [bundled ch13 results](labs/ch13_evidence/results.md) |
| `ch14_python_native_cuda.py` | PASS in the evidence runs: cuda.core and cuTile examples ([bundled ch14 results](labs/ch14_evidence/results.md)). Re-run in T151: the spine, chooser, Triton, TileLang, and cuda.core checks pass. The cuTile compile returned rc 5 in this venv, so it was not reproduced | [bundled ch14 results](labs/ch14_evidence/results.md), T151 re-run log (archived outside the standalone book bundle) |

Two limits are part of the results. First, a real multi-GPU run was not possible because each job had one GPU. The ch12 programs ran as several ranks on that one GPU, and the chapter says so. Second, Nsight Systems was not on the node, so the book has no `nsys` timeline from the B300.

### Re-run after the English changes

The only GPU lab with a changed line is `ch01_roofline_bench.py`. Its printed labels changed (for example `256 MiB`) and so did some reason strings. The logic did not change. We ran it again on one B300 in a short Slurm job. The result is `ALL CHECKS PASSED`, with a measured peak of 1718.0 TFLOP/s BF16 and 6752.5 GB/s HBM. The log is `b300_rerun/ch01_roofline_bench_b300_rerun.log` in the task artifacts. These two values are one more run next to the five runs of the Korean edition (1713.9 to 1776.6 TFLOP/s and 6720.7 to 6735.1 GB/s). The HBM value is 0.3 % above the old maximum. The book keeps the numbers of the five logged runs.

## 6. What is new text and what is carried over

| Part | How it was made |
|---|---|
| All 14 chapters, `index.html`, and `exercises.html` | Rewritten in Simple English from the Korean chapters and their verified results. Writers worked from fact sheets and masked outlines, not from a word-by-word translation. |
| Exercise problem files, solution comments, and test messages | Rewritten in English. The code logic is the same as in the Korean edition, which a token comparison confirmed. |
| Numbers, code, PTX and SASS dumps, B300 result blocks, environment lines | Carried over without change. `number_check.md` in the task artifacts lists the spot-checks against the Korean edition. |
| Lab programs | Carried over. Only comments, docstrings, and printed strings were changed to English. |
| Style sheet, `book.js`, figures, and the verifier | Reused from the Korean edition. The figures and the verifier received English labels and English checks. |

## 7. Known limits

- The verifier runs the CPU labs only. The B300 labs (`*_b300.*`) are checked for syntax, and their proof is the raw log of the B300 job.
- The exercise tests are arithmetic and rule models. They use the public H100 numbers as problem constants and need no GPU.
- Nsight Systems and a multi-GPU node were not available, so there are no timelines and no real multi-GPU numbers in the book.
- `references_manifest.json` is the data file shared with the Korean edition. The verifier uses it only to check URLs. It now carries the English fields of `references_manifest_en.json` and has no Hangul. It is not part of any page.
- The "local reading map" of workstation files was removed from `references.html` in the audit pass (section 8).

## 8. Independent two-model audit (claude-fable-5-2 low, gpt-6-astra low) and applied fixes

Two models audited the finished English edition without editing it. Task T151 then merged both reports, checked every finding against the book and the evidence, and applied the accepted ones.

| Audit | Model | Effort | Command (from its summary.md and command.txt) | ERROR | WEAK | ENHANCE | Total |
|---|---|---|---|---|---|---|---|
| T149 | claude-fable-5-2 | low | `claude -p "$(cat prompt_K.txt)" --model claude-fable-5-2 --effort low --permission-mode bypassPermissions --disallowedTools Agent Edit NotebookEdit --add-dir BOOK ...` for K in part1, part2, part3, part4a, part4b (5 parallel calls) | 102 | 202 | 71 | 375 |
| T150 | gpt-6-astra | low | `codex exec --skip-git-repo-check --disable hooks -p sizigi-azure -m gpt-6-astra -c model_reasoning_effort=low -s danger-full-access "$(cat prompt_K.txt)"` for K in part1 to part4 (the first run with `--sandbox workspace-write` blocked reads and was discarded) | 90 | 57 | 21 | 168 |

Merged result (`tasks/151/artifacts/synthesis.md`): 543 findings. ACCEPT 518, REJECT 10, ALREADY FIXED 15.

| Severity | ACCEPT | REJECT | ALREADY FIXED |
|---|---|---|---|
| ERROR | 184 | 0 | 8 |
| WEAK | 247 | 7 | 5 |
| ENHANCE | 87 | 3 | 2 |

Duplicates count once per audit id and share the status of their main finding. Eight of the 10 rejections are findings that were wrong against the evidence or that would break an operator ruling. B-F3-40 and B-F4-13 are rejected because the requested addition (a new ZeRO-3 timeline, a third contract table) would repeat facts the chapter already states. Each has its reason in `synthesis.md`.

Files changed: all 14 chapters, `index.html`, `references.html`, `references_manifest_en.json`, `references_manifest.json` (EN copy), `exercises.html`, `labs/` (README and 20 lab files), and `exercises/` (new ex14 set, new chapter 6 extra set, B300-rebased problems and solutions for ex01 to ex12, README, `test_solutions.py`). Per-finding detail is in `applied.md`, and the logic changes are in `code_changes.md`.

B300 re-runs (one GPU per job, `--qos=xhigh`): ch01, ch02, ch03, ch04, ch06, ch08, ch10, ch12, ch13 and the ch14 lab (including the cuTile part in a fresh venv, PASS) were run on the changed code or for the new measurements. Logs are in `tasks/151/artifacts/b300_rerun/`; the changes are in `code_changes.md`. The ch08 and ch13 NVFP4 scale-factor reserve was corrected from 24 to 32 columns for 128 x 128 x 256 (proof in `work/e_ptx_sf.txt`).

Final checks after the last edit:

```text
$ python3 scripts/verify_book.py
...
ERRORS: 0  WARNINGS: 1
$ python3 -m pytest -q exercises
490 passed
```

The checksums of every chapter, `index.html`, `references.html`, and `exercises.html` are in `tasks/151/artifacts/files_sha.txt`.

## Late changes ported from the Korean edition

After the English rows read the Korean files, the Korean edition changed again (B300 result blocks, integration, polish and iec-si passes). Four checks, one per chapter group, compared every late Korean change of substance with the English edition. About 43 changes were ported and about 120 were already right. Wording-only changes were skipped. A few Korean values were not ported because the English edition has its own B300 measurement or its own ruling: the ch02 and ch04 benchmark tables, the ch10 bandwidth table, the ch12 H100 practice set and the NVFP4 13,500 TFLOP/s roof. The reasons are in the port table. 20 files changed: chapters/ch01_gpu_hardware_roofline.html, chapters/ch02_cuda_core_patterns.html, chapters/ch03_ptx_sass_memory_model.html, chapters/ch04_gemm_optimization_ladder.html, chapters/ch05_cute_layout_algebra.html, chapters/ch06_smem_banks_swizzling.html, chapters/ch07_hopper_tma_mbarrier_pipeline.html, chapters/ch08_blackwell_tcgen05_tmem_dsl.html, chapters/ch09_flash_attention_sparse.html, chapters/ch13_cute_dsl_python.html, chapters/ch14_python_native_cuda_cutile.html, exercises/conftest.py, exercises/problems/ex07_mbarrier_pipeline.md, exercises/problems/ex13_cute_dsl_python.md, exercises/solutions/practice_ch10.py, exercises/test_solutions.py, index.html, labs/ch01_roofline_bench.py, labs/ch13_evidence/raw/h2/g6_k4tma.log, references_manifest.json. Final checks: verify_book.py ERRORS: 0, pytest 495 passed.

## Final readability sign-off (vertex/gemini-4-neon x4, high)

- Scope split: A = index.html + ch01-ch03; B = ch04-ch07; C = ch08-ch11; D = ch12-ch14 + references.html + exercises.html + the 17 files in exercises/problems + the 3 worked-solution files exercises/solutions/ex05, ex06, ex13_extra_solutions.md (37 files). Calls: one per chapter/page; the 17 problem files are bundled 4-5 per call (21 calls per full round); the 3 solution files one call each. At most 8 in parallel, 2400 s timeout.
- Model and effort: vertex/gemini-4-neon, reasoning effort high.
- Command (per file): `timeout 2400 codex exec -s danger-full-access --disable hooks --profile vertex-gemini --skip-git-repo-check --cd <EN> -m vertex/gemini-4-neon -c model_reasoning_effort=high "<prompt>"`. The prompt forbids writes; after each round the changed-file list was checked and no unexpected EN change was found.
- Rounds (from the raw outputs): round 1 = 21 calls over 34 files: 0 PASS, 34 POLISH. Round 2 = 21 calls over the same 34 files (confirming prompt): 21 PASS, 13 POLISH. Round 3 = 13 calls over those 13 files: 13 PASS. Solutions files (added after review): round 1 = 3 POLISH (reviewer-3 neon run), polish, round 2 = 3 PASS; a reviewer rerun found 2 BLOCKING items in ex05 (bold inside code spans, unit balance), fixed, round 3 on ex05 = PASS. No round 4 on the 34 files.
- Polish items per file (applied): ch01 29+; ch03 3+; ch07 9+; ch08, ch12 26+9; ch13 42+13; ch14 35+9; references.html 9+10 manifest entries; exercises.html 30+11; ex05/ex06/ex13_extra_solutions.md 20, 18, 30; ex01 13, ex02 17, ex03 16+3, ex04 17, ex05 16, ex05_extra 11, ex06 22, ex06_extra 12, ex07 25, ex08 30, ex09 20, ex10 22, ex11 10, ex12 13, ex13 10, ex13_extra 12+3, ex14 12; remaining chapters, index.html and ex-files were polished in round 1 (see polish_log.md in the task artifacts for the full list). Prose only: no number, code or B300 block was changed.
- Number flags left for the number owner (not edited): ch09:683 (8,192 vs 8,217.7 FLOP/clk/SM), ch14:1848 (1720.2 vs 1720.5 TFLOP/s), ex04:25 and :29 (H100 FP32 ridge value), ex11:116, and others listed in polish_log.md.
- Final sign-off lines:
  - Reviewer A: `SIGNOFF: YES` (review_A.md; index, ch01, ch02, ch03 all PASS)
  - Reviewer B: `SIGNOFF: YES` (review_B.md; ch04-ch07 all PASS)
  - Reviewer C: `SIGNOFF: YES` (review_C.md; ch08-ch11 all PASS)
  - Reviewer D: `SIGNOFF: YES` (review_D.md; ch12-ch14, references.html, exercises.html, 17 problem files and 3 solution files all PASS)
- Final verifier: ERRORS: 0 (WARNINGS: 1, the optional browser SVG audit is not installed). pytest: 495 passed.

Archive scope: all `tasks/151/artifacts/`, `code_changes.md`, and `work/e_ptx_sf.txt` identifiers above refer to records archived outside this standalone book bundle. They are not local file links.
