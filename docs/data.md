# Dataset reference

MM-IssueLoc is published on the Hugging Face Hub: [`Jasaxion/MM-IssueLocBench`](https://huggingface.co/datasets/Jasaxion/MM-IssueLocBench).

## Configurations

| Config | Rows | Split | Description |
|---|---|---|---|
| `canonical` | 652 | `test` | All instances. File-level gold labels (`edit_files`). |
| `function_level` | 343 | `test` | Subset with `supports_function_level = True`. Function-level gold labels (`edit_functions`). |

Each row carries its issue screenshots as an embedded Hugging Face `Image` feature list (`images`), so no separate image download is needed. `load_dataset` materializes those images to a local cache and fills `Instance.images[*].local_path`.

## Per-instance fields

| Field | Type | Meaning |
|---|---|---|
| `instance_id` | str | Unique id (`<owner>__<repo>__<issue_id>`). |
| `annotation_by` | str | `"human"` or `"ai"`. |
| `repo_full_name` | str | Repository (`owner/repo`). |
| `repo_language` | str | GitHub-reported primary language. |
| `language` | str | Lower-cased primary language of the edited files. |
| `language_category` | str | Bucket (`frontend` / `backend` / `systems` / `data_science` / …). |
| `base_commit` | str | Gold PR base commit SHA (check out before evaluation). |
| `issue_title` | str | Issue title. |
| `issue_body` | str | Issue body (markdown). |
| `images` | list[Image] | Embedded screenshots. |
| `image_paths` | list[str] | Filename per image (`issue_<id>_<idx>.png`). |
| `image_alts` | list[str] | Alt text per image. |
| `image_sources` | list[str] | Where each image appeared (`body` / …). |
| `image_category` | str | One of 7 categories (below). |
| `relevance_score` | int | Image relevance (4 levels: harmful / neutral / helpful / vital). |
| `difficulty` | str | `easy` / `medium` / `hard`. |
| `diff` | str | Full unified diff (gold patch). |
| `diff_files` | list[str] | Files touched by the diff. |
| `diff_status` | str/dict | Per-file op summary (M / A / D). |
| `edit_files` | list[str] | **Gold** files to edit (file-level target). |
| `edit_functions` | list[str] | **Gold** functions to edit (function-level target). |
| `added_functions` | list[str] | Functions *added* by the patch (excluded from metrics). |
| `supports_function_level` | bool | Whether function-level evaluation applies. |
| `additions` / `deletions` | int | Diff line counts. |
| `changed_files` | int | Number of files in the diff. |
| `patch_count` | int | Number of patches. |
| `repo_stars` | int | Upstream star count. |
| `repo_license` | str | Upstream repository license. |

## Annotation dimensions

- **Image categories (7):** `ui_screenshot`, `behavior_demo`, `error_message`, `rendering_result`, `code_screenshot`, `log_output`, `data_visualization`.
- **Difficulty:** `easy` (`changed_files == 1`), `medium` (`2–3`), `hard` (`≥4`).
- **Languages:** 23, led by TypeScript, Python, JavaScript, C++, Java, Go, C#, Rust.

## The `Instance` object

`load_dataset` returns `mm_issueloc.Instance` objects. Beyond the raw fields it derives:

- `problem_statement` — `issue_title` + `issue_body` (the localization query);
- `added_files` — files created by the patch, parsed from the diff and excluded from file-level scoring;
- `images[*].local_path` — absolute path to the materialized screenshot;
- convenience properties: `has_images`, `has_functions`, `image_paths`, `relevance_score`, `image_category`, `difficulty`.

All other annotation fields are kept under `Instance.metadata` and can be used with the `--stratify` flag of `mm-issueloc-eval`.

## Repository snapshots

Localization systems that read source code need each repository checked out at its `base_commit`. Snapshots are **not** shipped (tens of GB); reconstruct them with `git archive` / `git worktree add` at the `base_commit` carried in each row. The evaluation toolkit itself only needs labels and images, not the snapshots.
