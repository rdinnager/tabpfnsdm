# release: drafts for releasing the paper's finetuned weights

`huggingface/` holds the DRAFT contents of the gated Hugging Face model repo for the all-datasets finetune (decided
2026-11-28: Hugging Face, gated, under the TabPFN-3 non-commercial licence). **Nothing here has been uploaded, and no
repo has been created.** Steps, each only on the author's go-ahead:

1. `Rscript release/huggingface/prepare_release.R <weights/all_datasets.pt> <out_dir>`: writes
   `tabpfn-v3-classifier-sdm-all-datasets.ckpt` (TabPFN format; "v3" must stay in the name) next to the card, the
   licences and the NOTICE, and prints the file's SHA-256.
2. Create the model repo `<owner>/TabPFN-3-SDM-all-datasets` (private first), turn on gating (manual approval or
   automatic) so the card's `extra_gated_*` fields apply, keep the inference widget off (`inference: false`), and
   create no Space (the TabPFN-3 licence, §3d, forbids hosted inference).
3. Upload the folder; fill `hf_repo` and `sha256` in `R/weights.R` (`.finetuned_registry`); replace `<owner>` in the
   card.
4. Make the repo public only when the paper's anonymity no longer matters: the owner's name identifies the authors.

`LICENSE` is the TabPFN-3 License v1.0, fetched verbatim from huggingface.co/Prior-Labs/tabpfn_3 (resolve/main/LICENSE,
2026-11-28). `PRIOR_LABS_LICENSE_v1.2.txt` is the licence shipped with tabpfn 8.3.0 (its dist-info `LICENSE`).
`NOTICE` carries the §3(b) attribution notice verbatim plus the §3(c) statement that the model was modified.
