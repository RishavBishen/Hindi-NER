# Submission checklist

**Current status:** the Colab upload reported success for both Hugging Face repositories. The actual links and supplied resume URL are already in README.md. No additional training, Hugging Face upload, or link-editing step is needed unless a public-access check fails. Proceed to steps 6–8.

Before emailing the assessment, perform these steps:

1. Verify the saved results. Run `python -m src.verify --local-only` from the repository root. Run `python -m src.verify` with internet access for full re-scoring against the original archive. No GPU is needed for either verification.
2. Create a free Hugging Face account, then a write-capable access token at https://huggingface.co/settings/tokens. Keep the token private. Use Colab's `notebook_login()` or local `hf auth login`; do not put tokens in code, notebook outputs or GitHub.
3. Publish the adapter and processed dataset as public repositories. From the extracted package in a CPU Colab runtime with Drive mounted:

   ```python
   from huggingface_hub import notebook_login
   notebook_login()
   ```

   Run in a Colab code cell after changing to the extracted repository root:

   ```bash
   !python -m src.publish_hf --adapter-dir "/content/drive/MyDrive/Hindi_NER/final_lora_adapter" --ablation-dir "/content/drive/MyDrive/Hindi_NER/ablation_lora_adapter" --confirm-public
   ```

   The command checks locally saved adapter files, publishes model and dataset cards, and prints the actual URLs. It does not load the model into GPU memory or train it. If the ablation adapter is unavailable, omit only the optional `--ablation-dir` argument.

4. Resume link has already been supplied and added to README: https://drive.google.com/file/d/16w5aVwgfeKz445zgc9OFbmRLpY0sUzz7/view?usp=sharing. Confirm that it works in a signed-out browser.
5. Update local README links with your actual account name and public resume URL:

   ```bash
   python -m src.finalize_links --hf-user RishavBishen --resume-url "https://drive.google.com/file/d/16w5aVwgfeKz445zgc9OFbmRLpY0sUzz7/view?usp=sharing"
   ```

6. Create an empty **public** repository named `Hindi-NER` on GitHub under `RishavBishen`. Extract this package, open its root in VS Code or a terminal and run:

   ```bash
   git init
   git add .
   git commit -m "Hindi NER research assessment"
   git branch -M main
   git remote add origin https://github.com/RishavBishen/Hindi-NER.git
   git push -u origin main
   ```

   If GitHub asks for authentication, follow the Git credential manager's sign-in. Do not commit tokens, private full test references, Colab Drive backups, or model weights to GitHub. The model weights belong in the HF model repo.

7. Open all three public repositories/links in a signed-out browser. Verify the model repo contains the adapter weights/config/tokenizer and model card, the dataset repo contains the exact processed data and dataset card, and the GitHub repo contains the README report, code, notebook, 867-line predictions.jsonl and results. Check that the resume link opens and that there are no unresolved placeholder links.

8. Send the model repo, dataset repo and GitHub repo in a single assessment submission, with the resume link also present in the README. No paid GPU or hosted web demo is required.

The GitHub URL above is the proposed repository name; it becomes a working link only after you create and push it. The Hugging Face and resume links must be completed before submission.
