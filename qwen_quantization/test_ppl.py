import sys
import math
from pathlib import Path

import torch
from torch.nn import CrossEntropyLoss
from transformers import AutoTokenizer


DEFAULT_DATA_DIR = Path(__file__).resolve().parent
DEFAULT_SAMPLES_PATH = Path("/media/h3c/users/huanghepeng/qwen_quantization/samples.txt")


class PPLEvaluator:
    """Perplexity evaluator that can be reused across multiple models.

    Args:
        tokenizer_path: Path to the tokenizer (HuggingFace format).
        dataset_path:   Path to a plain-text file used as evaluation corpus.
                        If ``None``, wikitext-2-raw is automatically downloaded
                        and saved to ``<script_dir>/samples.txt``.
        seq_len:        Context window (in tokens) for the sliding-window PPL
                        evaluation.  Defaults to 2048.
        stride:         Stride for the sliding window.  Defaults to ``seq_len``
                        (i.e. non-overlapping windows).  A smaller stride gives
                        a tighter estimate at the cost of more forward passes.
        device:         Torch device string.  Defaults to ``"cuda"`` when
                        available, otherwise ``"cpu"``.
    """

    def __init__(
        self,
        tokenizer_path: str,
        dataset_path: str | None = None,
        seq_len: int = 2048,
        stride: int | None = None,
        max_tokens: int | None = None,
        device: str | None = None,
    ):
        self.seq_len = seq_len
        self.stride = stride or seq_len
        self.max_tokens = max_tokens
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # ---------- tokenizer ----------
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path, trust_remote_code=True
        )

        # ---------- dataset ----------
        if dataset_path is not None:
            text = Path(dataset_path).read_text(encoding="utf-8")
        else:
            text = self._prepare_default_dataset()

        # tokenize the full text once
        self.encodings = self.tokenizer(
            text, return_tensors="pt", truncation=False, add_special_tokens=False
        )
        total_tokens = self.encodings.input_ids.size(1)
        # truncate to max_tokens if specified
        if self.max_tokens is not None and total_tokens > self.max_tokens:
            self.encodings.input_ids = self.encodings.input_ids[:, :self.max_tokens]
            total_tokens = self.max_tokens
        print(
            f"[PPLEvaluator] tokenizer loaded from {tokenizer_path}\n"
            f"[PPLEvaluator] dataset tokens: {total_tokens}  |  "
            f"seq_len={self.seq_len}  stride={self.stride}"
            f"  max_tokens={self.max_tokens or 'all'}"
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @torch.no_grad()
    def evaluate(self, model) -> dict:
        """Compute perplexity for *model* using the stored dataset.

        Args:
            model: A HuggingFace ``AutoModelForCausalLM``-compatible model
                   (already loaded).  It will be moved to ``self.device``
                   automatically if needed.

        Returns:
            A dict with keys ``ppl`` (float) and ``loss`` (float).
        """
        import time as _time

        model = model.to(self.device)
        model.eval()

        input_ids = self.encodings.input_ids.to(self.device)
        total_len = input_ids.size(1)

        # Pre-compute total number of windows for progress display
        total_windows = 0
        for _b in range(0, total_len, self.stride):
            total_windows += 1
            if min(_b + self.seq_len, total_len) == total_len:
                break

        nlls: list[torch.Tensor] = []
        n_tokens = 0

        prev_end = 0
        window_idx = 0
        eval_start = _time.time()
        for begin in range(0, total_len, self.stride):
            end = min(begin + self.seq_len, total_len)
            target_begin = max(begin, prev_end)  # avoid scoring overlapping tokens twice

            chunk = input_ids[:, begin:end]
            target_ids = chunk.clone()
            # mask out tokens that were already scored in the previous window
            target_ids[:, : target_begin - begin] = -100

            t0 = _time.time()
            outputs = model(chunk)
            fwd_time = _time.time() - t0
            # outputs.logits shape: (1, seq, vocab)
            logits = outputs.logits

            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = target_ids[:, 1:].contiguous()

            loss_fct = CrossEntropyLoss(reduction="none")
            token_losses = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )

            # only count non-masked tokens
            mask = shift_labels.view(-1) != -100
            if mask.any():
                nlls.append(token_losses[mask].sum())
                n_tokens += mask.sum().item()

            window_idx += 1
            elapsed = _time.time() - eval_start
            eta = (elapsed / window_idx) * (total_windows - window_idx)
            running_loss = torch.stack(nlls).sum().item() / n_tokens if n_tokens > 0 else 0.0
            running_ppl = math.exp(running_loss) if n_tokens > 0 else 0.0
            print(f"\r  [PPL] window {window_idx}/{total_windows}  "
                  f"tokens={end}/{total_len}  "
                  f"fwd={fwd_time:.2f}s  "
                  f"running_ppl={running_ppl:.2f}  "
                  f"elapsed={elapsed:.1f}s  ETA={eta:.1f}s",
                  end="", flush=True)

            prev_end = end
            if end == total_len:
                break

        print()  # newline after progress
        avg_nll = torch.stack(nlls).sum() / n_tokens
        ppl = math.exp(avg_nll.item())
        print(f"[PPLEvaluator] loss={avg_nll.item():.4f}  ppl={ppl:.2f}  "
              f"(scored {n_tokens} tokens)")
        return {"ppl": ppl, "loss": avg_nll.item(), "n_tokens": n_tokens}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _prepare_default_dataset(self) -> str:
        """Download wikitext-2-raw via HuggingFace datasets if needed."""
        samples_path = DEFAULT_SAMPLES_PATH
        if samples_path.exists():
            print(f"[PPLEvaluator] reusing cached dataset: {samples_path}")
            return samples_path.read_text(encoding="utf-8")

        print("[PPLEvaluator] downloading wikitext-2-raw via datasets lib …")
        from datasets import load_dataset

        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")

        # Strip empty / title-only lines
        lines = [
            row["text"]
            for row in ds
            if row["text"].strip() and not row["text"].strip().startswith("=")
        ]
        text = "\n".join(lines)

        samples_path.write_text(text, encoding="utf-8")
        print(f"[PPLEvaluator] saved {len(text)} chars → {samples_path}")
        return text