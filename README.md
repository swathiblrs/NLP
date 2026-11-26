# TokenToTransformer

NLP foundations implemented in NumPy and PyTorch: word embeddings, neural language modeling, sentiment classification, subword tokenization, and Transformer components.

Eight notebooks connect the learning rules behind small neural models to the building blocks of Transformer architectures. They include implementations, numerical checks, saved experiment outputs, and explanations of the results.

## Neural language models

| Notebook | What it covers |
| --- | --- |
| [Skip-gram in NumPy](neural-language-models/skipgram_numpy.ipynb) | Stable softmax, full-softmax loss, manual gradients, finite-difference checks, SGD, and cosine nearest neighbors. |
| [Skip-gram in PyTorch](neural-language-models/skipgram_pytorch.ipynb) | Embedding tables, mini-batch training, automatic differentiation, and learning-rate comparisons. |
| [Feed-forward language model](neural-language-models/feedforward_language_model.ipynb) | Next-word prediction from a three-word context, perplexity evaluation, and a smoothed unigram baseline. |
| [GRU sentiment classifier](neural-language-models/gru_sentiment_classifier.ipynb) | Recurrent sentence classification, validation-based model selection, and analysis of confident errors. |

## Transformer foundations

| Notebook | What it covers |
| --- | --- |
| [BPE tokenizer](transformer-foundations/bpe_tokenizer.ipynb) | Frequency-weighted pair merges, encoding/decoding, and vocabulary-size comparisons. |
| [Multi-head self-attention](transformer-foundations/multihead_self_attention.ipynb) | Scaled dot-product attention, causal masking, and equivalent per-head and packed projections. |
| [LayerNorm and feed-forward networks](transformer-foundations/layernorm_feedforward.ipynb) | Per-token normalization and a two-layer GELU network, checked against PyTorch. |
| [Transformer blocks](transformer-foundations/transformer_blocks.ipynb) | Pre-LN and Post-LN residual blocks, checked against `torch.nn.TransformerEncoderLayer` with full and causal attention. |

## Recorded experiments

These values come from the saved notebook outputs; they are small educational experiments, not production benchmarks.

- **Word embeddings:** NumPy skip-gram training loss decreased from **5.876 to 5.549** over three epochs with learning rate 0.05. The vectors recover some meaningful neighbors, but several neighbors remain noisy.
- **Language modeling:** The selected feed-forward configuration reached **144.4 validation perplexity**, compared with approximately **378.0** for the supplied unigram baseline.
- **Sentiment classification:** The GRU reached **72.2% test accuracy on 500 sentences**. Its checkpoint and learning rate were selected using validation accuracy. The notebook also documents overfitting and confident errors.
- **Tokenization:** Increasing the BPE vocabulary from **500 to 1,000 entries** changed the token counts from **18 to 15** and **16 to 12** on two example sentences. Both decoded back to the whitespace-normalized input. This is a two-sentence comparison, not a general compression estimate.
- **Component validation:** Attention, normalization, feed-forward layers, and both Transformer normalization arrangements include numerical checks. Packing attention projections preserves the parameter count and mathematical outputs; no speedup benchmark is claimed.

## Run locally

Use **Python 3.10 or newer**. The saved Transformer notebooks were verified with Python 3.12.14; the original neural-model experiments retain their recorded environment metadata.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab
```

Open a notebook and set its working directory to the folder containing that notebook. For example, run `skipgram_numpy.ipynb` from `neural-language-models/` so its `datasets/` paths resolve. In JupyterLab, open notebooks directly from their respective folders; in VS Code, select the `.venv` kernel and use the notebook's folder as its working directory.

Each notebook is self-contained. For a learning sequence, follow the order in the tables above. The Transformer-block notebook includes the components it needs, so it does not require executing another notebook first.

Training the neural models can take longer than the Transformer component checks. Restart the kernel and run all cells to regenerate outputs. Exact values may vary with library versions and hardware. Seeds and settings are recorded in the notebooks.

## Data and attribution

This project adapts completed COSC 524 NLP course exercises. The supplied instructional scaffolding, examples, checks, and dataset subsets originate from the course materials; the repository adds completed implementations and experiment discussions. Existing assistance disclosures are preserved in the neural-model notebooks.

- **IMDB:** A supplied subset of the [Large Movie Review Dataset](https://ai.stanford.edu/~amaas/data/sentiment/), introduced by Maas et al. (ACL 2011). Its manifest records the source and split selection.
- **Sentiment sentences:** A supplied subset of the [Cornell sentence polarity dataset](https://www.cs.cornell.edu/people/pabo/movie-review-data/), with source and split information in its manifest.
- **BPE corpus:** A supplied copy of the Wikipedia article on [Taylor Swift](https://en.wikipedia.org/wiki/Taylor_Swift), dated February 16, 2024 in the corpus header.

Dataset and instructional-material rights remain with their respective owners. No blanket license is asserted for third-party material.
