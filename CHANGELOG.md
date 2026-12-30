# Changelog

## 0.5.0

The first release.

- `tenskit info`: what a model is, in a few lines or one.
- `tenskit ls`: its tensors, chosen by name, layer or number format, with repeated layers folded into one line.
- `tenskit get`: a metadata value by itself, or the chat template wherever the model keeps it.
- `tenskit recipe`: the mix of number formats in a GGUF file, as a short text that tenspile can make another file from.
- `tenskit check`: whether files are whole and well formed, and whether their contents are the ones downloaded; with
  `--data`, whether there are broken values among the weights.
- `tenskit diff`: what differs between two models, in metadata, tensors and weights, and with `--values` by how much, also
  between number formats. A Hugging Face model can be compared with its GGUF conversion (Llama, Qwen, Gemma, Phi and LFM2).
- `tenskit hash`: a hash of each tensor that does not depend on the file it is in.
- `tenskit stats`: the smallest, largest and average value of each tensor, their spread, and how many are zero or broken.
- `tenskit cat`: the values of a tensor, as text, as a NumPy file or as bare numbers.
- `info`, `ls`, `get`, `recipe` and `diff --header` need only the start of a file: one whose download stopped can be looked
  at, and one with tensors in a number format that is not known shows the rest.
- `info`, `ls`, `get`, `recipe` and `diff --header` take the address of a file on Hugging Face or another site. tenskit asks
  before it goes online: yes, no, always or never. `--online` and `--offline` decide for one run.
- `tenskit config` shows and changes that decision.
- GGUF files, safetensors files, split models and Hugging Face model directories, by path or by name.
- Manual pages, and completions for bash, zsh, fish, elvish and PowerShell.
