# Notices

tenskit is licensed under MIT or Apache-2.0, at your choice (`LICENSE-MIT`, `LICENSE-APACHE`).

`src/file_types.rs` holds the names and numbers of the GGUF file types, as llama.cpp's `include/llama.h` defines them, so
that a file is described by the name people know it by.

`src/convert.rs` holds the names that llama.cpp's converter gives to the tensors of a Hugging Face model
(`gguf-py/gguf/tensor_mapping.py`), and allows for the changes it makes to them (`conversion/`), so that a model can be
compared with its conversion.

The licences of the libraries compiled into the program are in `THIRD-PARTY-LICENSES.txt`.

- llama.cpp: Copyright (c) 2023-2026 The ggml authors. MIT licence, <https://github.com/ggml-org/llama.cpp>.
