//! # GGUF file types
//!
//! The names of the codes in a GGUF file's `general.file_type`: `Q4_K_M` and the rest, the names people know files by.
//! A code says what mix its maker chose; the tensors themselves can differ from it.

/// The codes and their names. (A code that is not here was removed, or belongs to a program of its own.)
// UPSTREAM llama.cpp 6a1e889f728c include/llama.h `enum llama_ftype`, without the prefixes LLAMA_FTYPE_ and MOSTLY_
const FILE_TYPES: [(u64, &str); 38] = [
    (0, "ALL_F32"),
    (1, "F16"),
    (2, "Q4_0"),
    (3, "Q4_1"),
    (7, "Q8_0"),
    (8, "Q5_0"),
    (9, "Q5_1"),
    (10, "Q2_K"),
    (11, "Q3_K_S"),
    (12, "Q3_K_M"),
    (13, "Q3_K_L"),
    (14, "Q4_K_S"),
    (15, "Q4_K_M"),
    (16, "Q5_K_S"),
    (17, "Q5_K_M"),
    (18, "Q6_K"),
    (19, "IQ2_XXS"),
    (20, "IQ2_XS"),
    (21, "Q2_K_S"),
    (22, "IQ3_XS"),
    (23, "IQ3_XXS"),
    (24, "IQ1_S"),
    (25, "IQ4_NL"),
    (26, "IQ3_S"),
    (27, "IQ3_M"),
    (28, "IQ2_S"),
    (29, "IQ2_M"),
    (30, "IQ4_XS"),
    (31, "IQ1_M"),
    (32, "BF16"),
    (36, "TQ1_0"),
    (37, "TQ2_0"),
    (38, "MXFP4_MOE"),
    (39, "NVFP4"),
    (40, "Q1_0"),
    (41, "Q2_0"),
    (42, "F8_E4M3"),
    (143, "PTQ1_0"),
];

/// The name of a file type code.
pub fn name(code: u64) -> Option<&'static str> {
    FILE_TYPES.iter().find(|(c, _)| *c == code).map(|(_, name)| *name)
}
