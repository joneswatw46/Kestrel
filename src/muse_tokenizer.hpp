// Official Muse tokenizer.json -> the pack tokenizer tables serve already reads.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace kestrel::muse {

// Convert official Muse tokenizer.json (and config.json vocab_size) into the four
// engine tables: tokenizer/vocab.json, merges.txt, token_type.json, tokenizer.json.
// Fails closed on a missing file, a non-BPE model, a split that is not museglimmer,
// ignore_merges off, or an id past vocab_size.
bool tokenizer_tables(const std::string& official_dir,
                      std::map<std::string, std::vector<std::uint8_t>>& tables,
                      std::string& err);

}  // namespace kestrel::muse
