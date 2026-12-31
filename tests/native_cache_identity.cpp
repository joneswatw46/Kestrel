// CPU check: native dense cache reuse is keyed by content identity, not size alone.
#include "plan.hpp"

#include <cstdint>
#include <iostream>
#include <string>

static int g_fail = 0;

static void check(bool ok, const char* label) {
    if (!ok) {
        std::cerr << "native cache identity: " << label << '\n';
        ++g_fail;
    }
}

int main() {
    const std::string id_a(64, 'a');
    const std::string id_b(64, 'b');
    const std::string index_a = "identity " + id_a + "\noutput.weight 0 16\n";
    const std::string index_legacy = "output.weight 0 16\n";
    check(kestrel::native_dense_index_matches(index_a, id_a, 16, 16),
          "same content_id and size reuse");
    check(!kestrel::native_dense_index_matches(index_a, id_b, 16, 16),
          "different content_id must not reuse");
    check(!kestrel::native_dense_index_matches(index_a, id_a, 32, 16),
          "size mismatch must not reuse");
    check(!kestrel::native_dense_index_matches(index_legacy, id_a, 16, 16),
          "legacy size/index cache without identity must not reuse");
    if (g_fail) {
        std::cerr << "native cache identity: " << g_fail << " FAILED\n";
        return 1;
    }
    std::cout << "native cache identity checks passed\n";
    return 0;
}
