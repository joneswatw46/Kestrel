#include "png_prompt.hpp"
#include "vision_budget.hpp"

#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {
void check(bool ok) {
    if (!ok) throw std::runtime_error("resident image protocol mismatch");
}

template<class Error = std::invalid_argument>
void reject(auto fn) {
    try { fn(); }
    catch (const Error&) { return; }
    throw std::runtime_error("accepted invalid resident image request");
}

auto read_frame(std::istream& in, const std::vector<const char*>& args) {
    return bench::resident_image_prompts(in, static_cast<int>(args.size()), args.data());
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 6 && std::string_view(argv[1]) == "--resident-step") {
        // Exercise the native reader on the launcher's real command pipe.
        // Only decoding is simulated. Select 'a' or 'b' from the first pixel.
        check(std::string_view(argv[2]) == "2");
        const auto prompts = bench::resident_image_prompts(std::cin, argc, argv);
        check(prompts.size() == 1 && prompts[0].images.size() == 2);
        const auto& images = prompts[0].images;
        // Each input is a solid 1x1 RGB pixel. Interpolation must leave
        // every channel constant throughout the entire projected tile.
        const auto red = [](const auto& image) {
            const auto& chw = image.pixels.chw;
            constexpr std::size_t plane = 28 * 28;
            check(image.width == 1 && image.height == 1 && image.channels == 3);
            check(chw.size() == 3 * plane);
            const bool is_red = chw.front() > 0;
            constexpr double mean[] = {0.48145466, 0.4578275, 0.40821073};
            constexpr double deviation[] = {0.26862954, 0.26130258, 0.27577711};
            for (int c = 0; c < 3; ++c) {
                const double channel = c == (is_red ? 0 : 2) ? 1.0 : 0.0;
                const double expected = (channel - mean[c]) / deviation[c];
                for (std::size_t j = 0; j < plane; ++j)
                    check(std::abs(chw[c * plane + j] - expected) < 1e-5);
            }
            return is_red;
        };
        const bool first_red = red(images[0]);
        check(first_red != red(images[1]));
        for (std::size_t i = 0; i < images.size(); ++i) {
            check(images[i].source == i + 1);
            check(images[i].positions == std::vector<std::size_t>{16 + 2 * i});
            check(prompts[0].tokens.at(16 + 2 * i) == 10);
        }
        std::cout << (first_red ? 1097 : 1098) << std::endl;
        std::string action;
        if (!std::getline(std::cin, action) || std::cin.eof() || action != "next") return 1;
        std::cout << "2\n" << std::flush;
        if (std::cin.peek() != std::char_traits<char>::eof() || std::cin.bad()) return 1;
        std::cout << "done\n" << std::flush;
        return 0;
    }
    const char* root = argc == 2 ? argv[1] : "unused";
    std::istringstream untouched("cancel\n");
    check(read_frame(untouched, {"prefix", "--resident-step", "2", root, "1", "2"}).empty());
    for (const char* count : {"", "0", "01", "+1", "-1", " 1", "1 ", "1x", "1048577",
                              "18446744073709551616"})
        reject([&] { read_frame(untouched, {"prefix", "--resident-step", "2", root, "--stdin-image", count}); });
    for (const auto& args : std::vector<std::vector<const char*>>{
            {"prefix", "--resident-step", "2", root, "--stdin-image"},
            {"prefix", "--resident-step", "2", root, "--stdin-image", "1", "reset"},
            {"prefix", "--resident-step", "2", root, "--stdin-image", "1", "2"},
            {"prefix", "--resident-greedy", "2", root, "--stdin-image", "1"},
            {"prefix", "--resident-step", "0", root, "--stdin-image", "1"},
            {"prefix", "--resident-step", "2049", root, "--stdin-image", "1"},
            {"prefix", "--resident-step", "2", "--reserve-mib", "255", root, "--stdin-image", "1"}})
        reject([&] { read_frame(untouched, args); });
    check(untouched.tellg() == 0);
    // Reject malformed or impossible command lines before waiting on stdin.
    for (const char* steps : {"02", "2048"}) {
        std::istringstream commands("cancel\n");
        reject([&] { read_frame(commands, {"prefix", "--resident-step", steps, root, "--stdin-image", "1"}); });
        check(commands.tellg() == 0);
    }
    std::istringstream truncated("{}");
    reject([&] { read_frame(truncated, {"prefix", "--resident-step", "2", root, "--stdin-image", "3"}); });

    // A red RGB pixel followed by two step commands, with no separator
    // between the counted body and the first command.
    const std::string messages = R"("messages":[{"role":"user","content":[{"type":"text","text":"aab"},
        {"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"}}]}]})";
    auto frame = [&](const std::string& body, bool valid) {
        std::istringstream input(body + "next\ncancel\n");
        const auto length = std::to_string(body.size());
        auto read = [&] {
            return read_frame(input, {"prefix", "--resident-step", "2", "--reserve-mib", "3072",
                                      root, "--stdin-image", length.c_str()});
        };
        if (valid) {
            const auto prompts = read();
            check(prompts.size() == 1 && prompts[0].tokens.size() == 19 && prompts[0].images.size() == 1);
            const auto& image = prompts[0].images.front();
            check(image.positions == std::vector<std::size_t>{14} && prompts[0].tokens[14] == 10);
            check(image.width == 1 && image.height == 1 && image.pixels.chw.size() == 3 * 28 * 28);
        } else {
            reject(read);
        }
        std::string action;
        check(std::getline(input, action) && action == "next");
        check(std::getline(input, action) && action == "cancel");
    };
    frame("{", false);
    frame(R"({"model":"Other","max_tokens":2,)" + messages, false);
    frame(R"({"model":"Nano",)" + messages, false);
    frame(R"({"model":"Nano","max_tokens":1,)" + messages, false);
    frame(R"({"model":"Nano","max_tokens":3,)" + messages, false);
    frame(R"({"model":"Nano","max_tokens":2,"messages":[{"role":"user","content":"a"}]})", false);
    if (argc == 2) {
        frame(R"({"model":"Nano","max_tokens":2,)" + messages, true);
        std::string full = R"({"model":"Nano","stream":true,"max_completion_tokens":2,)" + messages;
        full.resize(1U << 20, ' ');
        frame(full, true);
    }
    for (auto mib : {256ULL, 3072ULL}) {
        const bench::VisionBudget budget(1, 4, mib << 20);
        const auto reserve = mib == 256 ? 1'878'470'656ULL : 3072ULL << 20;
        const auto peak = 3'340'763'136ULL + 12'288 + 4 * (588 + 7 * 2048) * 4 + reserve;
        check(budget.peak().required() == peak && budget.reserve == reserve);
        budget.check(peak);
        reject<std::length_error>([&] { budget.check(peak - 1); });
        const auto borrowed = peak - bench::VisionBudget::weight_ceiling;
        check(budget.peak(true).required() == borrowed);
        budget.check(borrowed, true);
        reject<std::length_error>([&] { budget.check(borrowed - 1, true); });
        reject<std::length_error>([&] { budget.check(borrowed); });
    }
    std::cout << "PASS resident image framing and reserve, real vocabulary=" << (argc == 2) << '\n';
}
