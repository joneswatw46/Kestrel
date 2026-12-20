// Run only on an isolated SM120 after verifying tests/sm120.sha256.
#include "vision_weights.hpp"

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <future>
#include <iostream>
#include <system_error>
#include <thread>

namespace {
using namespace std::chrono_literals;
using device::check;
using vision::Weights;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

std::size_t available() {
    std::size_t free, total;
    check(cudaMemGetInfo(&free, &total));
    return free;
}

struct Stream {
    cudaStream_t handle{};
    Stream() { check(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(handle); }
    Stream(const Stream&) = delete;
};

// Deliberately alias two tiny writes. Both immediate comparisons succeed.
void alias_control() {
    device::Buffer b(1);
    std::uint8_t actual{};
    for (std::uint8_t value : {5, 9}) {
        check(cudaMemcpy(b.ptr, &value, 1, cudaMemcpyHostToDevice));
        check(cudaMemcpy(&actual, b.ptr, 1, cudaMemcpyDeviceToHost));
        require(actual == value, "immediate comparison");
    }
    check(cudaMemcpy(&actual, b.ptr, 1, cudaMemcpyDeviceToHost));
    require(actual != 5, "undetected alias");
    std::cout << "alias immediate=2/2 final=1/2\n";
}

struct Gate {
    std::atomic<bool> entered{}, release{}, expired{};
    static void CUDART_CB wait(void* ptr) {
        auto& gate = *static_cast<Gate*>(ptr);
        const auto limit = std::chrono::steady_clock::now() + 10s;
        gate.entered = true;
        while (!gate.release) {
            if (std::chrono::steady_clock::now() > limit) {
                gate.expired = true;
                break;
            }
            std::this_thread::sleep_for(1ms);
        }
    }
};
struct Cancelled {};

void parallel(Weights& weights, const kestrel::Checkpoint& cp, std::size_t base,
              std::size_t charge, const Stream& a, const Stream& b) {
    Gate gate;
    std::barrier start(2);
    std::promise<const std::uint8_t*> first;
    auto peer = first.get_future();
    std::promise<void> submitted;
    auto queued = submitted.get_future();
    std::uint8_t* out{};
    check(cudaMallocHost(&out, 64));
    std::string key;
    auto worker = std::async(std::launch::async, [&] {
        start.arrive_and_wait();
        try {
            weights.use(a.handle, [&](const auto& views) {
                require(views.size() == 276, "unexpected view count");
                auto& [name, v] = *views.begin();
                key = name;
                require(v.bytes >= 64, "short output sample");
                first.set_value(v.data);
                // The main thread signals that its warm use has returned.
                if (queued.wait_for(10s) != std::future_status::ready)
                    throw std::runtime_error("peer timeout");
                check(cudaLaunchHostFunc(a.handle, Gate::wait, &gate));
                check(cudaMemcpyAsync(out, v.data, 64, cudaMemcpyDeviceToHost, a.handle));
                throw Cancelled{};
            });
            throw std::runtime_error("lost cancellation");
        } catch (const Cancelled&) {
            require(cudaStreamQuery(a.handle) == cudaSuccess, "return before stream drain");
        }
    });
    start.arrive_and_wait();
    const std::uint8_t* shared = nullptr;
    weights.use(b.handle, [&](const auto& views) {
        require(peer.wait_for(10s) == std::future_status::ready, "first load timeout");
        shared = peer.get();
        require(views.begin()->second.data == shared, "duplicate allocation");
        require(available() == base - charge, "wrong debit during overlap");
    });
    weights.use(b.handle, [&](const auto& views) {
        require(views.at(key).data == shared, "warm view changed");
    });
    submitted.set_value();
    const auto limit = std::chrono::steady_clock::now() + 10s;
    while (!gate.entered && std::chrono::steady_clock::now() < limit)
        std::this_thread::sleep_for(1ms);
    const bool pending = gate.entered && worker.wait_for(50ms) == std::future_status::timeout;
    gate.release = true;
    worker.get();
    require(pending && !gate.expired, "last stream not held through cancellation");
    auto expected = cp.read(key);
    require(std::equal(out, out + 64, expected.begin()), "cancelled copy mismatch");
    check(cudaFreeHost(out));
    std::cout << "concurrent=2 warm=1 cancelled_pending=1 drained=1 sample=64\n";
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("usage: kestrel-vision-test CHECKPOINT");
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, 0));
    require(prop.major == 12 && prop.minor == 0, "SM120 required");
    kestrel::Checkpoint cp(argv[1]);
    Stream a, b;
    alias_control();
    constexpr std::size_t guard_size = 64 << 20;
    device::Buffer guard(guard_size);
    check(cudaMemset(guard.ptr, 90, guard_size));
    check(cudaDeviceSynchronize());
    const auto base = available();
    auto idle = [&] {
        kestrel::Bytes mirror(guard_size);
        check(cudaMemcpy(mirror.data(), guard.ptr, guard_size, cudaMemcpyDeviceToHost));
        require(std::all_of(mirror.begin(), mirror.end(), [](auto x){ return x == 90; }),
                "protected data changed");
        std::cout << "idle=" << available() << " guard=ok" << std::endl;
        require(available() == base, "unreleased vision allocation");
    };
    std::size_t charge;
    {
        device::Buffer probe(Weights::payload);
        charge = base - available();
    }
    require(charge >= Weights::payload && charge < base, "invalid isolated debit");
    std::cout << "base=" << base << " debit=" << charge << std::endl;
    const Weights::Budget budget{charge, base - charge};
    int reads = 0, fault = 0;
    auto source = [&](const std::string& name) {
        if (++reads == fault && fault == 139)
            throw std::system_error(std::make_error_code(std::errc::too_many_files_open));
        auto data = cp.read(name);
        if (reads == fault) {
            if (fault == 1) data.pop_back();
            else data.back() ^= 1;
        }
        return data;
    };
    auto unpublished = [](const auto&) { throw std::logic_error("premature publication"); };
    auto reject = [&](Weights::Budget limits, const char* reason) {
        Weights small(cp, limits, source);
        try {
            small.use(a.handle, unpublished);
            throw std::logic_error("missing refusal");
        } catch (const std::length_error& e) {
            require(std::string(e.what()) == reason && reads == 0, "incorrect budget rejection");
        }
        std::cout << reason << '\n';
        idle();
    };
    reject({charge, base - charge + 1}, "insufficient vision budget");
    if (charge > Weights::payload)
        reject({charge - 1, 0}, "vision allocation exceeds reservation");
    Weights weights(cp, budget, source);
    for (int stop : {1, 139, 276}) {
        reads = 0;
        fault = stop;
        try {
            weights.use(a.handle, unpublished);
            throw std::logic_error("injection missed");
        } catch (const std::system_error& e) {
            require(stop == 139 && e.code() == std::errc::too_many_files_open, "resource error");
        } catch (const std::runtime_error& e) {
            std::string reason(e.what());
            require((stop == 1 && reason.starts_with("short vision read: ")) ||
                    (stop == 276 && reason.starts_with("vision readback mismatch: ")), "bad failure");
        }
        require(reads == stop, "wrong fault index");
        std::cout << "rejected_read=" << stop << " unpublished=1\n";
        idle();
    }
    fault = 0;
    for (int i = 0; i < 3; ++i) {
        reads = 0;
        parallel(weights, cp, base, charge, a, b);
        require(reads == 276, "unexpected upload count");
        std::cout << "cycle=" << i << " verified=" << Weights::payload << '\n';
        idle();
    }
    std::cout << "PASS vision residency\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
