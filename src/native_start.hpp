#pragma once

#include "plan.hpp"
#include "basalt/core/startup_timing.hpp"

#include <memory>
#include <utility>

namespace kestrel {

// The request may be copied for sizing. All copies refer to one consumable
// pack. There is no path-keyed global cache or borrowed adapter stack storage.
struct NativeStart {
    virtual ~NativeStart() = default;
    std::string path;
    NativeInputCheck unchanged;
};

template<class Pack>
struct PreparedNative final : NativeStart {
    std::unique_ptr<Pack> pack;
};

template<class Pack, class Open>
bool prepare_native(const std::string& path, std::shared_ptr<NativeStart>& slot,
                    int64_t& vocab, std::string& err, Open open) {
    const startup::Stage timing{"native_open"};
    auto start = std::make_shared<PreparedNative<Pack>>();
    start->path = path;
    start->pack = std::make_unique<Pack>();
    // Snapshot before parsing so changes during binding are caught too.
    // On a direct first load the opener may create the initial plan.
    std::string snapshot_error;
    start->unchanged = watch_native_inputs(path, snapshot_error);
    if (!open(path, *start->pack, err)) return false;
    if (!start->unchanged) start->unchanged = watch_native_inputs(path, err);
    if (!start->unchanged) return false;
    vocab = start->pack->geo.n_vocab;
    slot = std::move(start);
    timing.finish();
    return true;
}

template<class Pack, class Open>
bool take_native(const std::shared_ptr<NativeStart>& slot, const std::string& path,
                 Pack& pack, std::string& err, Open open) {
    if (!slot) return open(path, pack, err);  // Direct model users have no adapter preflight.
    auto* start = dynamic_cast<PreparedNative<Pack>*>(slot.get());
    if (!start || !start->pack || start->path != path) {
        err = "invalid or consumed native start";
        return false;
    }
    auto prepared = std::move(start->pack);
    auto unchanged = std::move(start->unchanged);
    if (!unchanged(err)) return false;
    pack = std::move(*prepared);
    return true;
}

}  // namespace kestrel
