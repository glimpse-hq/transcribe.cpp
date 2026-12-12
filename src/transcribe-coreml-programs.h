#pragma once

#include <memory>
#include <mutex>
#include <vector>

namespace transcribe {

template <class Program> class CoreMLPrograms {
    std::mutex           mutex;
    std::vector<Program> entries;

  public:
    explicit CoreMLPrograms(const Program & main) : entries{ main } {}

    Program select(int frames, int frames_out) {
        std::lock_guard<std::mutex> lock(mutex);
        const Program *             best = &entries.front();
        for (const auto & p : entries) {
            if (p.capacity < best->capacity && frames <= p.capacity && frames_out <= p.capacity_out) {
                best = &p;
            }
        }
        return *best;
    }

    // Keep the main model alive through one compile, since releasing it during compilation can block teardown.
    template <class Load> static bool load_one(const std::weak_ptr<CoreMLPrograms> & weak, Load load) {
        auto programs = weak.lock();
        if (!programs) {
            return false;
        }
        Program program{};
        if (load(program)) {
            std::lock_guard<std::mutex> lock(programs->mutex);
            programs->entries.push_back(program);
        }
        return true;
    }
};

}  // namespace transcribe
