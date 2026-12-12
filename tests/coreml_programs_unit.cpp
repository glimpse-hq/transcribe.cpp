#include "transcribe-coreml-programs.h"

#include <cstdio>
#include <cstdlib>
#include <future>

namespace {
struct Program {
    int capacity;
    int capacity_out;
};

using Programs = transcribe::CoreMLPrograms<Program>;

void check(bool ok, const char * message) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::abort();
    }
}
}  // namespace

int main() {
    auto                    programs = std::make_shared<Programs>(Program{ 1501, 188 });
    std::weak_ptr<Programs> weak     = programs;
    std::promise<void>      started, resume, closing, finish;
    auto                    worker = std::async(std::launch::async, [&] {
        Programs::load_one(weak, [&](Program & p) {
            started.set_value();
            resume.get_future().wait();
            p = { 512, 64 };
            return true;
        });
        Programs::load_one(weak, [](Program & p) {
            p = { 256, 32 };
            return false;
        });
        Programs::load_one(weak, [&](Program & p) {
            closing.set_value();
            finish.get_future().wait();
            p = { 1024, 128 };
            return true;
        });
        check(!Programs::load_one(weak, [](Program &) { return true; }), "continued loading after teardown");
    });

    started.get_future().wait();
    auto snapshot = programs->select(128, 16);
    check(snapshot.capacity == 1501, "main unavailable during compile");
    resume.set_value();
    closing.get_future().wait();
    check(snapshot.capacity == 1501, "publication invalidated in-flight selection");
    check(programs->select(128, 16).capacity == 512, "failed program published or successful program missing");
    check(programs->select(512, 64).capacity == 512, "exact fit");
    check(programs->select(513, 64).capacity == 1501, "input overflow");
    check(programs->select(512, 65).capacity == 1501, "output overflow");
    programs.reset();
    check(!weak.expired(), "model released during compile");
    finish.set_value();
    worker.get();
    check(weak.expired(), "model retained after teardown");
}
