// TensorDelta - async_writer.hpp
// Producer/consumer async checkpoint writing.
//
//   training thread -> deep-copy stage -> bounded queue -> worker thread
//                                                            -> POSIX I/O
//                                                            -> fsync
//                                                            -> atomic manifest
//
// Semantics:
//  - stage() copies tensor bytes into engine-owned buffers and returns once
//    the copy is done. Training-thread latency = memcpy time only.
//    SNAPSHOT SEMANTICS: the copy happens when the capacity slot is granted,
//    possibly after blocking. Single-training-thread callers see a snapshot
//    at call time; if OTHER threads mutate the tensors while stage() is
//    blocked, those changes may end up in the copy. Concurrent mutators must
//    synchronize (or use timeout_ms to bound the wait). Durability is
//    unaffected: whatever bytes are copied are exactly what gets saved and
//    hash-verified.
//  - The queue is bounded: with depth 2 it double-buffers (one job being
//    written while the next stages). Full queue blocks the staging thread
//    (backpressure), honouring a timeout.
//  - await() blocks until the job is durable (manifest renamed + dir fsynced)
//    or failed; errors from the worker propagate to await.
//  - A staged-but-uncommitted job lost to a crash simply disappears; the
//    manifest always points at fully committed checkpoints (crash recovery).
#pragma once

#include "engine.hpp"
#include "tensor.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace td {

struct AsyncConfig {
  // Maximum number of OUTSTANDING (staged but not yet durable/failed)
  // checkpoints, including the one currently being written by the worker.
  // depth = 2 is double buffering: one being persisted while the next stages.
  // Enqueue blocks (backpressure) once this bound is reached.
  size_t queue_depth = 2;
};

class AsyncWriter {
 public:
  struct Job;  // shared job record

  // Opaque handle to one staged checkpoint.
  class Handle {
   public:
    explicit Handle(std::shared_ptr<Job> job) : job_(std::move(job)) {}
    uint64_t seq() const;
    const std::shared_ptr<Job>& ptr() const { return job_; }

   private:
    std::shared_ptr<Job> job_;
  };

  explicit AsyncWriter(Engine& engine, AsyncConfig cfg = {});
  ~AsyncWriter();
  AsyncWriter(const AsyncWriter&) = delete;
  AsyncWriter& operator=(const AsyncWriter&) = delete;

  // Deep-copy `tensors` into a staging slot and enqueue. Blocks while the
  // queue is full. `timeout_ms == 0` waits forever; on timeout throws.
  // If non-null, *stage_ms receives the staging (memcpy) time in ms.
  Handle stage(const std::string& name, const std::vector<TensorData>& tensors,
               int timeout_ms = 0, double* stage_ms_out = nullptr);

  // Block until the job is durable or failed. Throws on failure.
  SaveResult await(const Handle& h);

  // Non-blocking durability poll. True ONLY for successfully persisted
  // jobs; a failed job reports false (check the error via await).
  bool durable(const Handle& h) const;

  // Wait until every staged job is durable/failed.
  void drain();

  // Number of staged-but-not-yet-terminal jobs (queued + running). Bounded
  // by AsyncConfig::queue_depth minus... exactly: this never exceeds
  // queue_depth because stage() blocks before enqueueing past the bound.
  size_t in_flight() const;

 private:
  void worker_loop();

  Engine& engine_;
  AsyncConfig cfg_;

  mutable std::mutex mu_;
  std::condition_variable cv_push_;   // producer waits when at capacity
  std::condition_variable cv_done_;   // awaiters wait for completion
  std::condition_variable cv_idle_;   // drain waits for all-terminal
  std::deque<std::shared_ptr<Job>> queue_;
  size_t outstanding_ = 0;  // staged-but-not-terminal jobs (<= queue_depth)
  uint64_t next_seq_ = 1;
  bool stopping_ = false;
  std::thread worker_;
};

}  // namespace td
