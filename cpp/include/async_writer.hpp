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
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace td {

struct AsyncConfig {
  size_t queue_depth = 2;  // bounded queue capacity (= double buffering)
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

  // Non-blocking durability poll.
  bool durable(const Handle& h) const;

  // Wait until every staged job is durable/failed.
  void drain();

  size_t in_flight() const;

 private:
  void worker_loop();

  Engine& engine_;
  AsyncConfig cfg_;

  mutable std::mutex mu_;
  std::condition_variable cv_push_;   // producer waits when queue full
  std::condition_variable cv_done_;   // awaiters wait for completion
  std::condition_variable cv_idle_;   // drain waits for empty queue
  std::deque<std::shared_ptr<Job>> queue_;
  std::map<uint64_t, std::shared_ptr<Job>> all_;  // seq -> job (await/poll)
  uint64_t next_seq_ = 1;
  bool stopping_ = false;
  std::thread worker_;
};

}  // namespace td
