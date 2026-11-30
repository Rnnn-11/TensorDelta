// TensorDelta - async_writer.cpp
#include "async_writer.hpp"

#include <chrono>
#include <cstring>
#include <stdexcept>

namespace td {

struct AsyncWriter::Job {
  uint64_t seq = 0;
  std::string name;
  std::vector<TensorBuffer> buffers;  // deep-copied tensor payloads
  enum State : int { kQueued = 0, kRunning = 1, kDurable = 2, kFailed = 3 };
  std::atomic<int> state{kQueued};
  SaveResult result;
  std::string error;

  // Unified state predicates — every state check in this file goes through
  // these, so a comparison-direction slip cannot recur.
  static bool is_durable(int s) { return s == kDurable; }
  static bool is_failed(int s) { return s == kFailed; }
  static bool is_terminal(int s) { return s == kDurable || s == kFailed; }
  static bool is_pending(int s) { return s == kQueued || s == kRunning; }
};

uint64_t AsyncWriter::Handle::seq() const { return job_->seq; }

AsyncWriter::AsyncWriter(Engine& engine, AsyncConfig cfg)
    : engine_(engine), cfg_(cfg) {
  if (cfg_.queue_depth == 0) throw std::invalid_argument("queue_depth must be > 0");
  worker_ = std::thread([this] { worker_loop(); });
}

AsyncWriter::~AsyncWriter() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stopping_ = true;
  }
  cv_push_.notify_all();
  worker_.join();
}

AsyncWriter::Handle AsyncWriter::stage(const std::string& name,
                                       const std::vector<TensorData>& tensors,
                                       int timeout_ms, double* stage_ms_out) {
  auto t0 = std::chrono::steady_clock::now();

  auto job = std::make_shared<Job>();
  job->name = name;

  // Reserve a capacity slot BEFORE the deep copy. This bounds total staged
  // memory to queue_depth x checkpoint size even when several producers are
  // blocked here: each waiting producer has not yet copied its payloads.
  // (Copying first, as an earlier version did, let blocked producers hold a
  // full checkpoint each — unbounded memory under contention.)
  {
    std::unique_lock<std::mutex> lk(mu_);
    while (outstanding_ >= cfg_.queue_depth && !stopping_) {
      if (timeout_ms > 0) {
        auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::milliseconds(timeout_ms);
        if (cv_push_.wait_until(lk, deadline) == std::cv_status::timeout) {
          throw std::runtime_error("stage: queue full, timed out after " +
                                   std::to_string(timeout_ms) + " ms");
        }
      } else {
        // Unbounded backpressure. Note: wait_until(time_point::max()) is NOT
        // a safe substitute — internal timeout conversion can overflow on
        // some platforms and degrade into a busy spin.
        cv_push_.wait(lk, [&] { return outstanding_ < cfg_.queue_depth || stopping_; });
      }
    }
    if (stopping_) throw std::runtime_error("stage: writer is stopping");
    ++outstanding_;               // reserve the slot for the copy below
    job->seq = next_seq_++;
    all_.emplace(job->seq, job);
  }

  // Deep-copy payloads OUTSIDE the lock: after stage() returns, the training
  // thread is free to mutate its tensors; before it returns (while blocked),
  // it must NOT read the caller's buffers.
  try {
    job->buffers.reserve(tensors.size());
    for (const auto& t : tensors) {
      TensorBuffer b;
      b.meta = t.meta;
      if (t.meta.nbytes > 0) {
        if (t.data == nullptr)
          throw std::invalid_argument("stage: tensor '" + t.meta.name + "' has null data");
        b.bytes.resize(static_cast<size_t>(t.meta.nbytes));
        std::memcpy(b.bytes.data(), t.data, static_cast<size_t>(t.meta.nbytes));
      }
      job->buffers.push_back(std::move(b));
    }
  } catch (...) {
    // Release the reserved slot: this job will never reach the queue.
    {
      std::lock_guard<std::mutex> lk(mu_);
      all_.erase(job->seq);
      --outstanding_;
    }
    cv_push_.notify_all();
    throw;
  }

  {
    std::lock_guard<std::mutex> lk(mu_);
    queue_.push_back(job);
  }
  cv_push_.notify_all();  // a slot freed for other producers; wake worker via same cv

  if (stage_ms_out)
    *stage_ms_out = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
  return Handle(job);
}

SaveResult AsyncWriter::await(const Handle& h) {
  std::unique_lock<std::mutex> lk(mu_);
  auto it = all_.find(h.seq());
  if (it == all_.end()) throw std::runtime_error("await: unknown handle");
  auto job = it->second;
  cv_done_.wait(lk, [&] { return Job::is_terminal(job->state.load()); });
  if (Job::is_failed(job->state.load()))
    throw std::runtime_error("async save failed: " + job->error);
  return job->result;
}

bool AsyncWriter::durable(const Handle& h) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = all_.find(h.seq());
  if (it == all_.end()) return false;
  return Job::is_durable(it->second->state.load());  // FAILED is NOT durable
}

void AsyncWriter::drain() {
  std::unique_lock<std::mutex> lk(mu_);
  if (all_.empty()) return;
  cv_idle_.wait(lk, [this] {
    for (auto& [seq, job] : all_)
      if (Job::is_pending(job->state.load())) return false;
    return true;
  });
}

size_t AsyncWriter::in_flight() const {
  std::lock_guard<std::mutex> lk(mu_);
  size_t n = 0;
  for (auto& [seq, job] : all_)
    if (Job::is_pending(job->state.load())) ++n;
  return n;
}

void AsyncWriter::worker_loop() {
  for (;;) {
    std::shared_ptr<Job> job;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_push_.wait(lk, [this] { return stopping_ || !queue_.empty(); });
      if (stopping_ && queue_.empty()) return;
      job = queue_.front();
      queue_.pop_front();
      job->state.store(Job::kRunning);
    }

    try {
      std::vector<TensorData> datas;
      datas.reserve(job->buffers.size());
      for (auto& b : job->buffers)
        datas.push_back(TensorData{b.meta, b.bytes.data()});
      job->result = engine_.save(job->name, datas);
      std::lock_guard<std::mutex> lk(mu_);
      job->state.store(Job::kDurable);
      --outstanding_;
    } catch (const std::exception& e) {
      job->error = e.what();
      std::lock_guard<std::mutex> lk(mu_);
      job->state.store(Job::kFailed);
      --outstanding_;
    }

    {
      // Notify under the lock: awaiters check the job state as their
      // predicate under the same mutex, so this closes the lost-wakeup
      // window (state change and notification are ordered with the check).
      std::lock_guard<std::mutex> lk(mu_);
      cv_done_.notify_all();
      cv_push_.notify_all();  // capacity slot freed
      bool idle = queue_.empty();
      for (auto& [seq, j] : all_)
        if (Job::is_pending(j->state.load())) {
          idle = false;
          break;
        }
      if (idle) cv_idle_.notify_all();
    }
  }
}

}  // namespace td
