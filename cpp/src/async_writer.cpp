// TensorDelta - async_writer.cpp
#include "async_writer.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <exception>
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
  // Per-job completion synchronization so await()/durable() are always
  // wake-safe even across multiple AsyncWriter instances sharing an Engine.
  mutable std::mutex done_mu;
  std::condition_variable done_cv;

  // Unified state predicates — every state check in this file goes through
  // these, so a comparison-direction slip cannot recur.
  static bool is_durable(int s) { return s == kDurable; }
  static bool is_failed(int s) { return s == kFailed; }
  static bool is_terminal(int s) { return s == kDurable || s == kFailed; }
  static bool is_pending(int s) { return s == kQueued || s == kRunning; }

  // Memory control: tensor payloads are the dominant part of a Job. They are
  // dead the moment the save finishes (the caller's data was copied BEFORE
  // the job became visible; only `result` matters afterwards), so release
  // them at the terminal transition. Long-running writers therefore do NOT
  // accumulate payload memory across checkpoints.
  void release_memory() {
    buffers.clear();
    buffers.shrink_to_fit();
  }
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

  // Reserve a capacity slot BEFORE the deep copy. outstanding_ counts every
  // staged-but-not-terminal job (including the one the worker is writing),
  // so queue_depth is an exact bound on unfinished checkpoints AND on staged
  // memory (queue_depth x checkpoint size), even with many producers.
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
        cv_push_.wait(lk, [&] { return outstanding_ < cfg_.queue_depth || stopping_; });
      }
    }
    if (stopping_) throw std::runtime_error("stage: writer is stopping");
    ++outstanding_;               // reserve the slot for the copy below
    job->seq = next_seq_++;
  }

  // Deep-copy payloads OUTSIDE the lock: after stage() returns, the training
  // thread is free to mutate its tensors; before it returns (while blocked),
  // it must NOT read the caller's buffers.
  // v4.1: uses single-pass assign() (avoids redundant zero-fill before memcpy)
  // and parallelizes large checkpoint copies (>= 16 MiB) across worker threads.
  try {
    uint64_t total_bytes = 0;
    for (const auto& t : tensors) {
      if (t.meta.nbytes > 0 && t.data == nullptr)
        throw std::invalid_argument("stage: tensor '" + t.meta.name + "' has null data");
      if (total_bytes <= UINT64_MAX - t.meta.nbytes) total_bytes += t.meta.nbytes;
      else total_bytes = UINT64_MAX;
    }

    job->buffers.resize(tensors.size());
    for (size_t i = 0; i < tensors.size(); ++i) job->buffers[i].meta = tensors[i].meta;

    constexpr uint64_t kParallelCopyMinBytes = 16ull << 20;
    unsigned hw = std::thread::hardware_concurrency();
    int copy_nt = static_cast<int>(std::min<unsigned>(hw > 0 ? hw : 1u, 8u));

    if (total_bytes < kParallelCopyMinBytes || copy_nt <= 1 || tensors.empty()) {
      for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        if (t.meta.nbytes > 0)
          job->buffers[i].bytes.assign(t.data, t.data + static_cast<size_t>(t.meta.nbytes));
      }
    } else if (tensors.size() >= 4) {
      // Multi-tensor checkpoint (e.g. LLM state_dict): work-steal whole tensors.
      std::atomic<size_t> next_ti{0};
      std::exception_ptr eptr;
      std::mutex err_mu;
      auto worker = [&]() {
        try {
          for (;;) {
            size_t i = next_ti.fetch_add(1, std::memory_order_relaxed);
            if (i >= tensors.size()) break;
            const auto& t = tensors[i];
            if (t.meta.nbytes > 0)
              job->buffers[i].bytes.assign(t.data, t.data + static_cast<size_t>(t.meta.nbytes));
          }
        } catch (...) {
          std::lock_guard<std::mutex> el(err_mu);
          if (!eptr) eptr = std::current_exception();
        }
      };
      int nworkers = std::min<int>(copy_nt, static_cast<int>(tensors.size()));
      std::vector<std::thread> pool;
      pool.reserve(static_cast<size_t>(nworkers - 1));
      for (int tid = 1; tid < nworkers; ++tid) pool.emplace_back(worker);
      worker();
      for (auto& th : pool) th.join();
      if (eptr) std::rethrow_exception(eptr);
    } else {
      // Few huge tensors (e.g. single 128 MiB tensor): split memcpy across threads.
      for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        if (t.meta.nbytes == 0) continue;
        const size_t n = static_cast<size_t>(t.meta.nbytes);
        if (n < kParallelCopyMinBytes) {
          job->buffers[i].bytes.assign(t.data, t.data + n);
          continue;
        }
        job->buffers[i].bytes.resize(n);
        uint8_t* dst = job->buffers[i].bytes.data();
        const uint8_t* src = t.data;
        const size_t chunk = (n + static_cast<size_t>(copy_nt) - 1) / static_cast<size_t>(copy_nt);
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(copy_nt - 1));
        for (int tid = 1; tid < copy_nt; ++tid) {
          const size_t begin = static_cast<size_t>(tid) * chunk;
          if (begin >= n) break;
          const size_t len = std::min(chunk, n - begin);
          pool.emplace_back([dst, src, begin, len]() {
            std::memcpy(dst + begin, src + begin, len);
          });
        }
        std::memcpy(dst, src, std::min(chunk, n));
        for (auto& th : pool) th.join();
      }
    }
  } catch (...) {
    // Release the reserved slot: this job will never reach the queue.
    {
      std::lock_guard<std::mutex> lk(mu_);
      --outstanding_;
    }
    cv_push_.notify_all();
    throw;
  }

  {
    std::lock_guard<std::mutex> lk(mu_);
    queue_.push_back(job);
  }
  cv_push_.notify_all();

  if (stage_ms_out)
    *stage_ms_out = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
  return Handle(job);
}

SaveResult AsyncWriter::await(const Handle& h) {
  auto job = h.ptr();
  std::unique_lock<std::mutex> lk(job->done_mu);
  job->done_cv.wait(lk, [&] { return Job::is_terminal(job->state.load()); });
  if (Job::is_failed(job->state.load()))
    throw std::runtime_error("async save failed: " + job->error);
  return job->result;
}

bool AsyncWriter::durable(const Handle& h) const {
  auto job = h.ptr();
  std::lock_guard<std::mutex> lk(job->done_mu);
  return Job::is_durable(job->state.load());  // FAILED is NOT durable
}

void AsyncWriter::drain() {
  std::unique_lock<std::mutex> lk(mu_);
  if (outstanding_ == 0) return;
  cv_idle_.wait(lk, [&] { return outstanding_ == 0; });
}

size_t AsyncWriter::in_flight() const {
  std::lock_guard<std::mutex> lk(mu_);
  return outstanding_;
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

    SaveResult res;
    std::string err;
    bool ok = false;
    try {
      std::vector<TensorData> datas;
      datas.reserve(job->buffers.size());
      for (auto& b : job->buffers)
        datas.push_back(TensorData{b.meta, b.bytes.data()});
      res = engine_.save(job->name, datas);
      ok = true;
    } catch (const std::exception& e) {
      err = e.what();
    } catch (...) {
      err = "unknown exception during async save";
    }

    {
      // Lock order: mu_ -> job->done_mu (await/durable only lock done_mu).
      // Update outstanding_ before signaling completion so callers observing
      // await() completion see consistent in_flight() state.
      std::lock_guard<std::mutex> lk(mu_);
      --outstanding_;
      {
        std::lock_guard<std::mutex> jlk(job->done_mu);
        if (ok) {
          job->result = std::move(res);
          job->state.store(Job::kDurable);
        } else {
          job->error = std::move(err);
          job->state.store(Job::kFailed);
        }
        job->release_memory();  // payloads are dead after save; free now
      }
      job->done_cv.notify_all();
      cv_done_.notify_all();
      cv_push_.notify_all();  // capacity slot freed
      if (outstanding_ == 0) cv_idle_.notify_all();
    }
  }
}

}  // namespace td
