#pragma once

#include <vulkan/vulkan.h>
#include "card_in_use.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <chrono>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// A device without a card: the same calls, answered by the processor (src/any/cpu_device.hpp). Buffers are system memory, a
// program is a function chosen by the name of the code it stands for, and run() has computed when it returns. Nothing is recorded
// ahead or kept, so its user takes the immediate calls only: begin(), run(), finish(), finish_read().
class Device;
struct SoftDevice {
    virtual ~SoftDevice() = default;
    virtual void describe(Device& device) = 0;   // sets the fields a card reports
    virtual int alloc(size_t bytes) = 0;
    virtual int part(int handle, size_t offset, size_t bytes) = 0;
    virtual std::array<size_t, 3> range(int handle) const = 0;
    virtual void upload(int handle, const void* data, size_t n) = 0;
    virtual void read(int handle, void* out, size_t n) = 0;
    virtual void read_at(int handle, size_t offset, void* out, size_t n) = 0;
    virtual void duplicate(int from, int to) = 0;
    virtual void copy(int from, size_t from_at, int to, size_t to_at, size_t bytes) = 0;
    virtual void give_back(int handle) = 0;
    virtual void clear(const std::vector<int>& handles) = 0;
    virtual int pipeline(const std::vector<uint32_t>& code) = 0;
    virtual void run(int program, const std::array<int, 6>& buffers, const std::array<uint32_t, 16>& push, uint32_t gx, uint32_t gy, uint32_t gz) = 0;
    // A matrix of the model, as the file holds it: `rows` rows of `row_bytes` at `data` (the mapped file), n0 numbers each. only: the
    // experts taken, in this order, of n1 rows each. The buffer `handle` stands for it; nothing is copied into that.
    virtual void weights(int handle, int format, const uint8_t* data, size_t row_bytes, uint64_t rows, uint32_t n0, uint32_t n1, const uint32_t* only, size_t only_count) = 0;
};

// One compute queue and one synchronous batch in flight. The caller serializes access.
class Device {
public:
    std::unique_ptr<SoftDevice> soft;   // set: no card, the processor computes
    std::string name;
    uint64_t free_bytes = 0;
    uint32_t max_storage_buffer_range = 0;
    uint32_t shared_bytes = 0;
    uint32_t max_lanes = 0;
    uint32_t subgroup_size = 0;
    bool arithmetic = false;
    bool shuffle = false;
    bool clustered = false;   // sums over part of a subgroup
    bool half = false;
    bool storage16 = false;
    bool coop16 = false;
    bool coop8 = false;
    bool intDot = false;
    bool intDotPackedSignedAccelerated = false;
    bool shaderInt8 = false;
    bool coopInt16 = false;
    bool coopInt8 = false;
    uint32_t intDepth = 0;
    bool intSaturating = false;
    bool timestamps = false;
    std::vector<double> times_ms;

    explicit Device(int index, std::unique_ptr<SoftDevice> processor = nullptr) : soft(std::move(processor)) {
        if (soft) { soft->describe(*this); return; }
        try {
            initialize(index);
        } catch (...) {
            release();
            throw;
        }
    }

    ~Device() { release(); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    // host: in system memory, which the GPU reads over the bus. For what does not fit on the card.
    int alloc(size_t bytes, bool host = false, VkBufferUsageFlags also = 0) {
        if (soft) return soft->alloc(bytes);
        require_usable();
        if (bytes == 0 || bytes > max_storage_buffer_range) {
            throw std::invalid_argument("Vulkan storage size must be in [1, " +
                                        std::to_string(max_storage_buffer_range) + "] bytes");
        }
        require_allocation_capacity();
        auto& buffer = buffers_.emplace_back();
        try {
            create_buffer(buffer, bytes, transfer_usage | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | also, host);
        } catch (...) {
            destroy_buffer(buffer);
            buffers_.pop_back();
            throw;
        }
        return static_cast<int>(buffers_.size() - 1);
    }

    // A part of a buffer as a buffer of its own. It shares the memory, so it is not counted or freed.
    int part(int handle, size_t offset, size_t bytes) {
        if (soft) return soft->part(handle, offset, bytes);
        const auto whole = buffers_.at(static_cast<size_t>(handle));
        if (!bytes || offset + bytes > whole.size || offset % (std::max)(VkDeviceSize{4}, properties_.limits.minStorageBufferOffsetAlignment)) {
            throw std::invalid_argument("A part of a Vulkan buffer must be aligned and lie inside it");
        }
        auto& made = buffers_.emplace_back(whole);
        made.memory = VK_NULL_HANDLE;
        made.offset = whole.offset + offset;
        made.size = bytes;
        made.shared = true;
        if (made.whole < 0) made.whole = handle;
        ++parts_;
        return static_cast<int>(buffers_.size() - 1);
    }
    int whole(int handle) const { return soft ? int(soft->range(handle)[0]) : buffers_.at(size_t(handle)).whole < 0 ? handle : buffers_[size_t(handle)].whole; }   // what it is a part of
    std::array<size_t, 3> range(int handle) const {   // the whole buffer, and which of its bytes these are
        if (soft) return soft->range(handle);
        const auto& b = buffers_.at(size_t(handle));
        return {size_t(whole(handle)), size_t(b.offset), size_t(b.offset + b.size)};
    }
    size_t alignment() const { return soft ? size_t(64) : size_t((std::max)(VkDeviceSize{4}, properties_.limits.minStorageBufferOffsetAlignment)); }

    void upload(int handle, const void* data, size_t n) {
        if (soft) return soft->upload(handle, data, n);
        transfer(handle, nullptr, data, n, true);
    }

    // A model's weights on their way to the card: `rows` rows of row_bytes, which `make` writes from row `first` on, `count` of them,
    // to where the card fetches them. make is called later, by several threads at once, so what it reads must stay until loaded(). Three
    // pieces take turns: one is made while the others are copied. Rows asked for one after another share a piece.
    // Before anything uses these buffers: loaded().
    using Make = std::function<void(void* to, size_t first, size_t count)>;
    void load(int handle, size_t row_bytes, size_t rows, Make make) {
        require_idle();
        const auto& target = buffers_.at(size_t(handle));
        if (!row_bytes || row_bytes > load_bytes || rows > target.size / row_bytes) throw std::invalid_argument("Weights that do not fit their Vulkan buffer");
        const auto shared = std::make_shared<Make>(std::move(make));
        for (size_t first = 0; first < rows;) {
            auto& l = loads_[load_at_];
            open_load(l);
            const size_t some = (std::min)((load_bytes - l.used) / row_bytes, rows - first);
            if (!some) { send_load(); continue; }
            l.copies.push_back({target.handle, {l.used, target.offset + first * row_bytes, some * row_bytes}});
            const size_t unit = (std::max)(size_t(1), (size_t(1) << 20) / row_bytes);   // about a megabyte for a thread at a time
            for (size_t i = 0; i < some; i += unit) l.work.push_back({shared, l.used + i * row_bytes, first + i, (std::min)(unit, some - i)});
            l.used += (some * row_bytes + 63) & ~size_t(63);
            first += some;
        }
    }
    void loaded() {   // all of it is on the card, and the memory it went through is given back
        if (soft) return;
        if (loads_[load_at_].used) send_load();
        for (auto& l : loads_) wait_load(l);
        close_loads();
    }

    void read(int handle, void* out, size_t n) {
        if (soft) return soft->read(handle, out, n);
        transfer(handle, out, nullptr, n, false);
    }

    // One buffer into another of at least its size, for saved states.
    void duplicate(int from, int to) {
        if (soft) return soft->duplicate(from, to);
        const auto& source = buffers_.at(static_cast<size_t>(from));
        const auto& target = buffers_.at(static_cast<size_t>(to));
        if (target.size < source.size) throw std::invalid_argument("The copy does not fit its buffer");
        begin();
        constexpr auto users = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        barrier(users, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        const VkBufferCopy copy{source.offset, target.offset, source.size};
        vkCmdCopyBuffer(command_, source.handle, target.handle, 1, &copy);
        barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, users,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        finish();
    }

    // Bytes from buffer to buffer, all in one submission. No stretch may write what another reads or writes.
    struct Stretch { int from; size_t from_at; int to; size_t to_at, bytes; };
    void copy(const std::vector<Stretch>& all) {
        if (soft) { for (const auto& s : all) soft->copy(s.from, s.from_at, s.to, s.to_at, s.bytes); return; }
        for (const auto& s : all) {
            const auto &a = buffers_.at(size_t(s.from)), &b = buffers_.at(size_t(s.to));
            if (!s.bytes || s.from_at + s.bytes > a.size || s.to_at + s.bytes > b.size) throw std::invalid_argument("A stretch lies outside its buffer");
        }
        if (all.empty()) return;
        begin();
        constexpr auto users = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        barrier(users, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        for (const auto& s : all) {
            const auto &a = buffers_[size_t(s.from)], &b = buffers_[size_t(s.to)];
            const VkBufferCopy one{a.offset + s.from_at, b.offset + s.to_at, s.bytes};
            vkCmdCopyBuffer(command_, a.handle, b.handle, 1, &one);
        }
        barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, users,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        finish();
    }
    // The memory of a buffer that no recorded command and no part uses. Its handle is not used again.
    void give_back(int handle) {
        if (soft) return soft->give_back(handle);
        require_idle();
        auto& b = buffers_.at(size_t(handle));
        if (b.shared) throw std::invalid_argument("A part has no memory of its own");
        destroy_buffer(b);
        b = {};
    }

    // most: tuples kept for good. Beyond them a set is made for every dispatch, and nothing can be recorded ahead.
    void reuse_descriptors(bool enable, size_t most = sets_per_pool) {
        if (soft) return;
        require_idle();
        reuse_descriptors_ = enable;
        kept_sets_ = std::max(kept_sets_, most);   // several users of a device: none lowers what another needs
    }

    int pipeline(const std::vector<uint32_t>& code) {
        if (soft) {
            const int id = soft->pipeline(code);
            if (size_t(id) >= programs.size()) { programs.resize(size_t(id) + 1, nullptr); launches.resize(size_t(id) + 1, 0); }
            programs[size_t(id)] = &code;
            return id;
        }
        require_usable();
        if (code.size() < 5 || code.front() != 0x07230203u) {
            throw std::invalid_argument("Vulkan compute pipeline needs SPIR-V words");
        }
        auto& result = pipelines_.emplace_back(VK_NULL_HANDLE);
        VkShaderModule shader = VK_NULL_HANDLE;
        try {
            auto module = info<VkShaderModuleCreateInfo>(VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
            module.codeSize = code.size() * sizeof(uint32_t);
            module.pCode = code.data();
            create_owned(vkCreateShaderModule, device_, module, shader, "vkCreateShaderModule");

            auto create = info<VkComputePipelineCreateInfo>(VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
            create.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            create.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            create.stage.module = shader;
            create.stage.pName = "main";
            create.layout = pipeline_layout_;
            check(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &create, nullptr, &result),
                  "vkCreateComputePipelines");
        } catch (...) {
            if (shader) vkDestroyShaderModule(device_, shader, nullptr);
            if (result) vkDestroyPipeline(device_, result, nullptr);
            pipelines_.pop_back();
            throw;
        }
        vkDestroyShaderModule(device_, shader, nullptr);
        // The embedded vectors have static lifetime. Keep names out of the hot path.
        programs.push_back(&code);
        launches.push_back(0);
        sequence_.push_back(0);
        return static_cast<int>(pipelines_.size() - 1);
    }
    std::vector<const std::vector<uint32_t>*> programs;
    std::vector<uint32_t> launches;

    // Request boundary only. All buffer allocations include transfer usage.
    // Never keep a recorded decode sequence across independent requests.
    void clear_request(const std::vector<int>& handles) {
        if (soft) return soft->clear(handles);
        begin();
        constexpr auto users=VK_PIPELINE_STAGE_TRANSFER_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        constexpr auto writes=VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_SHADER_WRITE_BIT;
        barrier(users,writes,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT);
        for(int id:handles) {
            const auto& target=buffers_.at(static_cast<size_t>(id));
            vkCmdFillBuffer(command_,target.handle,target.offset,target.shared?target.size:VK_WHOLE_SIZE,0);
        }
        barrier(VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,users,
                writes|VK_ACCESS_TRANSFER_READ_BIT|VK_ACCESS_SHADER_READ_BIT);
        finish();
    }

    void begin(bool reusable=false) {
        if (soft) { times_ms.clear(); soft_marks_.clear(); recording_ = true; return; }
        require_idle();
        decode_key_=pending_decode_=0;
        std::fill(sequence_.begin(),sequence_.end(),0u);
        times_ms.clear();
        mark_count_ = 0;
        dispatch_count_ = 0;
        check(vkResetCommandPool(device_, command_pool_, 0), "vkResetCommandPool");
        for (auto pool : descriptor_pools_) {
            check(vkResetDescriptorPool(device_, pool, 0), "vkResetDescriptorPool");
        }
        open_commands(reusable);
        recording_ = true;
    }

    // Cached only between consecutive, synchronous one-token submissions.
    // The existing 32 MiB staging allocation holds a 2-word result at byte 0
    // and a disjoint {token, position} input at byte 16. A fence protects
    // both ranges. Command and descriptor pool resets invalidate the cache.
    bool begin_decode(uint32_t key, int word, uint32_t token, uint32_t position,
                      std::array<uint32_t,2>& result) {
        require_idle();
        const auto& target=buffers_.at(static_cast<size_t>(word));
        const uint32_t input[2]={token,position};
        if(target.size<sizeof(input)) throw std::invalid_argument("decode_input");
        initialize_staging();
        constexpr size_t offset=16;
        std::memcpy(static_cast<unsigned char*>(mapped_)+offset,input,sizeof(input));
        if(!(staging_.flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            auto range=info<VkMappedMemoryRange>(VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE);
            range.memory=staging_.memory;
            range.size=VK_WHOLE_SIZE;
            check(vkFlushMappedMemoryRanges(device_,1,&range),"vkFlushMappedMemoryRanges");
        }
        if(key && decode_key_==key) {
            submit_commands(true);
            for(size_t i=0;i<sequence_.size();++i) launches[i]+=sequence_[i];
            copy_from_staging(result.data(),sizeof(result));
            return true;
        }
        begin(key!=0);
        const VkBufferCopy copy{offset,target.offset,sizeof(input)};
        // All earlier writes (notably K/V) remain visible on resubmission.
        barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT|VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT|VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT|VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT|VK_ACCESS_SHADER_READ_BIT|VK_ACCESS_SHADER_WRITE_BIT);
        vkCmdCopyBuffer(command_,staging_.handle,target.handle,1,&copy);
        barrier(VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT);
        pending_decode_=key;
        return false;
    }

    void run(int pipeline_handle, std::array<int, 6> binding, std::array<uint32_t, 16> push,
             uint32_t gx, uint32_t gy = 1, uint32_t gz = 1, bool finish_group = true) {
        require_recording();
        if (soft) {
            ++launches[size_t(pipeline_handle)];
            if (ahead_) soft_recordings_[size_t(opened_)].jobs.push_back({pipeline_handle, binding, push, gx, gy, gz, -1, 0});
            else soft->run(pipeline_handle, binding, push, gx, gy, gz);
            return;
        }
        const auto* max_groups = properties_.limits.maxComputeWorkGroupCount;
        if (!gx || !gy || !gz || gx > max_groups[0] || gy > max_groups[1] || gz > max_groups[2]) {
            throw std::invalid_argument("Vulkan dispatch dimensions are outside device limits");
        }
        bind_program(pipeline_handle, binding, push);
        vkCmdDispatch(command_, gx, gy, gz);
        ran(pipeline_handle, finish_group);
    }

    // As run(), with the numbers of groups (three words at `offset`) read when the card gets there, from a buffer that
    // alloc_args() made: a program can then call off the ones after it. args_ready() once it has written them.
    int alloc_args(size_t bytes) { return alloc(bytes, false, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT); }
    void run_indirect(int pipeline_handle, std::array<int, 6> binding, std::array<uint32_t, 16> push,
                      int args, size_t offset, bool finish_group = true) {
        require_recording();
        if (soft) {
            ++launches[size_t(pipeline_handle)];
            const SoftJob job{pipeline_handle, binding, push, 0, 0, 0, args, offset};
            if (ahead_) soft_recordings_[size_t(opened_)].jobs.push_back(job);
            else soft_run(job);
            return;
        }
        const auto& from = buffers_.at(static_cast<size_t>(args));
        if (offset % 4 || offset + 12 > from.size) throw std::invalid_argument("Vulkan dispatch arguments are outside their buffer");
        bind_program(pipeline_handle, binding, push);
        vkCmdDispatchIndirect(command_, from.handle, from.offset + offset);
        ran(pipeline_handle, finish_group);
    }
    void args_ready() {
        require_recording();
        if (soft) return;
        barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }

private:
    void bind_program(int pipeline_handle, const std::array<int, 6>& binding, const std::array<uint32_t, 16>& push) {
        VkPipeline selected = pipelines_.at(static_cast<size_t>(pipeline_handle));
        const VkDescriptorSet set = descriptor_set(binding);
        if (selected != bound_) vkCmdBindPipeline(command_, VK_PIPELINE_BIND_POINT_COMPUTE, bound_ = selected);
        vkCmdBindDescriptorSets(command_, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout_,
                               0, 1, &set, 0, nullptr);
        vkCmdPushConstants(command_, pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, push_bytes, push.data());
    }
    void ran(int pipeline_handle, bool finish_group) {
        ++launches[pipeline_handle];
        if(pending_decode_) ++sequence_[pipeline_handle];
        // The last dispatch orders ALL earlier independent siblings before
        // any consumer. Transfers and unrelated dispatches retain their fences.
        if (!finish_group) return;
        barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }

public:
    // What is recorded after this waits for the programs before it: for a caller that passes finish_group = false.
    void wait() {
        require_recording();
        if (soft) return;
        barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }

    void mark() {
        require_recording();
        if (soft) { soft_marks_.push_back(std::chrono::steady_clock::now()); return; }
        if (!timestamps) return;
        if (mark_count_ == query_capacity) {
            throw std::length_error("Too many Vulkan timestamp marks in one batch");
        }
        if (!queries_) {
            auto create = info<VkQueryPoolCreateInfo>(VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO);
            create.queryType = VK_QUERY_TYPE_TIMESTAMP;
            create.queryCount = query_capacity;
            create_owned(vkCreateQueryPool, device_, create, queries_, "vkCreateQueryPool");
        }
        if (!mark_count_) vkCmdResetQueryPool(command_, queries_, 0, query_capacity);
        vkCmdWriteTimestamp(command_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries_, mark_count_++);
    }

    void finish() {
        require_recording();
        recording_ = false;
        if (soft) {   // a program has run when run() returns, so the marks are the processor's own clock
            for (size_t i = 1; i < soft_marks_.size(); ++i) times_ms.push_back(std::chrono::duration<double, std::milli>(soft_marks_[i] - soft_marks_[i - 1]).count());
            return;
        }
        submit_commands();
        if (mark_count_ < 2) return;

        std::vector<uint64_t> ticks(mark_count_);
        check(vkGetQueryPoolResults(device_, queries_, 0, mark_count_, ticks.size() * sizeof(uint64_t),
                                    ticks.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT),
              "vkGetQueryPoolResults");
        const uint64_t mask = timestamp_bits_ == 64
            ? (std::numeric_limits<uint64_t>::max)()
            : (uint64_t{1} << timestamp_bits_) - 1;
        times_ms.resize(mark_count_ - 1);
        for (size_t i = 1; i < ticks.size(); ++i) {
            times_ms[i - 1] = static_cast<double>((ticks[i] - ticks[i - 1]) & mask) *
                              properties_.limits.timestampPeriod / 1e6;
        }
    }

    void finish_read(int handle, void* dst, size_t bytes) {
        require_recording();
        if (soft) { finish(); if (bytes) soft->read(handle, dst, bytes); return; }
        const auto& target = buffers_.at(static_cast<size_t>(handle));
        if (bytes > target.size || (bytes && !dst)) {
            throw std::invalid_argument("Invalid Vulkan buffer transfer range or pointer");
        }
        // The ordinary transfer path stages larger outputs one chunk at a time.
        if (!bytes || bytes > staging_bytes) {
            finish();
            read(handle, dst, bytes);
            return;
        }
        initialize_staging();
        record_read(target.handle, target.offset, bytes);
        finish();
        copy_from_staging(dst, bytes);
        decode_key_=pending_decode_;
        pending_decode_=0;
    }

    // Recording ahead. What a word is does not change the commands that read it, only where it stands, so the next word's commands
    // can be recorded while the card works on this one. Two recordings exist for that: one in flight, one being written or waiting.
    // The third is a drafter's, which runs while the next word's commands are written; then come its next ones, by how many words
    // hold, and the model's next steps of other sizes and places than the likeliest.
    // Inputs are copied from mapped memory by the commands themselves; the caller fills that memory just before launch().
    static constexpr size_t drafter_recordings = 5, more_recordings = 8, recordings = 2 + drafter_recordings + more_recordings;
    void open(int which) {
        require_usable();
        if (recording_ || which == flying_) throw std::logic_error("This Vulkan recording is in use");
        if (soft) {   // the jobs are noted, and run when launch() has the inputs
            auto& r = soft_recordings_.at(size_t(which));
            r = {};
            if (soft_input_.empty()) soft_input_.resize(input_bytes);
            ahead_ = recording_ = true;
            opened_ = which;
            return;
        }
        auto& r = recordings_.at(size_t(which));
        if (!r.pool) {
            auto pool = info<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
            pool.queueFamilyIndex = family_;
            create_owned(vkCreateCommandPool, device_, pool, r.pool, "vkCreateCommandPool");
            auto allocate = info<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
            allocate.commandPool = r.pool;
            allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            allocate.commandBufferCount = 2;
            std::array<VkCommandBuffer, 2> both{};
            check(vkAllocateCommandBuffers(device_, &allocate, both.data()), "vkAllocateCommandBuffers");
            r.commands = both[0];
            r.head = both[1];
        }
        initialize_staging();
        if (!input_) {
            require_allocation_capacity();
            create_buffer(inputs_, input_bytes, transfer_usage, true);
            void* mapped = nullptr;
            check(vkMapMemory(device_, inputs_.memory, 0, VK_WHOLE_SIZE, 0, &mapped), "vkMapMemory");
            input_ = static_cast<unsigned char*>(mapped);
        }
        check(vkResetCommandPool(device_, r.pool, 0), "vkResetCommandPool");
        std::swap(command_, r.commands);   // back in close()
        ahead_ = true;
        opened_ = which;
        r.used = 0;
        r.written = r.parted = false;
        try { open_commands(); } catch (...) { std::swap(command_, r.commands); ahead_ = false; opened_ = -1; throw; }
        recording_ = true;
        // Everything an earlier submission wrote is there for this one.
        barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        if (!timestamps) return;
        if (!clock_) {
            auto create = info<VkQueryPoolCreateInfo>(VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO);
            create.queryType = VK_QUERY_TYPE_TIMESTAMP;
            create.queryCount = 2 * uint32_t(recordings_.size());
            create_owned(vkCreateQueryPool, device_, create, clock_, "vkCreateQueryPool");
        }
        vkCmdResetQueryPool(command_, clock_, 2 * uint32_t(which), 2);
        vkCmdWriteTimestamp(command_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, clock_, 2 * uint32_t(which));
    }
    // The next `bytes` of the mapped input go into this buffer. Returns where in the input they are.
    size_t take_input(int handle, size_t bytes) {
        require_recording();
        if (soft) {
            auto& r = soft_recordings_[size_t(opened_)];
            if (!ahead_ || r.used + bytes > input_bytes) throw std::invalid_argument("The input does not fit a recording");
            const size_t at = r.used;
            r.inputs.push_back({handle, bytes, at, r.parted});
            r.used += (bytes + 15) & ~size_t{15};
            return at;
        }
        const auto& target = buffers_.at(size_t(handle));
        auto& r = recordings_[size_t(opened_)];
        if (!ahead_ || bytes > target.size || r.used + bytes > input_bytes) throw std::invalid_argument("The input does not fit a Vulkan recording");
        const size_t at = r.used;
        const VkBufferCopy copy{at, target.offset, bytes};
        vkCmdCopyBuffer(command_, inputs_.handle, target.handle, 1, &copy);
        r.used += (bytes + 15) & ~size_t{15};
        return at;
    }
    // What was recorded so far may run while the caller still fetches inputs that only the rest needs: launch() starts it, follow() the rest.
    void part() {
        require_recording();
        if (soft) {
            auto& r = soft_recordings_[size_t(opened_)];
            if (!ahead_ || r.parted) throw std::logic_error("A recording has two parts at most");
            r.parted = true;
            r.head = r.jobs.size();
            return;
        }
        auto& r = recordings_[size_t(opened_)];
        if (!ahead_ || r.parted) throw std::logic_error("A Vulkan recording has two parts at most");
        check(vkEndCommandBuffer(command_), "vkEndCommandBuffer");
        std::swap(command_, r.head);
        r.parted = true;
        open_commands();
    }
    void inputs_taken() {   // before the first program that reads them
        if (soft) return;
        barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }
    void close(int answer, size_t bytes) {   // the answer is copied where await() finds it
        require_recording();
        if (soft) {
            auto& r = soft_recordings_[size_t(opened_)];
            if (!ahead_) throw std::invalid_argument("No recording is open");
            r.answer = answer; r.answer_bytes = bytes; r.written = true;
            recording_ = ahead_ = false;
            opened_ = -1;
            return;
        }
        const auto& target = buffers_.at(size_t(answer));
        if (!ahead_ || bytes > target.size || bytes > staging_bytes) throw std::invalid_argument("The answer does not fit a Vulkan recording");
        record_read(target.handle, target.offset, bytes);
        if (timestamps) vkCmdWriteTimestamp(command_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, clock_, 2 * uint32_t(opened_) + 1);
        check(vkEndCommandBuffer(command_), "vkEndCommandBuffer");
        std::swap(command_, recordings_[size_t(opened_)].commands);
        recordings_[size_t(opened_)].written = true;
        recording_ = ahead_ = false;
        opened_ = -1;
    }
    // Stretches of commands that are kept. A step at another place differs from the last in a few programs only, and giving the
    // rest to the driver again is most of what writing a step down costs. keep_open() to keep_close(): the run() calls between go
    // into a stretch, which is also made part of the recording that is open; replay(stretch) makes it part of a later one. A stretch
    // holds only what run() writes, and what it binds must stay as it is: the caller keeps a stretch only for the same programs,
    // buffers, numbers and waits. forget_kept() when nothing flies and nothing is recorded.
    // A stretch binds descriptor sets, and it outlives the recording it was made in. That holds because a recording made ahead takes
    // its sets only from persistent_sets_, whose pools are never reset (descriptor_set() throws when they are full), and because
    // begin() resets command_pool_ and not kept_pool_. Whoever lets such recordings use the sets that are reset must forget the
    // stretches there too: nothing would say so otherwise.
    // replay() does not count launches[] or sequence_[]: what reads those sees only the programs written job by job.
    int keep_open() {
        require_recording();
        if (soft) throw std::logic_error("The processor keeps no stretches");
        if (!ahead_ || keeping_ >= 0) throw std::logic_error("No Vulkan recording to keep a stretch of, or one is being kept");
        if (!kept_pool_) {
            auto pool = info<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
            pool.queueFamilyIndex = family_;
            create_owned(vkCreateCommandPool, device_, pool, kept_pool_, "vkCreateCommandPool");
        }
        auto allocate = info<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
        allocate.commandPool = kept_pool_;
        allocate.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
        allocate.commandBufferCount = 1;
        VkCommandBuffer stretch = VK_NULL_HANDLE;
        check(vkAllocateCommandBuffers(device_, &allocate, &stretch), "vkAllocateCommandBuffers");
        kept_.push_back(stretch);
        auto inherit = info<VkCommandBufferInheritanceInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO);
        auto begin = info<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
        begin.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;   // in the recording that flies and in the one written for after it
        begin.pInheritanceInfo = &inherit;
        check(vkBeginCommandBuffer(stretch, &begin), "vkBeginCommandBuffer");
        std::swap(command_, kept_.back());   // back in keep_close()
        bound_ = VK_NULL_HANDLE;
        keeping_ = int(kept_.size()) - 1;
        return keeping_;
    }
    void keep_close() {
        if (keeping_ < 0) throw std::logic_error("No stretch of a Vulkan recording is being kept");
        const VkResult ended = vkEndCommandBuffer(command_);
        std::swap(command_, kept_[size_t(keeping_)]);
        const int which = keeping_;
        keeping_ = -1;
        check(ended, "vkEndCommandBuffer");
        replay(which);
    }
    void replay(int stretch) {
        require_recording();
        if (!ahead_ || keeping_ >= 0) throw std::logic_error("A kept stretch goes into a Vulkan recording that is open, and not into another stretch");
        vkCmdExecuteCommands(command_, 1, &kept_.at(size_t(stretch)));
        bound_ = VK_NULL_HANDLE;   // what a stretch bound does not hold after it
    }
    size_t kept() const { return kept_.size(); }
    bool recording_ahead() const { return recording_ && ahead_; }
    size_t kept_era() const { return kept_era_; }   // changes when all stretches are forgotten: who remembers one must forget it too
    void forget_kept() {
        if (soft) { ++kept_era_; return; }
        if (recording_ || flying_ >= 0 || keeping_ >= 0) throw std::logic_error("Kept stretches are in use");
        if (!kept_.empty()) vkFreeCommandBuffers(device_, kept_pool_, uint32_t(kept_.size()), kept_.data());
        kept_.clear();
        ++kept_era_;
    }
    unsigned char* input(size_t at) { return soft ? soft_input_.data() + at : input_ + at; }
    void launch(int which) {
        require_usable();
        if (flying_ >= 0) throw std::logic_error("A Vulkan recording is already running");
        if (soft) {   // the processor has run the recording when this returns, or its first part
            auto& r = soft_recordings_.at(size_t(which));
            if (!r.written || which == opened_) throw std::logic_error("This recording is not finished, or has run already");
            r.written = false;
            soft_began_ = std::chrono::steady_clock::now();
            flying_ = which;
            half_ = r.parted;
            soft_part(r, false);
            if (!half_) soft_part(r, true);
            return;
        }
        auto& r = recordings_.at(size_t(which));
        if (!r.written || which == opened_) throw std::logic_error("This Vulkan recording is not finished, or has run already");
        r.written = false;
        decode_key_ = pending_decode_ = 0;
        check(vkResetFences(device_, 1, &fence_), "vkResetFences");
        submit_recorded(r.parted ? r.head : r.commands, r.parted ? VK_NULL_HANDLE : fence_);
        flying_ = which;
        half_ = r.parted;
    }
    void follow() {   // the second part, when its inputs are in place
        if (!half_) throw std::logic_error("No second part of a Vulkan recording waits");
        if (soft) { half_ = false; soft_part(soft_recordings_[size_t(flying_)], true); return; }
        submit_recorded(recordings_[size_t(flying_)].commands, fence_);
        half_ = false;
    }
    void submit_recorded(VkCommandBuffer commands, VkFence fence) {
        if (!(inputs_.flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            auto range = info<VkMappedMemoryRange>(VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE);
            range.memory = inputs_.memory;
            range.size = VK_WHOLE_SIZE;
            check(vkFlushMappedMemoryRanges(device_, 1, &range), "vkFlushMappedMemoryRanges");
        }
        auto submit = info<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &commands;
        try { check(vkQueueSubmit(queue_, 1, &submit, fence), "vkQueueSubmit"); } catch (...) { broken_ = true; throw; }
    }
    // After an error: what was being recorded is dropped, what runs is waited for, and the device takes work again. What the programs
    // had written by then stays, so the caller starts over from data it knows.
    void abandon() noexcept {
        if (soft) { flying_ = opened_ = -1; half_ = recording_ = ahead_ = false; return; }
        if (flying_ >= 0) {
            if ((half_ ? vkQueueWaitIdle(queue_) : vkWaitForFences(device_, 1, &fence_, VK_TRUE, (std::numeric_limits<uint64_t>::max)())) != VK_SUCCESS) broken_ = true;
            half_ = false;
            flying_ = -1;
        }
        if (keeping_ >= 0) { std::swap(command_, kept_[size_t(keeping_)]); keeping_ = -1; }   // its handle stays and is never replayed: the caller forgets what it kept
        if (ahead_) std::swap(command_, recordings_[size_t(opened_)].commands);
        recording_ = ahead_ = false;
        opened_ = -1;
        decode_key_ = pending_decode_ = 0;
    }
    bool usable() const { return !broken_; }
    void await(void* out, size_t bytes) {
        if (flying_ < 0 || half_ || recording_) throw std::logic_error("No Vulkan recording is running");
        if (soft) {
            const auto& r = soft_recordings_[size_t(flying_)];
            flying_ = -1;
            if (bytes > r.said.size()) throw std::invalid_argument("More is awaited than the recording's answer holds");
            std::memcpy(out, r.said.data(), bytes);
            return;
        }
        try { check(vkWaitForFences(device_, 1, &fence_, VK_TRUE, (std::numeric_limits<uint64_t>::max)()), "vkWaitForFences"); } catch (...) { broken_ = true; throw; }
        const int which = flying_;
        flying_ = -1;
        if (timestamps) {
            std::array<uint64_t, 2> ticks{};
            check(vkGetQueryPoolResults(device_, clock_, 2 * uint32_t(which), 2, sizeof ticks, ticks.data(), sizeof(uint64_t),
                                        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "vkGetQueryPoolResults");
            const uint64_t mask = timestamp_bits_ >= 64 ? ~uint64_t{0} : (uint64_t{1} << timestamp_bits_) - 1;
            flown_ms = double((ticks[1] - ticks[0]) & mask) * properties_.limits.timestampPeriod / 1e6;
        }
        copy_from_staging(out, bytes);
    }
    bool landed() const {   // has the card done what was launched? Asks, does not wait
        return flying_ < 0 || soft || (!half_ && vkGetFenceStatus(device_, fence_) == VK_SUCCESS);
    }
    double flown_ms = 0;   // how long the card worked on the recording that was awaited last
    std::vector<std::chrono::steady_clock::time_point> soft_marks_;

private:
    // A recording of the processor's: the jobs as given, what the caller will have put into the input before launch(), and the
    // answer as it was when the jobs had run.
    struct SoftJob { int id; std::array<int, 6> b; std::array<uint32_t, 16> push; uint32_t gx, gy, gz; int args; size_t offset; };
    struct SoftInput { int handle; size_t bytes, at; bool second; };
    struct SoftRecording { std::vector<SoftJob> jobs; std::vector<SoftInput> inputs; size_t used = 0, head = 0, answer_bytes = 0; int answer = -1; bool written = false, parted = false; std::vector<unsigned char> said; };
    std::array<SoftRecording, recordings> soft_recordings_{};
    std::vector<unsigned char> soft_input_;
    std::chrono::steady_clock::time_point soft_began_{};
    void soft_run(const SoftJob& job) {
        if (job.args < 0) { soft->run(job.id, job.b, job.push, job.gx, job.gy, job.gz); return; }
        uint32_t groups[3];   // as a card reads them when it gets there: a program before this one may have set them to nothing
        soft->read_at(job.args, job.offset, groups, sizeof groups);
        if (groups[0] && groups[1] && groups[2]) soft->run(job.id, job.b, job.push, groups[0], groups[1], groups[2]);
    }
    void soft_part(SoftRecording& r, bool second) {
        for (const auto& in : r.inputs) if (in.second == (second && r.parted)) soft->upload(in.handle, soft_input_.data() + in.at, in.bytes);
        const size_t from = second && r.parted ? r.head : 0, to = !second && r.parted ? r.head : r.jobs.size();
        if (second || !r.parted) {
            for (size_t i = from; i < to; ++i) soft_run(r.jobs[i]);
            r.said.resize(r.answer_bytes);
            if (r.answer_bytes) soft->read(r.answer, r.said.data(), r.answer_bytes);
            flown_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - soft_began_).count();
        } else for (size_t i = from; i < to; ++i) soft_run(r.jobs[i]);
    }
public:

private:
    static constexpr size_t input_bytes = 4 * 1024 * 1024;
    struct Recording { VkCommandPool pool = VK_NULL_HANDLE; VkCommandBuffer commands = VK_NULL_HANDLE, head = VK_NULL_HANDLE; size_t used = 0; bool written = false, parted = false; };
    std::array<Recording, recordings> recordings_{};
    VkCommandPool kept_pool_ = VK_NULL_HANDLE;
    std::vector<VkCommandBuffer> kept_;
    int keeping_ = -1;
    size_t kept_era_ = 0;
    int flying_ = -1, opened_ = -1;
    bool half_ = false;   // of the flying recording only the first part was submitted
    VkQueryPool clock_ = VK_NULL_HANDLE;
    bool ahead_ = false;
    uint32_t family_ = 0;
    unsigned char* input_ = nullptr;
    static constexpr uint32_t binding_count = 6;
    static constexpr uint32_t push_bytes = 16 * sizeof(uint32_t);
    static constexpr uint32_t sets_per_pool = 1024;
    static constexpr uint32_t query_capacity = 8192;
    static constexpr size_t staging_bytes = 32 * 1024 * 1024;
    static constexpr VkBufferUsageFlags transfer_usage =
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    struct Buffer {
        VkBuffer handle = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkDeviceSize size = 0;
        VkMemoryPropertyFlags flags = 0;
        VkDeviceSize offset = 0;
        int whole = -1;
        bool shared = false;   // a part of another buffer
    };
    static constexpr size_t load_bytes = 64 * 1024 * 1024;
    struct Work { std::shared_ptr<Make> make; size_t at, first, count; };
    struct Load {
        Buffer memory;
        void* mapped = nullptr;
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer commands = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        bool flying = false;
        size_t used = 0;
        std::vector<std::pair<VkBuffer, VkBufferCopy>> copies;
        std::vector<Work> work;
    };
    std::array<Load, 3> loads_;
    size_t load_at_ = 0;

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties properties_{};
    VkPhysicalDeviceMemoryProperties memory_{};
    VkDeviceSize max_allocation_size_ = 0;
    uint32_t local_heap_ = VK_MAX_MEMORY_HEAPS;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkCommandPool command_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer command_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptor_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;
    VkQueryPool queries_ = VK_NULL_HANDLE;
    std::vector<VkDescriptorPool> descriptor_pools_;
    std::vector<VkDescriptorPool> persistent_pools_;
    size_t kept_sets_ = sets_per_pool;
    size_t parts_ = 0;
    struct BindingHash {
        size_t operator()(const std::array<int, binding_count>& b) const {
            uint64_t h = 0;
            for (const int v : b) h = (h ^ uint32_t(v)) * 0x9e3779b97f4a7c15ull, h ^= h >> 32;
            return size_t(h);
        }
    };
    std::unordered_map<std::array<int, binding_count>, VkDescriptorSet, BindingHash> persistent_sets_;
    std::vector<VkPipeline> pipelines_;
    VkPipeline bound_ = VK_NULL_HANDLE;   // in the commands being recorded
    std::vector<uint32_t> sequence_;
    std::vector<Buffer> buffers_;
    Buffer staging_;
    Buffer inputs_;
    void* mapped_ = nullptr;
    size_t dispatch_count_ = 0;
    uint32_t mark_count_ = 0;
    uint32_t timestamp_bits_ = 0;
    bool reuse_descriptors_ = false;
    bool recording_ = false;
    uint32_t decode_key_ = 0, pending_decode_ = 0;
    bool broken_ = false;

    template <typename T>
    static T info(VkStructureType type) {
        T value{};
        value.sType = type;
        return value;
    }

    static void check(VkResult result, const char* operation) {
        if (result != VK_SUCCESS) {
            throw std::runtime_error(std::string(operation) + " failed with VkResult " +
                                     std::to_string(static_cast<int>(result)));
        }
    }

    // Failed Vulkan calls can overwrite their output. Only retain successful handles.
    template <typename Create, typename Owner, typename Info, typename Handle>
    static void create_owned(Create call, Owner owner, const Info& create, Handle& out,
                             const char* operation) {
        Handle handle{};
        check(call(owner, &create, nullptr, &handle), operation);
        out = handle;
    }

    template <typename T, typename Enumerate>
    static std::vector<T> enumerate(Enumerate call, const char* operation, const T& initial = {}) {
        for (;;) {
            uint32_t count = 0;
            check(call(&count, nullptr), operation);
            if (!count) return {};
            std::vector<T> items(count, initial);
            VkResult result = call(&count, items.data());
            if (result == VK_INCOMPLETE) continue;
            check(result, operation);
            items.resize(count);
            return items;
        }
    }

    void initialize(int index) {
        if (index < 0) throw std::invalid_argument("Vulkan GPU index must be nonnegative");
        uint32_t loader_version = VK_API_VERSION_1_0;
        const auto get_instance_version = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
            vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));
        if (get_instance_version) check(get_instance_version(&loader_version), "vkEnumerateInstanceVersion");
        if (loader_version < VK_API_VERSION_1_1) {
            throw std::runtime_error("Istos requires a Vulkan 1.1 or newer loader");
        }
        auto application = info<VkApplicationInfo>(VK_STRUCTURE_TYPE_APPLICATION_INFO);
        application.pApplicationName = "Istos compute";
        application.apiVersion = loader_version >= VK_API_VERSION_1_2 ? VK_API_VERSION_1_2 : VK_API_VERSION_1_1;
        auto create = info<VkInstanceCreateInfo>(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
        create.pApplicationInfo = &application;
        VkInstance instance = VK_NULL_HANDLE;
        check(vkCreateInstance(&create, nullptr, &instance), "vkCreateInstance");
        instance_ = instance;

        const auto devices = enumerate<VkPhysicalDevice>(
            [this](uint32_t* count, VkPhysicalDevice* out) {
                return vkEnumeratePhysicalDevices(instance_, count, out);
            }, "vkEnumeratePhysicalDevices");
        for (auto candidate : devices) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(candidate, &props);
            if (props.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
                props.deviceType != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) continue;
            if (index-- == 0) {
                physical_ = candidate;
                break;
            }
        }
        if (!physical_) throw std::runtime_error("Vulkan hardware GPU index is unavailable");
        vkGetPhysicalDeviceProperties(physical_, &properties_);
        if (properties_.apiVersion < VK_API_VERSION_1_1) {
            throw std::runtime_error("Selected GPU needs Vulkan 1.1");
        }

        auto maintenance = info<VkPhysicalDeviceMaintenance3Properties>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES);
        auto subgroup = info<VkPhysicalDeviceSubgroupProperties>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES);
        auto props = info<VkPhysicalDeviceProperties2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2);
        props.pNext = &subgroup;
        subgroup.pNext = &maintenance;
        vkGetPhysicalDeviceProperties2(physical_, &props);
        name = properties_.deviceName;
        max_storage_buffer_range = properties_.limits.maxStorageBufferRange;
        max_allocation_size_ = maintenance.maxMemoryAllocationSize;
        subgroup_size = subgroup.subgroupSize;
        constexpr VkSubgroupFeatureFlags subgroup_features =
            VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
        arithmetic = (subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                     (subgroup.supportedOperations & subgroup_features) == subgroup_features;
        shuffle = arithmetic && (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT);
        clustered = arithmetic && (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_CLUSTERED_BIT);
        const auto& limits = properties_.limits;
        shared_bytes = limits.maxComputeSharedMemorySize;
        max_lanes = (std::min)(limits.maxComputeWorkGroupSize[0], limits.maxComputeWorkGroupInvocations);
        if (limits.maxPerStageDescriptorStorageBuffers < binding_count ||
            limits.maxDescriptorSetStorageBuffers < binding_count ||
            limits.maxPushConstantsSize < push_bytes) {
            throw std::runtime_error("Vulkan GPU lacks six storage bindings or 64-byte push constants");
        }
        const auto extensions = enumerate<VkExtensionProperties>(
            [this](uint32_t* count, VkExtensionProperties* out) {
                return vkEnumerateDeviceExtensionProperties(physical_, nullptr, count, out);
            }, "vkEnumerateDeviceExtensionProperties");
        initialize_memory_budget(extensions);

        uint32_t queue_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical_, &queue_count, nullptr);
        std::vector<VkQueueFamilyProperties> families(queue_count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical_, &queue_count, families.data());
        uint32_t family = 0;
        for (; family < queue_count; ++family) {
            if (families[family].queueCount && (families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) break;
        }
        if (family == queue_count) throw std::runtime_error("Selected Vulkan GPU has no compute queue");
        timestamp_bits_ = families[family].timestampValidBits;
        timestamps = timestamp_bits_ != 0 && limits.timestampPeriod > 0;

        family_ = family;
        const float priority = 1.0f;
        auto queue = info<VkDeviceQueueCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
        queue.queueFamilyIndex = family;
        queue.queueCount = 1;
        queue.pQueuePriorities = &priority;
        auto logical = info<VkDeviceCreateInfo>(VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
        logical.queueCreateInfoCount = 1;
        logical.pQueueCreateInfos = &queue;
        const char* coop_extension = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
        const char* dot_extension = VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME;
        std::array<const char*, 2> enabled_extensions{};
        auto enabled_11 = info<VkPhysicalDeviceVulkan11Features>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES);
        auto enabled_12 = info<VkPhysicalDeviceVulkan12Features>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
        auto enabled_coop = info<VkPhysicalDeviceCooperativeMatrixFeaturesKHR>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR);
        auto enabled_dot = info<VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR);
        if (application.apiVersion >= VK_API_VERSION_1_2 && properties_.apiVersion >= VK_API_VERSION_1_2) {
            auto available = info<VkPhysicalDeviceFeatures2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
            auto available_12 = enabled_12;
            auto available_coop = enabled_coop;
            auto available_dot = enabled_dot;
            auto available_11 = enabled_11;
            available.pNext = &available_11;
            available_11.pNext = &available_12;
            if (advertises(extensions, dot_extension)) {
                available_12.pNext = &available_dot;
            }
            if (arithmetic && subgroup_size == 32 && advertises(extensions, coop_extension)) {
                available_coop.pNext = available_12.pNext;
                available_12.pNext = &available_coop;
            }
            vkGetPhysicalDeviceFeatures2(physical_, &available);
            half = available_12.shaderFloat16 != VK_FALSE;
            if (half) {
                enabled_12.shaderFloat16 = VK_TRUE;
                logical.pNext = &enabled_12;
            }
            // Signed dot products on packed 32-bit operands need no Int8 capability.
            intDot = available_dot.shaderIntegerDotProduct != VK_FALSE;
            if (intDot) {
                auto dot_properties = info<VkPhysicalDeviceShaderIntegerDotProductPropertiesKHR>(
                    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES_KHR);
                auto dot_props = info<VkPhysicalDeviceProperties2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2);
                dot_props.pNext = &dot_properties;
                vkGetPhysicalDeviceProperties2(physical_, &dot_props);
                intDotPackedSignedAccelerated = dot_properties.integerDotProduct4x8BitPackedSignedAccelerated != VK_FALSE;
                enabled_dot.shaderIntegerDotProduct = VK_TRUE;
                enabled_12.pNext = &enabled_dot;
                logical.pNext = &enabled_12;
                enabled_extensions[logical.enabledExtensionCount++] = dot_extension;
            }
            // CooperativeMatrixKHR shaders declare the VulkanMemoryModel capability.
            if (available_12.vulkanMemoryModel && available_coop.cooperativeMatrix &&
                (half || available_12.shaderInt8)) {
                query_coop_shapes(half, available_12.shaderInt8 != VK_FALSE);
            }
            shaderInt8 = coopInt16 || coopInt8;
            if (coop16 || coop8 || shaderInt8) {
                logical.pNext = &enabled_12;
                enabled_12.shaderInt8 = shaderInt8 ? VK_TRUE : VK_FALSE;
                enabled_12.vulkanMemoryModel = VK_TRUE;
                enabled_coop.pNext = enabled_12.pNext;
                enabled_12.pNext = &enabled_coop;
                enabled_coop.cooperativeMatrix = VK_TRUE;
                enabled_extensions[logical.enabledExtensionCount++] = coop_extension;
            }
            storage16 = available_11.storageBuffer16BitAccess != VK_FALSE;
            if (storage16) {
                enabled_11.storageBuffer16BitAccess = VK_TRUE;
                enabled_11.pNext = const_cast<void*>(logical.pNext);
                logical.pNext = &enabled_11;
            }
        }
        logical.ppEnabledExtensionNames = enabled_extensions.data();
        create_owned(vkCreateDevice, physical_, logical, device_, "vkCreateDevice");
        vkGetDeviceQueue(device_, family, 0, &queue_);

        auto pool = info<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
        pool.queueFamilyIndex = family;
        create_owned(vkCreateCommandPool, device_, pool, command_pool_, "vkCreateCommandPool");
        auto allocate = info<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
        allocate.commandPool = command_pool_;
        allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocate.commandBufferCount = 1;
        check(vkAllocateCommandBuffers(device_, &allocate, &command_), "vkAllocateCommandBuffers");
        auto fence = info<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
        create_owned(vkCreateFence, device_, fence, fence_, "vkCreateFence");

        std::array<VkDescriptorSetLayoutBinding, binding_count> bindings{};
        for (uint32_t i = 0; i < binding_count; ++i) {
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        auto descriptor = info<VkDescriptorSetLayoutCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO);
        descriptor.bindingCount = binding_count;
        descriptor.pBindings = bindings.data();
        create_owned(vkCreateDescriptorSetLayout, device_, descriptor, descriptor_layout_,
                     "vkCreateDescriptorSetLayout");
        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
        auto layout = info<VkPipelineLayoutCreateInfo>(VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
        layout.setLayoutCount = 1;
        layout.pSetLayouts = &descriptor_layout_;
        layout.pushConstantRangeCount = 1;
        layout.pPushConstantRanges = &push;
        create_owned(vkCreatePipelineLayout, device_, layout, pipeline_layout_, "vkCreatePipelineLayout");
    }

    static bool advertises(const std::vector<VkExtensionProperties>& extensions, const char* name) {
        return std::any_of(extensions.begin(), extensions.end(), [name](const VkExtensionProperties& extension) {
            return std::strcmp(extension.extensionName, name) == 0;
        });
    }

    void query_coop_shapes(bool allow_float, bool allow_int) {
        auto cooperative = info<VkPhysicalDeviceCooperativeMatrixPropertiesKHR>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR);
        auto properties = info<VkPhysicalDeviceProperties2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2);
        properties.pNext = &cooperative;
        vkGetPhysicalDeviceProperties2(physical_, &properties);
        if (!(cooperative.cooperativeMatrixSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT)) return;

        const auto get_matrices = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
            vkGetInstanceProcAddr(instance_, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
        if (!get_matrices) return;
        const auto matrices = enumerate<VkCooperativeMatrixPropertiesKHR>(
            [this, get_matrices](uint32_t* count, VkCooperativeMatrixPropertiesKHR* out) {
                return get_matrices(physical_, count, out);
            }, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR",
            info<VkCooperativeMatrixPropertiesKHR>(VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR));
        for (const auto& matrix : matrices) {
            if (matrix.scope != VK_SCOPE_SUBGROUP_KHR || matrix.MSize != 16 ||
                (matrix.NSize != 8 && matrix.NSize != 16)) continue;
            if (allow_float && matrix.KSize == 16 && !matrix.saturatingAccumulation &&
                matrix.AType == VK_COMPONENT_TYPE_FLOAT16_KHR && matrix.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                matrix.CType == VK_COMPONENT_TYPE_FLOAT32_KHR && matrix.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR) {
                if (matrix.NSize == 16) coop16 = true;
                if (matrix.NSize == 8) coop8 = true;
            }
            if (allow_int && (matrix.KSize==16 || matrix.KSize==32) &&
                matrix.AType == VK_COMPONENT_TYPE_SINT8_KHR && matrix.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                matrix.CType == VK_COMPONENT_TYPE_SINT32_KHR && matrix.ResultType == VK_COMPONENT_TYPE_SINT32_KHR) {
                // Prefer an unpadded K, then 16 columns, then non-saturating.
                // Each product starts at zero with only 16 contributing terms.
                auto rank=[](uint32_t k,uint32_t n,bool sat){
                    return 4*(k==16)+2*(n==16)+!sat;
                };
                const bool sat=matrix.saturatingAccumulation!=VK_FALSE;
                if(intDepth && rank(intDepth,coopInt16?16:8,intSaturating)>=
                               rank(matrix.KSize,matrix.NSize,sat)) continue;
                coopInt16 = matrix.NSize==16;
                coopInt8 = matrix.NSize==8;
                intDepth = matrix.KSize;
                intSaturating = sat;
            }
        }
    }

    void initialize_memory_budget(const std::vector<VkExtensionProperties>& extensions) {
        if (!advertises(extensions, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) {
            throw std::runtime_error("Selected Vulkan GPU lacks VK_EXT_memory_budget");
        }
        auto budget = info<VkPhysicalDeviceMemoryBudgetPropertiesEXT>(
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT);
        auto properties = info<VkPhysicalDeviceMemoryProperties2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2);
        properties.pNext = &budget;
        vkGetPhysicalDeviceMemoryProperties2(physical_, &properties);
        memory_ = properties.memoryProperties;
        VkDeviceSize largest = 0;
        for (uint32_t i = 0; i < memory_.memoryHeapCount; ++i) {
            const auto& heap = memory_.memoryHeaps[i];
            if ((heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && heap.size > largest) {
                local_heap_ = i;
                largest = heap.size;
            }
        }
        if (local_heap_ == VK_MAX_MEMORY_HEAPS || !budget.heapBudget[local_heap_]) {
            throw std::runtime_error("Selected Vulkan GPU has no usable device-local budget");
        }
        const auto ceiling = budget.heapBudget[local_heap_];
        const auto usage = budget.heapUsage[local_heap_];
        free_bytes = ceiling > usage ? ceiling - usage : 0;
        // On Windows the budget leaves out what other programs hold on the card. A model placed by it would spill into system memory.
        auto id = info<VkPhysicalDeviceIDProperties>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES);
        auto device = info<VkPhysicalDeviceProperties2>(VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2);
        device.pNext = &id;
        vkGetPhysicalDeviceProperties2(physical_, &device);
        if (id.deviceLUIDValid && device.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            const uint64_t used = card_in_use(id.deviceLUID);
            if (used) free_bytes = std::min<uint64_t>(free_bytes, largest > used ? largest - used : 0);
        }
    }

    uint32_t memory_type(uint32_t choices, bool host) const {
        int best_score = -1;
        uint32_t best = 0;
        for (uint32_t i = 0; i < memory_.memoryTypeCount; ++i) {
            if (!(choices & (uint32_t{1} << i))) continue;
            const auto& type = memory_.memoryTypes[i];
            const auto flags = type.propertyFlags;
            if (flags & (VK_MEMORY_PROPERTY_PROTECTED_BIT | VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD)) continue;
            if (!host) {
                if (type.heapIndex == local_heap_ && (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) return i;
                continue;
            }
            if (!(flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) continue;
            const int score = 4 * (type.heapIndex != local_heap_) +
                              2 * bool(flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) +
                              bool(flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
            if (score > best_score) {
                best_score = score;
                best = i;
            }
        }
        if (best_score < 0) throw std::runtime_error("No matching Vulkan buffer memory type");
        return best;
    }

    void create_buffer(Buffer& out, VkDeviceSize size, VkBufferUsageFlags usage, bool host) {
        auto create = info<VkBufferCreateInfo>(VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
        create.size = size;
        create.usage = usage;
        create.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        create_owned(vkCreateBuffer, device_, create, out.handle, "vkCreateBuffer");

        auto query = info<VkBufferMemoryRequirementsInfo2>(VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2);
        query.buffer = out.handle;
        auto requirements = info<VkMemoryRequirements2>(VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2);
        vkGetBufferMemoryRequirements2(device_, &query, &requirements);
        const auto& req = requirements.memoryRequirements;
        if (req.size > max_allocation_size_) {
            throw std::runtime_error("Vulkan buffer exceeds the maximum memory allocation size");
        }
        const uint32_t type = memory_type(req.memoryTypeBits, host);
        auto dedicated = info<VkMemoryDedicatedAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO);
        dedicated.buffer = out.handle;
        auto allocation = info<VkMemoryAllocateInfo>(VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
        allocation.pNext = &dedicated;
        allocation.allocationSize = req.size;
        allocation.memoryTypeIndex = type;
        create_owned(vkAllocateMemory, device_, allocation, out.memory, "vkAllocateMemory");
        check(vkBindBufferMemory(device_, out.handle, out.memory, 0), "vkBindBufferMemory");
        out.size = size;
        out.flags = memory_.memoryTypes[type].propertyFlags;
    }

    void initialize_staging() {
        if (mapped_) return;
        require_allocation_capacity();
        try {
            create_buffer(staging_, staging_bytes, transfer_usage, true);
            void* mapped = nullptr;
            check(vkMapMemory(device_, staging_.memory, 0, VK_WHOLE_SIZE, 0, &mapped), "vkMapMemory");
            mapped_ = mapped;
        } catch (...) {
            destroy_buffer(staging_);
            staging_ = {};
            throw;
        }
    }

    void open_load(Load& l) {
        if (l.mapped) return;
        require_allocation_capacity();
        create_buffer(l.memory, load_bytes, transfer_usage, true);
        auto pool = info<VkCommandPoolCreateInfo>(VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
        pool.queueFamilyIndex = family_;
        create_owned(vkCreateCommandPool, device_, pool, l.pool, "vkCreateCommandPool");
        auto allocate = info<VkCommandBufferAllocateInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
        allocate.commandPool = l.pool;
        allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocate.commandBufferCount = 1;
        check(vkAllocateCommandBuffers(device_, &allocate, &l.commands), "vkAllocateCommandBuffers");
        const auto fence = info<VkFenceCreateInfo>(VK_STRUCTURE_TYPE_FENCE_CREATE_INFO);
        create_owned(vkCreateFence, device_, fence, l.fence, "vkCreateFence");
        check(vkMapMemory(device_, l.memory.memory, 0, VK_WHOLE_SIZE, 0, &l.mapped), "vkMapMemory");
    }
    void wait_load(Load& l) {
        if (!l.flying) return;
        check(vkWaitForFences(device_, 1, &l.fence, VK_TRUE, (std::numeric_limits<uint64_t>::max)()), "vkWaitForFences");
        l.flying = false;
        check(vkResetFences(device_, 1, &l.fence), "vkResetFences");
        check(vkResetCommandPool(device_, l.pool, 0), "vkResetCommandPool");
    }
    void send_load() {   // makes what the piece at hand is to hold, sends it off, and turns to the next, which may have to arrive first
        auto& l = loads_[load_at_];
        std::atomic<size_t> next{0};
        const auto make = [&] {
            for (size_t i; (i = next++) < l.work.size();) { const auto& w = l.work[i]; (*w.make)(static_cast<unsigned char*>(l.mapped) + w.at, w.first, w.count); }
        };
        std::vector<std::thread> others;
        const size_t threads = (std::min)({size_t(8), size_t((std::max)(2u, std::thread::hardware_concurrency()) / 2), l.work.size()});
        for (size_t i = 1; i < threads; ++i) others.emplace_back(make);
        make();
        for (auto& one : others) one.join();
        if (!(l.memory.flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            auto range = info<VkMappedMemoryRange>(VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE);
            range.memory = l.memory.memory;
            range.size = VK_WHOLE_SIZE;
            check(vkFlushMappedMemoryRanges(device_, 1, &range), "vkFlushMappedMemoryRanges");
        }
        auto begin = info<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(l.commands, &begin), "vkBeginCommandBuffer");
        for (const auto& [to, copy] : l.copies) vkCmdCopyBuffer(l.commands, l.memory.handle, to, 1, &copy);
        auto seen = info<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
        seen.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        seen.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(l.commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &seen, 0, nullptr, 0, nullptr);
        check(vkEndCommandBuffer(l.commands), "vkEndCommandBuffer");
        auto submit = info<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &l.commands;
        try { check(vkQueueSubmit(queue_, 1, &submit, l.fence), "vkQueueSubmit"); } catch (...) { broken_ = true; throw; }
        l.flying = true;
        l.used = 0;
        l.copies.clear();
        l.work.clear();
        load_at_ = (load_at_ + 1) % loads_.size();
        wait_load(loads_[load_at_]);
    }
    void close_loads() noexcept {
        for (auto& l : loads_) {
            if (l.flying) (void)vkWaitForFences(device_, 1, &l.fence, VK_TRUE, (std::numeric_limits<uint64_t>::max)());
            if (l.fence) vkDestroyFence(device_, l.fence, nullptr);
            if (l.pool) vkDestroyCommandPool(device_, l.pool, nullptr);
            if (l.mapped) vkUnmapMemory(device_, l.memory.memory);
            destroy_buffer(l.memory);
            l = {};
        }
        load_at_ = 0;
    }

    void transfer(int handle, void* out, const void* data, size_t bytes, bool upload) {
        require_idle();
        decode_key_=pending_decode_=0;
        const auto& target = buffers_.at(static_cast<size_t>(handle));
        if (bytes > target.size || (bytes && (upload ? !data : !out))) {
            throw std::invalid_argument("Invalid Vulkan buffer transfer range or pointer");
        }
        if (!bytes) return;
        initialize_staging();

        auto range = info<VkMappedMemoryRange>(VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE);
        range.memory = staging_.memory;
        range.size = VK_WHOLE_SIZE;
        const bool coherent = (staging_.flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
        constexpr VkPipelineStageFlags users = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                              VK_PIPELINE_STAGE_TRANSFER_BIT;
        constexpr VkAccessFlags writes = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        for (size_t offset = 0; offset < bytes;) {
            const size_t chunk = (std::min)(staging_bytes, bytes - offset);
            if (upload) {
                std::memcpy(mapped_, static_cast<const unsigned char*>(data) + offset, chunk);
                if (!coherent) {
                    check(vkFlushMappedMemoryRanges(device_, 1, &range), "vkFlushMappedMemoryRanges");
                }
            }
            check(vkResetCommandPool(device_, command_pool_, 0), "vkResetCommandPool");
            open_commands();
            if (upload) {
                barrier(users, writes, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
                const VkBufferCopy copy{0, target.offset + offset, chunk};
                vkCmdCopyBuffer(command_, staging_.handle, target.handle, 1, &copy);
                barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, users,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                        VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            } else {
                record_read(target.handle, target.offset + offset, chunk);
            }
            submit_commands();
            if (!upload) copy_from_staging(static_cast<unsigned char*>(out) + offset, chunk);
            offset += chunk;
        }
    }

    void record_read(VkBuffer source, VkDeviceSize offset, VkDeviceSize bytes) {
        barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        const VkBufferCopy copy{offset, 0, bytes};
        vkCmdCopyBuffer(command_, source, staging_.handle, 1, &copy);
        barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    }

    void copy_from_staging(void* out, size_t bytes) {
        if (!(staging_.flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            auto range = info<VkMappedMemoryRange>(VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE);
            range.memory = staging_.memory;
            range.size = VK_WHOLE_SIZE;
            check(vkInvalidateMappedMemoryRanges(device_, 1, &range), "vkInvalidateMappedMemoryRanges");
        }
        std::memcpy(out, mapped_, bytes);
    }

    void create_descriptor_pool(VkDescriptorPool& pool) {
        const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, binding_count * sets_per_pool};
        auto create = info<VkDescriptorPoolCreateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO);
        create.maxSets = sets_per_pool;
        create.poolSizeCount = 1;
        create.pPoolSizes = &size;
        create_owned(vkCreateDescriptorPool, device_, create, pool, "vkCreateDescriptorPool");
    }

    VkDescriptorSet descriptor_set(const std::array<int, binding_count>& binding) {
        if (reuse_descriptors_) {
            const auto found = persistent_sets_.find(binding);
            if (found != persistent_sets_.end()) return found->second;
            // Keep the immutable cache bounded. Additional tuples use transient sets.
            if (persistent_sets_.size() < kept_sets_) {
                const size_t block = persistent_sets_.size() / sets_per_pool;
                const auto entry = persistent_sets_.emplace(binding, VK_NULL_HANDLE).first;
                try {
                    if (block == persistent_pools_.size()) create_descriptor_pool(persistent_pools_.emplace_back(VK_NULL_HANDLE));
                    entry->second = make_descriptor_set(binding, persistent_pools_[block]);
                    return entry->second;
                } catch (...) {
                    persistent_sets_.erase(entry);
                    throw;
                }
            }
        }

        if (ahead_) throw std::length_error("Too many Vulkan bindings to record ahead");
        const size_t block = dispatch_count_ / sets_per_pool;
        if (block == descriptor_pools_.size()) {
            auto& pool = descriptor_pools_.emplace_back(VK_NULL_HANDLE);
            try {
                create_descriptor_pool(pool);
            } catch (...) {
                descriptor_pools_.pop_back();
                throw;
            }
        }
        const auto set = make_descriptor_set(binding, descriptor_pools_[block]);
        ++dispatch_count_;
        return set;
    }

    VkDescriptorSet make_descriptor_set(const std::array<int, binding_count>& binding, VkDescriptorPool pool) {
        std::array<VkDescriptorBufferInfo, binding_count> buffers{};
        for (size_t i = 0; i < binding_count; ++i) {
            const auto& buffer = buffers_.at(static_cast<size_t>(binding[i]));
            buffers[i] = {buffer.handle, buffer.offset, buffer.size};
        }
        auto allocation = info<VkDescriptorSetAllocateInfo>(VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO);
        allocation.descriptorPool = pool;
        allocation.descriptorSetCount = 1;
        allocation.pSetLayouts = &descriptor_layout_;
        VkDescriptorSet set = VK_NULL_HANDLE;
        check(vkAllocateDescriptorSets(device_, &allocation, &set), "vkAllocateDescriptorSets");
        std::array<VkWriteDescriptorSet, binding_count> writes{};
        for (uint32_t i = 0; i < binding_count; ++i) {
            auto& write = writes[i];
            write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.dstSet = set;
            write.dstBinding = i;
            write.descriptorCount = 1;
            write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            write.pBufferInfo = &buffers[i];
        }
        vkUpdateDescriptorSets(device_, binding_count, writes.data(), 0, nullptr);
        return set;
    }

    void open_commands(bool reusable=false) {
        auto begin = info<VkCommandBufferBeginInfo>(VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
        begin.flags = reusable?0:VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(command_, &begin), "vkBeginCommandBuffer");
        bound_ = VK_NULL_HANDLE;
    }

    void submit_commands(bool replay=false) {
        try {
            if(!replay) check(vkEndCommandBuffer(command_), "vkEndCommandBuffer");
            check(vkResetFences(device_, 1, &fence_), "vkResetFences");
            auto submit = info<VkSubmitInfo>(VK_STRUCTURE_TYPE_SUBMIT_INFO);
            submit.commandBufferCount = 1;
            submit.pCommandBuffers = &command_;
            check(vkQueueSubmit(queue_, 1, &submit, fence_), "vkQueueSubmit");
            check(vkWaitForFences(device_, 1, &fence_, VK_TRUE, (std::numeric_limits<uint64_t>::max)()),
                  "vkWaitForFences");
        } catch (...) {
            broken_ = true;
            throw;
        }
    }

    void barrier(VkPipelineStageFlags source, VkAccessFlags source_access,
                 VkPipelineStageFlags destination, VkAccessFlags destination_access) {
        auto dependency = info<VkMemoryBarrier>(VK_STRUCTURE_TYPE_MEMORY_BARRIER);
        dependency.srcAccessMask = source_access;
        dependency.dstAccessMask = destination_access;
        vkCmdPipelineBarrier(command_, source, destination, 0, 1, &dependency, 0, nullptr, 0, nullptr);
    }

    void require_usable() const {
        if (broken_) throw std::runtime_error("Vulkan device stopped after a submission failure");
    }

    void require_allocation_capacity() const {
        if (buffers_.size() - parts_ + bool(staging_.memory) + bool(inputs_.memory) >= properties_.limits.maxMemoryAllocationCount) {
            throw std::runtime_error("Vulkan GPU reached its memory allocation count limit");
        }
    }

    void require_idle() const {
        require_usable();
        if (recording_) throw std::logic_error("Vulkan compute batch is open");
        if (flying_ >= 0) throw std::logic_error("A Vulkan recording is running");
    }

    void require_recording() const {
        require_usable();
        if (!recording_) throw std::logic_error("Vulkan compute batch is not open");
    }

    void destroy_buffer(const Buffer& buffer) noexcept {
        if (buffer.shared) return;
        if (buffer.handle) vkDestroyBuffer(device_, buffer.handle, nullptr);
        if (buffer.memory) vkFreeMemory(device_, buffer.memory, nullptr);
    }

    void release() noexcept {
        if (device_) {
            if (broken_) (void)vkDeviceWaitIdle(device_);
            if (flying_ >= 0) (void)vkDeviceWaitIdle(device_);
            close_loads();
            if (command_pool_) vkDestroyCommandPool(device_, command_pool_, nullptr);
            for (const auto& r : recordings_) if (r.pool) vkDestroyCommandPool(device_, r.pool, nullptr);
            if (kept_pool_) vkDestroyCommandPool(device_, kept_pool_, nullptr);
            if (queries_) vkDestroyQueryPool(device_, queries_, nullptr);
            if (clock_) vkDestroyQueryPool(device_, clock_, nullptr);
            if (fence_) vkDestroyFence(device_, fence_, nullptr);
            for (auto pool : descriptor_pools_) vkDestroyDescriptorPool(device_, pool, nullptr);
            for (auto pool : persistent_pools_) vkDestroyDescriptorPool(device_, pool, nullptr);
            for (auto pipe : pipelines_) vkDestroyPipeline(device_, pipe, nullptr);
            if (pipeline_layout_) vkDestroyPipelineLayout(device_, pipeline_layout_, nullptr);
            if (descriptor_layout_) vkDestroyDescriptorSetLayout(device_, descriptor_layout_, nullptr);
            if (mapped_) vkUnmapMemory(device_, staging_.memory);
            destroy_buffer(staging_);
            if (input_) vkUnmapMemory(device_, inputs_.memory);
            destroy_buffer(inputs_);
            for (const auto& buffer : buffers_) destroy_buffer(buffer);
            vkDestroyDevice(device_, nullptr);
        }
        if (instance_) vkDestroyInstance(instance_, nullptr);
    }
};
