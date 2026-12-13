#![allow(dead_code, non_snake_case)]

use alloc::vec;
use alloc::vec::Vec;
use core::ptr::{null, null_mut};
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use kanso_vk::cmd_ir::{make_counter_report, OVK_FIF, OVK_UPLOAD_CAP};

use crate::ffi_switch::{arm_get_system_tick, svcSleepThread};
use crate::ovk_nvn::{ovk_cpu_ptr_range, NVN_TABLES, OVK_VK};
use crate::ovk_types::{OuncePool, OvkSubmitCtx, PendingCounterReport, OVK_MAX_SW_IMAGES};
use crate::ovk_vk::mem::{find_mem_type, find_mem_type_from_props};
use crate::prof::SpinLock;
use crate::shims::core::{kanso_shims_tls_enter, kanso_shims_tls_exit, log_rust_locked};
use crate::shims::diag::{clear_ovk_abort_ctx, set_ovk_abort_ctx};
use crate::vk_ffi::{
    vkAllocateCommandBuffers, vkAllocateMemory, vkBeginCommandBuffer, vkBindBufferMemory, vkBindImageMemory,
    vkCmdCopyBufferToImage, vkCmdPipelineBarrier, vkCreateBuffer, vkCreateBufferView, vkCreateDescriptorPool,
    vkCreateDescriptorSetLayout, vkCreateFence, vkCreateImage, vkCreateImageView, vkCreateSampler, vkDestroyBuffer,
    vkDestroyBufferView, vkDestroyDescriptorPool, vkDestroyDescriptorSetLayout, vkDestroyFence, vkDestroyImage,
    vkDestroyImageView, vkDestroySampler, vkDeviceWaitIdle, vkEndCommandBuffer, vkFreeMemory,
    vkGetBufferMemoryRequirements, vkGetFenceStatus, vkGetImageMemoryRequirements, vkGetPhysicalDeviceMemoryProperties,
    vkMapMemory, vkQueueSubmit, vkResetCommandBuffer, vkResetDescriptorPool, vkResetFences, vkUnmapMemory,
    vkWaitForFences, VkBuffer, VkBufferCreateInfo, VkBufferImageCopy, VkBufferView, VkBufferViewCreateInfo,
    VkCommandBuffer, VkCommandBufferAllocateInfo, VkCommandBufferBeginInfo, VkComponentMapping,
    VkDescriptorPoolCreateInfo, VkDescriptorPoolSize, VkDescriptorSetLayoutCreateInfo, VkDevice, VkDeviceMemory,
    VkDeviceSize, VkExtent3D, VkFenceCreateInfo, VkImage, VkImageAspectFlags, VkImageCreateInfo, VkImageLayout,
    VkImageMemoryBarrier, VkImageSubresourceLayers, VkImageSubresourceRange, VkImageViewCreateInfo,
    VkMemoryAllocateInfo, VkMemoryRequirements, VkOffset3D, VkPhysicalDeviceMemoryProperties, VkSamplerCreateInfo,
    VkSubmitInfo, VK_ACCESS_COLOR_ATTACHMENT_READ_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
    VK_ACCESS_MEMORY_READ_BIT, VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
    VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT,
    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, VK_COMMAND_BUFFER_LEVEL_PRIMARY, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLER,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, VK_ERROR_DEVICE_LOST, VK_FILTER_LINEAR,
    VK_FORMAT_R32_UINT, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_DEPTH_BIT,
    VK_IMAGE_ASPECT_STENCIL_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_TYPE_2D,
    VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_USAGE_STORAGE_BIT, VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_VIEW_TYPE_2D,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_NULL_HANDLE, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
    VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
    VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
    VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
    VK_QUEUE_FAMILY_IGNORED, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_MIPMAP_MODE_LINEAR,
    VK_SAMPLE_COUNT_1_BIT, VK_SHARING_MODE_EXCLUSIVE, VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
    VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
    VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
    VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, VK_STRUCTURE_TYPE_SUBMIT_INFO, VK_SUCCESS, VK_TRUE,
};

static WORK_LOCK: AtomicBool = AtomicBool::new(false);
static WORK_ERR_LOGS: AtomicU32 = AtomicU32::new(0);

/// Debug mode (`sdmc:/kanso/gpu_sync`): wait for every work submit and log it, so the last line
/// before a GPU fault that takes the whole system down names the submit that caused it.
pub(crate) static GPU_SYNC: AtomicBool = AtomicBool::new(false);
/// `GPU_SYNC` with `draw` in the file: each draw is given to the GPU and awaited on its own, so that the log names
/// the draw that the GPU does not finish (`hang_batch`). Much slower; for one measurement.
pub(crate) static GPU_SYNC_EACH_DRAW: AtomicBool = AtomicBool::new(false);
/// `quiet` in `sdmc:/kanso/gpu_sync`: each submit is still awaited, but only a failed or slow wait (over
/// [`GPU_SYNC_QUIET_SLOW_US`]) is logged. Two log lines with fsync for each submit slowed Super Smash Bros.
/// Ultimate so much that the run measured the logging, not the game.
pub(crate) static GPU_SYNC_QUIET: AtomicBool = AtomicBool::new(false);
const GPU_SYNC_QUIET_SLOW_US: u64 = 50_000;
/// With `keyboard` in the file as well: each draw on its own only after the game showed the console keyboard
/// (`shims::swkbd`), so the scenes before it run at normal speed.
pub(crate) static GPU_SYNC_AFTER_KEYBOARD: AtomicBool = AtomicBool::new(false);
/// Set by `shims::swkbd` when the keyboard closed.
pub(crate) static KEYBOARD_SHOWN: AtomicBool = AtomicBool::new(false);

/// Whether each draw goes to the GPU on its own now.
pub(crate) fn gpu_sync_each_draw() -> bool {
    GPU_SYNC_EACH_DRAW.load(Ordering::Relaxed)
        && (!GPU_SYNC_AFTER_KEYBOARD.load(Ordering::Relaxed) || KEYBOARD_SHOWN.load(Ordering::Relaxed))
}
static GPU_SYNC_SEQ: AtomicU32 = AtomicU32::new(0);

/// In `GPU_SYNC` mode: waits for `fence` (at most 2 s) and logs the result, synced to the SD card.
pub(crate) unsafe fn gpu_sync_wait_log(dev: VkDevice, fence: crate::vk_ffi::VkFence, kind: &str) {
    if !GPU_SYNC.load(Ordering::Relaxed) {
        return;
    }
    let n = GPU_SYNC_SEQ.fetch_add(1, Ordering::Relaxed);
    let quiet = GPU_SYNC_QUIET.load(Ordering::Relaxed);
    if !quiet {
        log_rust_locked(format_args!("[gpu-sync] submit #{n} {kind} queued"));
    }
    let t0 = arm_get_system_tick();
    let rc = vkWaitForFences(dev, 1, &fence, VK_TRUE, 2_000_000_000);
    let f = crate::ffi_switch::arm_get_system_tick_freq().max(1);
    let us = (arm_get_system_tick() - t0) * 1_000_000 / f;
    if !quiet || rc != VK_SUCCESS || us > GPU_SYNC_QUIET_SLOW_US {
        log_rust_locked(format_args!("[gpu-sync] submit #{n} {kind} done rc={rc} ~{us}us"));
    }
    if rc == VK_SUCCESS {
        crate::ovk_vk::hang_batch::clear();
    } else {
        crate::ovk_vk::hang_batch::dump_locked(n, kind);
    }
}
pub static DEVICE_LOST: AtomicBool = AtomicBool::new(false);
static RES_READY: AtomicBool = AtomicBool::new(false);

pub(crate) const OVK_SUPPORT_BUF_SIZE: usize = 4096;
const SUPPORT_RENDER_SCALE_OFF: usize = 192;
const SUPPORT_RENDER_SCALE_COUNT: usize = 73;

/// Fills an `nxb-xlate` `support_buffer` with zeros except `render_scale[0..73] = vec4(1.0)` (at +192, stride 16).
pub(crate) fn fill_default_support_buffer(buf: &mut [u8]) {
    buf.fill(0);
    let one = 1.0f32.to_le_bytes();
    for i in 0..SUPPORT_RENDER_SCALE_COUNT {
        let base = SUPPORT_RENDER_SCALE_OFF + i * 16;
        if base + 16 <= buf.len() {
            for lane in 0..4 {
                buf[base + lane * 4..base + lane * 4 + 4].copy_from_slice(&one);
            }
        }
    }
}

const SLICE_CACHE_CAP: usize = 2048;
const SLICE_BUCKETS: usize = 4096;
const SLICE_EMPTY: u32 = u32::MAX;
const SLICE_DEAD: u32 = u32::MAX;
const SLICE_LARGE_MIN_BYTES: usize = 4096;

struct SliceCache {
    keys: Vec<u64>,
    ranges: Vec<(u64, u64)>,
    // Upload offset and bytes reserved, including any zero tail (not guest memory).
    allocations: Vec<(u32, u32)>,
    buckets: Vec<u32>,
    large_slices: Vec<u32>,
    live_count: usize,
    min_addr: u64,
    max_end: u64,
}

impl SliceCache {
    const fn new() -> Self {
        Self {
            keys: Vec::new(),
            ranges: Vec::new(),
            allocations: Vec::new(),
            buckets: Vec::new(),
            large_slices: Vec::new(),
            live_count: 0,
            min_addr: u64::MAX,
            max_end: 0,
        }
    }

    fn new_preallocated() -> Self {
        Self {
            keys: Vec::with_capacity(SLICE_CACHE_CAP),
            ranges: Vec::with_capacity(SLICE_CACHE_CAP),
            allocations: Vec::with_capacity(SLICE_CACHE_CAP),
            buckets: vec![SLICE_EMPTY; SLICE_BUCKETS],
            large_slices: Vec::new(),
            live_count: 0,
            min_addr: u64::MAX,
            max_end: 0,
        }
    }

    fn ensure_allocated(&mut self) {
        if self.buckets.is_empty() {
            self.keys.reserve(SLICE_CACHE_CAP);
            self.ranges.reserve(SLICE_CACHE_CAP);
            self.allocations.reserve(SLICE_CACHE_CAP);
            self.buckets = vec![SLICE_EMPTY; SLICE_BUCKETS];
        }
    }

    #[inline(always)]
    fn hash_addr(addr: u64) -> usize {
        ((addr.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 52) as usize) & (SLICE_BUCKETS - 1)
    }

    fn get(&self, addr: u64, size: usize, align: usize, reserve: usize) -> Option<usize> {
        if self.live_count == 0 || self.buckets.is_empty() {
            return None;
        }
        let mut pos = Self::hash_addr(addr);
        loop {
            let slot = self.buckets[pos];
            if slot == SLICE_EMPTY {
                break;
            }
            let idx = slot as usize;
            if self.keys[idx] == addr {
                let (off, allocated) = self.allocations[idx];
                if off == SLICE_DEAD || (allocated as usize) < reserve {
                    return None;
                }
                let (start, end) = self.ranges[idx];
                let copied = end.saturating_sub(start);
                // A larger payload is not a valid substitute for a shorter, zero-padded uniform.
                if reserve > size && copied != size as u64 {
                    return None;
                }
                if copied >= size as u64 && (align <= 1 || (off as usize).is_multiple_of(align)) {
                    return Some(off as usize);
                }
                return None;
            }
            pos = (pos + 1) & (SLICE_BUCKETS - 1);
        }
        // Sub-range containment hit for large uploaded ring buffers bound at advancing sub-offsets.
        if size > 0 && reserve <= size && addr >= self.min_addr {
            let req_end = addr.saturating_add(size as u64);
            if req_end <= self.max_end {
                let req_align = if align > 1 { align } else { 1usize << (addr.trailing_zeros().min(4)) };
                for &idx in &self.large_slices {
                    let i = idx as usize;
                    let (off, _) = self.allocations[i];
                    if off == SLICE_DEAD {
                        continue;
                    }
                    let (start, end) = self.ranges[i];
                    if start <= addr && req_end <= end {
                        let cand_off = (off as usize) + (addr - start) as usize;
                        if req_align <= 1 || cand_off.is_multiple_of(req_align) {
                            return Some(cand_off);
                        }
                    }
                }
            }
        }
        None
    }

    fn insert(&mut self, addr: u64, size: usize, offset: usize, reserve: usize) {
        if size == 0 || offset >= SLICE_DEAD as usize {
            return;
        }
        self.ensure_allocated();
        let allocation = (offset as u32, size.max(reserve) as u32);
        let end = addr.saturating_add(size as u64);
        let mut pos = Self::hash_addr(addr);
        loop {
            let slot = self.buckets[pos];
            if slot == SLICE_EMPTY {
                if self.keys.len() >= SLICE_CACHE_CAP {
                    return;
                }
                let idx = self.keys.len() as u32;
                self.keys.push(addr);
                self.ranges.push((addr, end));
                self.allocations.push(allocation);
                self.buckets[pos] = idx;
                self.live_count += 1;
                self.min_addr = self.min_addr.min(addr);
                self.max_end = self.max_end.max(end);
                if size >= SLICE_LARGE_MIN_BYTES {
                    self.large_slices.push(idx);
                }
                return;
            }
            let idx = slot as usize;
            if self.keys[idx] == addr {
                if self.allocations[idx].0 == SLICE_DEAD {
                    self.live_count += 1;
                }
                self.ranges[idx] = (addr, end);
                self.allocations[idx] = allocation;
                self.min_addr = self.min_addr.min(addr);
                self.max_end = self.max_end.max(end);
                if size >= SLICE_LARGE_MIN_BYTES && !self.large_slices.contains(&slot) {
                    self.large_slices.push(slot);
                }
                return;
            }
            pos = (pos + 1) & (SLICE_BUCKETS - 1);
        }
    }

    fn invalidate_range(&mut self, addr: u64, size: usize) {
        if size == 0 || self.live_count == 0 {
            return;
        }
        let end = addr.saturating_add(size as u64);
        if end <= self.min_addr || addr >= self.max_end {
            return;
        }
        for (i, r) in self.ranges.iter_mut().enumerate() {
            if r.0 < end && addr < r.1 {
                *r = (0, 0);
                self.allocations[i].0 = SLICE_DEAD;
                self.live_count -= 1;
            }
        }
        if self.live_count == 0 {
            self.min_addr = u64::MAX;
            self.max_end = 0;
        }
    }

    fn clear(&mut self) {
        self.keys.clear();
        self.ranges.clear();
        self.allocations.clear();
        self.large_slices.clear();
        if !self.buckets.is_empty() {
            self.buckets.fill(SLICE_EMPTY);
        }
        self.live_count = 0;
        self.min_addr = u64::MAX;
        self.max_end = 0;
    }
}

const POOL_FLAG_CPU_UNCACHED: i32 = 0x2;
const STATIC_BUF_MIN_BYTES: usize = 1024;
const STATIC_BUF_CAP: usize = 4096;
const STATIC_PROBE_THRESHOLD: u32 = 8;
const STATIC_FULL_RECHECK_PERIOD: u32 = 64;
const STATIC_DYNAMIC_CHURN_LIMIT: u8 = 2;
const STATIC_BUCKETS: usize = 8192;
const STATIC_EMPTY: u32 = u32::MAX;
const CONST_SLAB_MIN_BYTES: usize = 4 * 1024 * 1024;

struct ConstSlab {
    buf: VkBuffer,
    mem: VkDeviceMemory,
    ptr: *mut u8,
    cap: usize,
    off: usize,
}

unsafe impl Send for ConstSlab {}

#[derive(Copy, Clone, Default)]
struct StaticBufEntry {
    gpu_addr: u64,
    end: u64,
    len: usize,
    hash: u64,
    probe_hash: u64,
    stable_hits: u32,
    last_batch: u32,
    churn_count: u8,
    dynamic: bool,
    synced: bool,
    live: bool,
    vk_buf: VkBuffer,
    poff: u64,
}

struct StaticBufCache {
    entries: Vec<StaticBufEntry>,
    buckets: Vec<u32>,
    batch_synced_gen: u32,
    batch_synced_large: Vec<u32>,
    live_count: usize,
    min_addr: u64,
    max_end: u64,
}

unsafe impl Send for StaticBufCache {}

impl StaticBufCache {
    /// A matching guest hash does not prove the mirror still holds the data:
    /// another buffer can have reused part of the same pool since the copy.
    fn note_mirror_write(&mut self, addr: u64, size: usize) {
        let end = addr.saturating_add(size as u64);
        for e in &mut self.entries {
            if e.synced && e.gpu_addr != addr && e.gpu_addr < end && addr < e.end {
                e.synced = false;
            }
        }
    }

    const fn new() -> Self {
        Self {
            entries: Vec::new(),
            buckets: Vec::new(),
            batch_synced_gen: 0,
            batch_synced_large: Vec::new(),
            live_count: 0,
            min_addr: u64::MAX,
            max_end: 0,
        }
    }

    fn ensure_allocated(&mut self) {
        if self.buckets.is_empty() {
            self.entries.reserve(STATIC_BUF_CAP);
            self.buckets = vec![STATIC_EMPTY; STATIC_BUCKETS];
        }
    }

    #[inline(always)]
    fn hash_key(addr: u64) -> usize {
        ((addr.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 51) as usize) & (STATIC_BUCKETS - 1)
    }

    fn find_slot(&self, addr: u64) -> Option<usize> {
        if self.live_count == 0 || self.buckets.is_empty() {
            return None;
        }
        let mut pos = Self::hash_key(addr);
        loop {
            let slot = self.buckets[pos];
            if slot == STATIC_EMPTY {
                return None;
            }
            let idx = slot as usize;
            if self.entries[idx].gpu_addr == addr {
                return if self.entries[idx].live { Some(idx) } else { None };
            }
            pos = (pos + 1) & (STATIC_BUCKETS - 1);
        }
    }

    fn get_mut_live(&mut self, addr: u64) -> Option<&mut StaticBufEntry> {
        let idx = self.find_slot(addr)?;
        Some(&mut self.entries[idx])
    }

    fn upsert(&mut self, entry: StaticBufEntry) {
        if self.entries.len() >= STATIC_BUF_CAP && self.find_slot(entry.gpu_addr).is_none() {
            // Reset once capacity is reached so new regions/scenes never starve from promotion.
            self.clear();
        }
        self.ensure_allocated();
        let mut pos = Self::hash_key(entry.gpu_addr);
        loop {
            let slot = self.buckets[pos];
            if slot == STATIC_EMPTY {
                if self.entries.len() >= STATIC_BUF_CAP {
                    return;
                }
                let idx = self.entries.len() as u32;
                self.entries.push(entry);
                self.buckets[pos] = idx;
                self.live_count += 1;
                self.min_addr = self.min_addr.min(entry.gpu_addr);
                self.max_end = self.max_end.max(entry.end);
                return;
            }
            let idx = slot as usize;
            if self.entries[idx].gpu_addr == entry.gpu_addr {
                if !self.entries[idx].live {
                    self.live_count += 1;
                }
                self.entries[idx] = entry;
                self.min_addr = self.min_addr.min(entry.gpu_addr);
                self.max_end = self.max_end.max(entry.end);
                return;
            }
            pos = (pos + 1) & (STATIC_BUCKETS - 1);
        }
    }

    fn invalidate_range(&mut self, addr: u64, size: usize) {
        if size == 0 || self.live_count == 0 {
            return;
        }
        let end = addr.saturating_add(size as u64);
        if end <= self.min_addr || addr >= self.max_end {
            return;
        }
        for e in self.entries.iter_mut() {
            if e.live && e.gpu_addr < end && addr < e.end {
                e.live = false;
                e.synced = false;
                e.stable_hits = 0;
                e.churn_count = 0;
                e.dynamic = false;
                e.vk_buf = VK_NULL_HANDLE;
                self.live_count -= 1;
            }
        }
        if self.live_count == 0 {
            self.min_addr = u64::MAX;
            self.max_end = 0;
        }
    }

    fn note_batch_synced(&mut self, batch: u32, idx: u32) {
        if self.entries.get(idx as usize).is_none_or(|e| e.len < SLICE_LARGE_MIN_BYTES) {
            return;
        }
        if self.batch_synced_gen != batch {
            self.batch_synced_large.clear();
            self.batch_synced_gen = batch;
        }
        if !self.batch_synced_large.contains(&idx) {
            self.batch_synced_large.push(idx);
        }
    }

    fn find_containing_in_batch(&self, batch: u32, gpu_addr: u64, len: usize, align: usize) -> Option<(VkBuffer, u64)> {
        if self.batch_synced_gen != batch || self.batch_synced_large.is_empty() || len == 0 {
            return None;
        }
        let req_end = gpu_addr.saturating_add(len as u64);
        for &idx in &self.batch_synced_large {
            let e = &self.entries[idx as usize];
            if e.live
                && e.synced
                && e.last_batch == batch
                && e.vk_buf != VK_NULL_HANDLE
                && e.gpu_addr <= gpu_addr
                && req_end <= e.end
            {
                let cand_off = e.poff + (gpu_addr - e.gpu_addr);
                if align <= 1 || (cand_off as usize).is_multiple_of(align) {
                    return Some((e.vk_buf, cand_off));
                }
            }
        }
        None
    }

    fn clear(&mut self) {
        self.entries.clear();
        if !self.buckets.is_empty() {
            self.buckets.fill(STATIC_EMPTY);
        }
        self.batch_synced_large.clear();
        self.batch_synced_gen = 0;
        self.live_count = 0;
        self.min_addr = u64::MAX;
        self.max_end = 0;
    }
}

struct WorkBufState {
    cmd_pool: u64,
    upload_buf: VkBuffer,
    upload_mem: VkDeviceMemory,
    upload_ptr: *mut u8,
    upload_base: usize,
    upload_limit: usize,
    upload_off: usize,
    cap_buf: VkBuffer,
    cap_mem: VkDeviceMemory,
    cap_ptr: *mut u8,
    cap_size: usize,
    slices: SliceCache,
    batch_gen: u32,
    const_slabs: Vec<ConstSlab>,
    static_bufs: StaticBufCache,
}

unsafe impl Send for WorkBufState {}

impl WorkBufState {
    const fn new() -> Self {
        Self {
            cmd_pool: VK_NULL_HANDLE,
            upload_buf: VK_NULL_HANDLE,
            upload_mem: VK_NULL_HANDLE,
            upload_ptr: null_mut(),
            upload_base: 0,
            upload_limit: OVK_UPLOAD_CAP,
            upload_off: 0,
            cap_buf: VK_NULL_HANDLE,
            cap_mem: VK_NULL_HANDLE,
            cap_ptr: null_mut(),
            cap_size: 0,
            slices: SliceCache::new(),
            batch_gen: 1,
            const_slabs: Vec::new(),
            static_bufs: StaticBufCache::new(),
        }
    }
}

static WORK_STATE: SpinLock<WorkBufState> = SpinLock::new_ranked(WorkBufState::new(), "WORK_STATE", 33);

pub fn set_cmd_pool(pool: u64) {
    WORK_STATE.lock().cmd_pool = pool;
}

pub fn get_cmd_pool() -> u64 {
    WORK_STATE.lock().cmd_pool
}

pub fn is_res_ready() -> bool {
    RES_READY.load(Ordering::Acquire)
}

pub fn work_lock() {
    #[cfg(test)]
    crate::prof::rank_push("WORK_LOCK", 10);
    while WORK_LOCK.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
        unsafe {
            svcSleepThread(10_000);
        }
    }
}

pub fn work_unlock() {
    WORK_LOCK.store(false, Ordering::Release);
    #[cfg(test)]
    crate::prof::rank_pop("WORK_LOCK", 10);
}

pub fn invalidate_slice_cache() {
    WORK_STATE.lock().slices.clear();
}

pub(crate) fn invalidate_buffer_range(addr: u64, size: usize) {
    let mut ws = WORK_STATE.lock();
    ws.slices.invalidate_range(addr, size);
    ws.static_bufs.invalidate_range(addr, size);
}

#[inline(always)]
pub const fn align_up_usize(v: usize, a: usize) -> usize {
    if a <= 1 {
        v
    } else {
        (v + a - 1) & !(a - 1)
    }
}

pub(crate) unsafe fn create_buffer_with_device(
    dev: VkDevice,
    mp: &VkPhysicalDeviceMemoryProperties,
    size: VkDeviceSize,
    usage: u32,
    props: u32,
) -> Option<(VkBuffer, VkDeviceMemory)> {
    if dev.is_null() {
        return None;
    }
    let bci = VkBufferCreateInfo {
        sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        pNext: null(),
        flags: 0,
        size,
        usage,
        sharingMode: VK_SHARING_MODE_EXCLUSIVE,
        queueFamilyIndexCount: 0,
        pQueueFamilyIndices: null(),
    };
    let mut buf = VK_NULL_HANDLE;
    if vkCreateBuffer(dev, &bci, null(), &mut buf) != VK_SUCCESS {
        return None;
    }
    let mut req = VkMemoryRequirements::default();
    vkGetBufferMemoryRequirements(dev, buf, &mut req);
    let mt = find_mem_type_from_props(mp, req.memoryTypeBits, props);
    if mt < 0 {
        vkDestroyBuffer(dev, buf, null());
        return None;
    }
    let mai = VkMemoryAllocateInfo {
        sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        pNext: null(),
        allocationSize: req.size,
        memoryTypeIndex: mt as u32,
    };
    let mut mem = VK_NULL_HANDLE;
    if vkAllocateMemory(dev, &mai, null(), &mut mem) != VK_SUCCESS || vkBindBufferMemory(dev, buf, mem, 0) != VK_SUCCESS
    {
        if mem != VK_NULL_HANDLE {
            vkFreeMemory(dev, mem, null());
        }
        vkDestroyBuffer(dev, buf, null());
        return None;
    }
    Some((buf, mem))
}

pub(crate) unsafe fn create_buffer(size: VkDeviceSize, usage: u32, props: u32) -> Option<(VkBuffer, VkDeviceMemory)> {
    let (dev, mp) = {
        let vk = OVK_VK.lock();
        (vk.dev, vk.mem_props)
    };
    create_buffer_with_device(dev, &mp, size, usage, props)
}

pub(crate) unsafe fn create_host_buffer(size: VkDeviceSize, usage: u32) -> Option<(VkBuffer, VkDeviceMemory, u32)> {
    let (dev, mp) = {
        let vk = OVK_VK.lock();
        (vk.dev, vk.mem_props)
    };
    let cached =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    if let Some((buf, mem)) = create_buffer_with_device(dev, &mp, size, usage, cached) {
        return Some((buf, mem, cached));
    }
    let coherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    create_buffer_with_device(dev, &mp, size, usage, coherent).map(|(buf, mem)| (buf, mem, coherent))
}

static LAST_GPU_POOL_IDX: AtomicUsize = AtomicUsize::new(0);

#[inline]
pub(crate) fn lookup_sorted_pool_range(ranges: &[(u64, u64, usize)], gpu_addr: u64) -> Option<(u64, u64, usize)> {
    let pos = ranges.partition_point(|&(base, _, _)| base <= gpu_addr);
    if pos > 0 {
        let entry = ranges[pos - 1];
        if gpu_addr >= entry.0 && gpu_addr < entry.1 {
            return Some(entry);
        }
    }
    None
}

pub(crate) unsafe fn find_pool_range_for_gpu(gpu_addr: u64) -> Option<(*mut OuncePool, usize, usize)> {
    if gpu_addr == 0 {
        return None;
    }
    let mut tbl = NVN_TABLES.lock();
    let hint = LAST_GPU_POOL_IDX.load(Ordering::Relaxed);
    if let Some(p) = tbl.pools.get_mut(hint) {
        if p.in_use && !p.is_virtual && p.gpu_base != 0 && p.size != 0 {
            let end = p.gpu_base.saturating_add(p.size as u64);
            if gpu_addr >= p.gpu_base && gpu_addr < end {
                let off = (gpu_addr - p.gpu_base) as usize;
                let avail = p.size.saturating_sub(off);
                return Some((&mut **p as *mut OuncePool, off, avail));
            }
        }
    }
    if let Some((base, _, i)) = lookup_sorted_pool_range(&tbl.pool_gpu_ranges, gpu_addr) {
        if let Some(p) = tbl.pools.get_mut(i) {
            if p.in_use && !p.is_virtual && p.gpu_base == base && p.size != 0 {
                LAST_GPU_POOL_IDX.store(i, Ordering::Relaxed);
                let off = (gpu_addr - p.gpu_base) as usize;
                let avail = p.size.saturating_sub(off);
                return Some((&mut **p as *mut OuncePool, off, avail));
            }
        }
    }
    #[cfg(test)]
    for (i, p) in tbl.pools.iter_mut().enumerate() {
        if !p.in_use || p.is_virtual || p.gpu_base == 0 || p.size == 0 {
            continue;
        }
        let end = p.gpu_base.saturating_add(p.size as u64);
        if gpu_addr >= p.gpu_base && gpu_addr < end {
            LAST_GPU_POOL_IDX.store(i, Ordering::Relaxed);
            let off = (gpu_addr - p.gpu_base) as usize;
            let avail = p.size.saturating_sub(off);
            return Some((&mut **p as *mut OuncePool, off, avail));
        }
    }
    None
}

pub(crate) unsafe fn ensure_pool_vk_buffer(pool: *mut OuncePool) {
    if pool.is_null() || (*pool).vk_buf != VK_NULL_HANDLE {
        return;
    }
    let dev = OVK_VK.lock().dev;
    if dev.is_null() || (*pool).size == 0 {
        return;
    }
    let usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT
        | VK_BUFFER_USAGE_TRANSFER_DST_BIT
        | VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT
        | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT
        | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
        | VK_BUFFER_USAGE_INDEX_BUFFER_BIT
        | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
        | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if let Some((buf, mem, _)) = create_host_buffer((*pool).size as u64, usage) {
        let mut mapped = null_mut();
        if vkMapMemory(dev, mem, 0, (*pool).size as u64, 0, &mut mapped) == VK_SUCCESS {
            let words = (*pool).size.div_ceil(4096).div_ceil(64);
            (*pool).synced_pages.resize(words, 0);
            (*pool).synced_pages.fill(0);
            (*pool).vk_buf = buf;
            (*pool).vk_mem = mem;
            (*pool).vk_sz = (*pool).size;
            POOL_VK_BYTES.fetch_add((*pool).size as u64, Ordering::Relaxed);
            (*pool).mapped = mapped;
            (*pool).host_visible = true;
        } else {
            vkDestroyBuffer(dev, buf, null());
            vkFreeMemory(dev, mem, null());
        }
    }
}

pub(crate) unsafe fn pool_mark_dirty_pages(pool: *mut OuncePool, off: usize, len: usize) {
    if pool.is_null() || len == 0 {
        return;
    }
    let words = &mut (*pool).synced_pages;
    if words.is_empty() {
        return;
    }
    let first = off >> 12;
    let last = off.saturating_add(len - 1) >> 12;
    let max_pages = words.len() * 64;
    if first >= max_pages {
        return;
    }
    let end = last.min(max_pages - 1);
    for p in first..=end {
        words[p >> 6] &= !(1u64 << (p & 63));
    }
}

pub(crate) unsafe fn pool_sync_pages_locked(pool: *mut OuncePool, poff: usize, len: usize) -> Option<(VkBuffer, u64)> {
    if pool.is_null() || len == 0 || (*pool).cpu.is_null() || poff.saturating_add(len) > (*pool).size {
        return None;
    }
    if (*pool).vk_buf == VK_NULL_HANDLE {
        ensure_pool_vk_buffer(pool);
    }
    if (*pool).vk_buf == VK_NULL_HANDLE || (*pool).mapped.is_null() {
        return None;
    }
    let pool_sz = (*pool).size;
    let first_page = poff >> 12;
    let last_page = (poff + len - 1) >> 12;
    let words = &mut (*pool).synced_pages;
    let mut p = first_page;
    while p <= last_page {
        let w = p >> 6;
        let b = p & 63;
        if w < words.len() && (words[w] & (1u64 << b)) != 0 {
            p += 1;
            continue;
        }
        let run_start = p;
        while p <= last_page {
            let cw = p >> 6;
            let cb = p & 63;
            if cw < words.len() {
                if (words[cw] & (1u64 << cb)) != 0 {
                    break;
                }
                words[cw] |= 1u64 << cb;
            }
            p += 1;
        }
        let byte_start = run_start << 12;
        let byte_end = (p << 12).min(pool_sz);
        if byte_end > byte_start {
            core::ptr::copy_nonoverlapping(
                (*pool).cpu.add(byte_start),
                ((*pool).mapped as *mut u8).add(byte_start),
                byte_end - byte_start,
            );
        }
    }
    Some(((*pool).vk_buf, poff as u64))
}

#[inline]
#[cfg(all(target_arch = "aarch64", target_feature = "crc"))]
unsafe fn fast_hash_bytes_crc(data: &[u8]) -> u64 {
    use core::arch::aarch64::{__crc32cb, __crc32cd};
    let (mut c0, mut c1, mut c2, mut c3) = (0x9E37_79B9u32, 0x7F4A_7C15u32, 0x517C_C1B7u32, 0x2722_0A95u32);
    let mut chunks32 = data.chunks_exact(32);
    for c in &mut chunks32 {
        c0 = __crc32cd(c0, u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]));
        c1 = __crc32cd(c1, u64::from_le_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]));
        c2 = __crc32cd(c2, u64::from_le_bytes([c[16], c[17], c[18], c[19], c[20], c[21], c[22], c[23]]));
        c3 = __crc32cd(c3, u64::from_le_bytes([c[24], c[25], c[26], c[27], c[28], c[29], c[30], c[31]]));
    }
    let mut chunks8 = chunks32.remainder().chunks_exact(8);
    for c in &mut chunks8 {
        c0 = __crc32cd(c0, u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]));
    }
    for &b in chunks8.remainder() {
        c1 = __crc32cb(c1, b);
    }
    let lo = (u64::from(c0) << 32) | u64::from(c1);
    let hi = (u64::from(c2) << 32) | u64::from(c3);
    let x = (lo ^ hi.rotate_left(17) ^ (data.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^ (x >> 33)
}

#[inline]
pub(crate) fn fast_hash_bytes(data: &[u8]) -> u64 {
    #[cfg(all(target_arch = "aarch64", target_feature = "crc"))]
    unsafe {
        fast_hash_bytes_crc(data)
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "crc")))]
    {
        const MUL0: u64 = 0x9E37_79B9_7F4A_7C15;
        const MUL1: u64 = 0xBF58_476D_1CE4_E5B9;
        let (mut h0, mut h1, mut h2, mut h3) = (
            (data.len() as u64).wrapping_mul(MUL0),
            0x94D0_49BB_1331_11EBu64,
            0xD6E8_FEB8_6659_FD93u64,
            0xA5A3_564E_27F8_865Bu64,
        );
        let mut chunks32 = data.chunks_exact(32);
        for c in &mut chunks32 {
            let w0 = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            let w1 = u64::from_le_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]);
            let w2 = u64::from_le_bytes([c[16], c[17], c[18], c[19], c[20], c[21], c[22], c[23]]);
            let w3 = u64::from_le_bytes([c[24], c[25], c[26], c[27], c[28], c[29], c[30], c[31]]);
            h0 = (h0 ^ w0).rotate_left(27).wrapping_mul(MUL0);
            h1 = (h1 ^ w1).rotate_left(29).wrapping_mul(MUL1);
            h2 = (h2 ^ w2).rotate_left(31).wrapping_mul(MUL0);
            h3 = (h3 ^ w3).rotate_left(33).wrapping_mul(MUL1);
        }
        let mut chunks8 = chunks32.remainder().chunks_exact(8);
        for c in &mut chunks8 {
            let w = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            h0 = (h0 ^ w).rotate_left(27).wrapping_mul(MUL0);
        }
        let rem = chunks8.remainder();
        if !rem.is_empty() {
            let mut tail = 0u64;
            for (i, &b) in rem.iter().enumerate() {
                tail |= u64::from(b) << (i * 8);
            }
            h1 = (h1 ^ tail).rotate_left(27).wrapping_mul(MUL1);
        }
        let h = (h0 ^ h1.rotate_left(13) ^ h2.rotate_left(29) ^ h3.rotate_left(47)).wrapping_mul(MUL0);
        h ^ (h >> 33)
    }
}

/// Fast multi-region sample hash for mature and dynamic ring entries in uncached pool memory.
#[inline]
pub(crate) fn probe_hash_bytes(data: &[u8]) -> u64 {
    let len = data.len();
    if len <= 256 {
        return fast_hash_bytes(data);
    }
    let end_off = len - 64;
    let fixed = [0usize, 256, 1024, 4096, 16384, 65536];
    let prop = [len / 4, len / 2, (len * 3) / 4, end_off];
    let mut mixed = (len as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for &off in fixed.iter().chain(prop.iter()) {
        if off + 64 <= len {
            let h = fast_hash_bytes(&data[off..off + 64]);
            mixed = (mixed ^ h).rotate_left(13);
        }
    }
    let x = mixed.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^ (x >> 33)
}

pub(crate) fn invalidate_static_buf_range(addr: u64, size: usize) {
    if addr == 0 || size == 0 {
        return;
    }
    WORK_STATE.lock().static_bufs.invalidate_range(addr, size);
}

pub(crate) unsafe fn alloc_const_buf_locked(
    data: &[u8],
    reserve: usize,
    declared: usize,
) -> Option<(VkBuffer, u64, u64)> {
    let need = align_up_usize(reserve.max(data.len()).max(256), 256);
    {
        let mut ws = WORK_STATE.lock();
        if let Some(slab) = ws.const_slabs.last_mut() {
            if slab.off + need <= slab.cap && !slab.ptr.is_null() {
                let off = slab.off;
                if !data.is_empty() {
                    core::ptr::copy_nonoverlapping(data.as_ptr(), slab.ptr.add(off), data.len());
                }
                slab.off += need;
                let range = crate::ovk_vk::uniform_space::range(data.len(), declared, off, slab.cap);
                return Some((slab.buf, off as u64, range));
            }
        }
    }
    let cap = CONST_SLAB_MIN_BYTES.max(need);
    let dev = OVK_VK.lock().dev;
    let (buf, mem, _) = create_host_buffer(cap as u64, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT)?;
    let mut mapped = null_mut();
    if vkMapMemory(dev, mem, 0, cap as u64, 0, &mut mapped) != VK_SUCCESS || mapped.is_null() {
        vkDestroyBuffer(dev, buf, null());
        vkFreeMemory(dev, mem, null());
        return None;
    }
    let ptr = mapped as *mut u8;
    core::ptr::write_bytes(ptr, 0, cap);
    if !data.is_empty() {
        core::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());
    }
    WORK_STATE.lock().const_slabs.push(ConstSlab { buf, mem, ptr, cap, off: need });
    let range = crate::ovk_vk::uniform_space::range(data.len(), declared, 0, cap);
    Some((buf, 0, range))
}

unsafe fn range_overlaps_gpu_writes(sc: &OvkSubmitCtx, addr: u64, len: u64) -> bool {
    if len == 0 {
        return false;
    }
    let end = addr.saturating_add(len);
    if sc.shader_writes.iter().any(|&(wa, wl)| wa < end && addr < wa.saturating_add(wl)) {
        return true;
    }
    if crate::ovk_vk::draw::GPU_WRITTEN_SSBOS_LEN.load(Ordering::Relaxed) > 0 {
        let vk = OVK_VK.lock();
        if vk.gpu_written_ssbos.iter().any(|r| r.overlaps_live(addr, len)) {
            return true;
        }
    }
    false
}

pub(crate) unsafe fn try_bind_persistent_buf_locked(
    sc: &OvkSubmitCtx,
    gpu_addr: u64,
    size: usize,
    align: usize,
) -> Option<(VkBuffer, u64, usize)> {
    let (pool, poff, pavail) = find_pool_range_for_gpu(gpu_addr)?;
    let len = if size == 0 || size > pavail { pavail } else { size };
    if len == 0 || (*pool).cpu.is_null() || (align > 1 && !poff.is_multiple_of(align)) {
        return None;
    }
    if ((*pool).flags & POOL_FLAG_CPU_UNCACHED) == 0 {
        // Case A: page-synced sync covers whole 4 KiB pages, so reject if any shader write shares those pages.
        let p_start = poff & !0xFFF;
        let p_end = align_up_usize(poff.saturating_add(len), 4096).min((*pool).size);
        let pg_addr = (*pool).gpu_base.saturating_add(p_start as u64);
        let pg_len = p_end.saturating_sub(p_start) as u64;
        if range_overlaps_gpu_writes(sc, pg_addr, pg_len) {
            return None;
        }
        let (buf, off) = pool_sync_pages_locked(pool, poff, len)?;
        return Some((buf, off, len));
    }

    if len < STATIC_BUF_MIN_BYTES || range_overlaps_gpu_writes(sc, gpu_addr, len as u64) {
        return None;
    }
    let (batch, probe_candidate, known_probe) = {
        let ws = WORK_STATE.lock();
        let batch = ws.batch_gen;
        let mut cand = None;
        let mut known_ph = None;
        if let Some(idx) = ws.static_bufs.find_slot(gpu_addr) {
            let e = &ws.static_bufs.entries[idx];
            if e.dynamic {
                return None;
            }
            if e.last_batch == batch && e.len >= len && e.synced && e.vk_buf != VK_NULL_HANDLE {
                return Some((e.vk_buf, e.poff, len));
            }
            if e.len == len {
                known_ph = Some(e.probe_hash);
                if e.synced
                    && e.vk_buf != VK_NULL_HANDLE
                    && e.stable_hits >= STATIC_PROBE_THRESHOLD
                    && (batch.wrapping_add(idx as u32) & (STATIC_FULL_RECHECK_PERIOD - 1)) != 0
                {
                    cand = Some((e.probe_hash, e.vk_buf, e.poff));
                }
            }
        }
        if let Some((buf, off)) = ws.static_bufs.find_containing_in_batch(batch, gpu_addr, len, align) {
            return Some((buf, off, len));
        }
        (batch, cand, known_ph)
    };

    let slice = core::slice::from_raw_parts((*pool).cpu.add(poff), len);
    let ph = probe_hash_bytes(slice);
    if let Some((expected_probe, hit_buf, hit_off)) = probe_candidate {
        if ph == expected_probe {
            let mut ws = WORK_STATE.lock();
            if let Some(idx) = ws.static_bufs.find_slot(gpu_addr) {
                let matched = {
                    let e = &mut ws.static_bufs.entries[idx];
                    if e.synced && e.vk_buf == hit_buf && e.len == len && e.probe_hash == expected_probe {
                        e.last_batch = batch;
                        e.stable_hits = e.stable_hits.saturating_add(1);
                        true
                    } else {
                        false
                    }
                };
                if matched {
                    ws.static_bufs.note_batch_synced(batch, idx as u32);
                    return Some((hit_buf, hit_off, len));
                }
            }
        }
    }
    if let Some(prev_ph) = known_probe {
        if prev_ph != ph {
            let mut ws = WORK_STATE.lock();
            if let Some(e) = ws.static_bufs.get_mut_live(gpu_addr) {
                let new_end = gpu_addr.saturating_add(len as u64);
                e.end = new_end;
                e.len = len;
                e.probe_hash = ph;
                e.churn_count = e.churn_count.saturating_add(1);
                e.dynamic = e.churn_count >= STATIC_DYNAMIC_CHURN_LIMIT;
                e.stable_hits = 0;
                e.last_batch = batch;
                e.synced = false;
                e.vk_buf = VK_NULL_HANDLE;
                e.poff = poff as u64;
                ws.static_bufs.min_addr = ws.static_bufs.min_addr.min(gpu_addr);
                ws.static_bufs.max_end = ws.static_bufs.max_end.max(new_end);
            }
            return None;
        }
    }

    let h = fast_hash_bytes(slice);
    let (need_sync, hit_buf, hit_off) = {
        let mut ws = WORK_STATE.lock();
        if let Some(idx) = ws.static_bufs.find_slot(gpu_addr) {
            let e = &mut ws.static_bufs.entries[idx];
            if e.dynamic {
                return None;
            }
            if e.stable_hits >= 1 && e.len == len && e.hash == h {
                e.probe_hash = ph;
                e.last_batch = batch;
                e.stable_hits = e.stable_hits.saturating_add(1);
                if e.stable_hits >= 2 {
                    if e.synced && e.vk_buf != VK_NULL_HANDLE {
                        let res = (false, e.vk_buf, e.poff);
                        ws.static_bufs.note_batch_synced(batch, idx as u32);
                        res
                    } else {
                        (true, VK_NULL_HANDLE, 0)
                    }
                } else {
                    return None;
                }
            } else {
                let mutated = e.stable_hits >= 1;
                if mutated {
                    e.churn_count = e.churn_count.saturating_add(1);
                    if e.churn_count >= STATIC_DYNAMIC_CHURN_LIMIT {
                        e.dynamic = true;
                    }
                }
                let new_end = gpu_addr.saturating_add(len as u64);
                e.end = new_end;
                e.len = len;
                e.hash = h;
                e.probe_hash = ph;
                e.stable_hits = if e.dynamic { 0 } else { 1 };
                e.last_batch = batch;
                e.synced = false;
                e.vk_buf = VK_NULL_HANDLE;
                e.poff = poff as u64;
                ws.static_bufs.min_addr = ws.static_bufs.min_addr.min(gpu_addr);
                ws.static_bufs.max_end = ws.static_bufs.max_end.max(new_end);
                return None;
            }
        } else {
            ws.static_bufs.upsert(StaticBufEntry {
                gpu_addr,
                end: gpu_addr.saturating_add(len as u64),
                len,
                hash: h,
                probe_hash: ph,
                stable_hits: 1,
                last_batch: batch,
                churn_count: 0,
                dynamic: false,
                synced: false,
                live: true,
                vk_buf: VK_NULL_HANDLE,
                poff: poff as u64,
            });
            return None;
        }
    };
    if !need_sync {
        return Some((hit_buf, hit_off, len));
    }

    ensure_pool_vk_buffer(pool);
    let vk_buf = (*pool).vk_buf;
    if vk_buf == VK_NULL_HANDLE || (*pool).mapped.is_null() {
        return None;
    }
    core::ptr::copy_nonoverlapping((*pool).cpu.add(poff), ((*pool).mapped as *mut u8).add(poff), len);

    let mut ws = WORK_STATE.lock();
    ws.static_bufs.note_mirror_write(gpu_addr, len);
    if let Some(idx) = ws.static_bufs.find_slot(gpu_addr) {
        let updated = {
            let e = &mut ws.static_bufs.entries[idx];
            if e.len == len && e.hash == h && e.last_batch == batch {
                e.vk_buf = vk_buf;
                e.poff = poff as u64;
                e.synced = true;
                true
            } else {
                false
            }
        };
        if updated {
            ws.static_bufs.note_batch_synced(batch, idx as u32);
            return Some((vk_buf, poff as u64, len));
        }
    }
    None
}

/// Bytes of the Vulkan buffers that mirror the game's memory pools (for the boot watchdog line).
pub(crate) static POOL_VK_BYTES: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

/// Hands the Vulkan buffer and memory of `pool` to the frame slot submitted last, when a frame is in flight
/// (see [`crate::ovk_vk::pool_retire`]). `true`: they are handed over and will be destroyed with that slot.
/// Vulkan unmaps the memory when it is freed.
unsafe fn defer_pool_vk_buffer(pool: *mut OuncePool) -> bool {
    let (buf, mem) = ((*pool).vk_buf, (*pool).vk_mem);
    if buf == VK_NULL_HANDLE && mem == VK_NULL_HANDLE {
        return false;
    }
    let mut vk = OVK_VK.lock();
    let Some(slot) = crate::ovk_vk::pool_retire::wait_slot(vk.slots.iter().map(|s| (s.submitted, s.seq))) else {
        return false;
    };
    let (seq, last_completed) = (vk.slots[slot].seq, vk.last_completed_seq);
    if buf != VK_NULL_HANDLE {
        vk.slots[slot].cleanup_bufs.push(buf);
    }
    if mem != VK_NULL_HANDLE {
        vk.slots[slot].cleanup_mems.push(mem);
    }
    drop(vk);
    crate::ovk_vk::pool_retire::note_deferred((*pool).vk_sz, (*pool).gpu_base, slot, seq, last_completed);
    true
}

pub(crate) unsafe fn destroy_pool_vk_buffer(pool: *mut OuncePool) {
    if pool.is_null() {
        return;
    }
    let dev = OVK_VK.lock().dev;
    if !dev.is_null() && defer_pool_vk_buffer(pool) {
        POOL_VK_BYTES.fetch_sub(((*pool).vk_sz as u64).min(POOL_VK_BYTES.load(Ordering::Relaxed)), Ordering::Relaxed);
    } else if !dev.is_null() {
        if (*pool).vk_mem != VK_NULL_HANDLE && !(*pool).mapped.is_null() {
            vkUnmapMemory(dev, (*pool).vk_mem);
        }
        if (*pool).vk_buf != VK_NULL_HANDLE {
            vkDestroyBuffer(dev, (*pool).vk_buf, null());
        }
        if (*pool).vk_mem != VK_NULL_HANDLE {
            vkFreeMemory(dev, (*pool).vk_mem, null());
            POOL_VK_BYTES
                .fetch_sub(((*pool).vk_sz as u64).min(POOL_VK_BYTES.load(Ordering::Relaxed)), Ordering::Relaxed);
        }
    }
    (*pool).vk_buf = VK_NULL_HANDLE;
    (*pool).vk_mem = VK_NULL_HANDLE;
    (*pool).mapped = null_mut();
    (*pool).vk_sz = 0;
}

pub(crate) unsafe fn cmd_barrier_image(
    cmd: VkCommandBuffer,
    image: VkImage,
    aspect: VkImageAspectFlags,
    levels: u32,
    layers: u32,
    old_layout: VkImageLayout,
    new_layout: VkImageLayout,
) {
    if old_layout == new_layout || image == VK_NULL_HANDLE {
        return;
    }
    let (mut src_access, mut src_stage) = match old_layout {
        VK_IMAGE_LAYOUT_UNDEFINED | VK_IMAGE_LAYOUT_PRESENT_SRC_KHR => (0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT),
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL => (VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT),
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL => (VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT),
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL => {
            (VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT)
        }
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL => {
            (VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT)
        }
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL => {
            (VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
        }
        VK_IMAGE_LAYOUT_GENERAL => {
            (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT)
        }
        _ => (VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT),
    };

    let (mut dst_access, mut dst_stage) = match new_layout {
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL => (VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT),
        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL => (VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT),
        VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL => (
            VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        ),
        VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL => (
            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
        ),
        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL => {
            (VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
        }
        VK_IMAGE_LAYOUT_GENERAL => {
            (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT)
        }
        VK_IMAGE_LAYOUT_PRESENT_SRC_KHR => (0, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT),
        _ => (VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT),
    };
    if (aspect & crate::vk_ffi::VK_IMAGE_ASPECT_COLOR_BIT) != 0 {
        if old_layout == VK_IMAGE_LAYOUT_GENERAL {
            src_stage |= VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            src_access |= crate::vk_ffi::VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        }
        if new_layout == VK_IMAGE_LAYOUT_GENERAL {
            dst_stage |= VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            dst_access |= crate::vk_ffi::VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        }
    }
    if (aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0 {
        if old_layout == VK_IMAGE_LAYOUT_GENERAL {
            src_stage |= VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
            src_access |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        }
        if new_layout == VK_IMAGE_LAYOUT_GENERAL {
            dst_stage |= VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
            dst_access |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        }
    }

    let b = VkImageMemoryBarrier {
        sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        pNext: null(),
        srcAccessMask: src_access,
        dstAccessMask: dst_access,
        oldLayout: old_layout,
        newLayout: new_layout,
        srcQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED,
        dstQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED,
        image,
        subresourceRange: VkImageSubresourceRange {
            aspectMask: aspect,
            baseMipLevel: 0,
            levelCount: levels.max(1),
            baseArrayLayer: 0,
            layerCount: layers.max(1),
        },
    };
    vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, null(), 0, null(), 1, &b);
    let _ = (VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_ASPECT_STENCIL_BIT);
}

/// Synchronizes prior attachment or shader writes with subsequent sampling and attachment use on an image
/// staying in `VK_IMAGE_LAYOUT_GENERAL` (e.g. a mip chain sampling mip `m-1` while rendering mip `m`).
pub(crate) unsafe fn cmd_barrier_image_general_sync(
    cmd: VkCommandBuffer,
    image: VkImage,
    aspect: VkImageAspectFlags,
    levels: u32,
    layers: u32,
) {
    if image == VK_NULL_HANDLE {
        return;
    }
    let mut src_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    let mut dst_stage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    let mut src_access = VK_ACCESS_SHADER_WRITE_BIT;
    let mut dst_access = VK_ACCESS_SHADER_READ_BIT;
    if (aspect & crate::vk_ffi::VK_IMAGE_ASPECT_COLOR_BIT) != 0 {
        src_stage |= VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dst_stage |= VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        src_access |= VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        dst_access |= crate::vk_ffi::VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    }
    if (aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0 {
        src_stage |= VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        dst_stage |= VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        src_access |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        dst_access |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    }
    let b = VkImageMemoryBarrier {
        sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        pNext: null(),
        srcAccessMask: src_access,
        dstAccessMask: dst_access,
        oldLayout: VK_IMAGE_LAYOUT_GENERAL,
        newLayout: VK_IMAGE_LAYOUT_GENERAL,
        srcQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED,
        dstQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED,
        image,
        subresourceRange: VkImageSubresourceRange {
            aspectMask: aspect,
            baseMipLevel: 0,
            levelCount: levels.max(1),
            baseArrayLayer: 0,
            layerCount: layers.max(1),
        },
    };
    vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, null(), 0, null(), 1, &b);
}

unsafe fn land_pending_reports(reports: &[PendingCounterReport]) {
    if let Some(first) = reports.first() {
        static LOG_REP: AtomicBool = AtomicBool::new(false);
        if !LOG_REP.swap(true, Ordering::Relaxed) {
            log_rust_locked(format_args!(
                "[ouncevk] first land_pending_reports n={} kind={:?} addr=0x{:x}",
                reports.len(),
                first.kind,
                first.addr
            ));
        }
    }
    let tick = arm_get_system_tick();
    for r in reports {
        if r.addr == 0 {
            continue;
        }
        let mut avail = 0usize;
        let cpu = ovk_cpu_ptr_range(r.addr, &mut avail) as *mut u8;
        if cpu.is_null() {
            continue;
        }
        match r.kind {
            None => {
                if avail >= 4 {
                    core::ptr::write_volatile(cpu as *mut u32, r.val);
                }
            }
            Some(_) => {
                if avail >= 16 {
                    let rep = make_counter_report(tick);
                    let dst = cpu as *mut u64;
                    core::ptr::write_volatile(dst, rep[0]);
                    core::ptr::write_volatile(dst.add(1), rep[1]);
                }
            }
        }
    }
}

pub(crate) unsafe fn finish_completed_slot_locked(slot_idx: usize) {
    let (dev, seq, reports, bufs, mems) = {
        let mut vk = OVK_VK.lock();
        let dev = vk.dev;
        let seq = vk.slots[slot_idx].seq;
        if seq > vk.last_completed_seq {
            vk.last_completed_seq = seq;
        }
        vk.slots[slot_idx].submitted = false;
        let reports = core::mem::take(&mut vk.slots[slot_idx].pending_reports);
        let bufs = core::mem::take(&mut vk.slots[slot_idx].cleanup_bufs);
        let mems = core::mem::take(&mut vk.slots[slot_idx].cleanup_mems);
        (dev, seq, reports, bufs, mems)
    };
    let _ = seq;
    if !reports.is_empty() {
        land_pending_reports(&reports);
    }
    if !dev.is_null() {
        for b in bufs {
            if b != VK_NULL_HANDLE {
                vkDestroyBuffer(dev, b, null());
            }
        }
        for m in mems {
            if m != VK_NULL_HANDLE {
                vkFreeMemory(dev, m, null());
            }
        }
    }
    crate::ovk_vk::tex::retired_buf_views_slot_done_locked(slot_idx);
}

pub(crate) unsafe fn wait_fence_fast_unlocked(slot_idx: usize) {
    let (dev, fence, submitted) = {
        let vk = OVK_VK.lock();
        (vk.dev, vk.slots[slot_idx].fence, vk.slots[slot_idx].submitted)
    };
    if !submitted || dev.is_null() || fence == VK_NULL_HANDLE {
        return;
    }

    for tries in 0..60_000u32 {
        let guard = kanso_shims_tls_enter();
        let fst = vkGetFenceStatus(dev, fence);
        if fst == VK_SUCCESS {
            vkResetFences(dev, 1, &fence);
            finish_completed_slot_locked(slot_idx);
            kanso_shims_tls_exit(guard);
            return;
        }
        if fst != 1 {
            // != VK_NOT_READY
            if fst == VK_ERROR_DEVICE_LOST {
                DEVICE_LOST.store(true, Ordering::Release);
            }
            if WORK_ERR_LOGS.fetch_add(1, Ordering::Relaxed) < 16 {
                log_rust_locked(format_args!("[ouncevk] work fence ERROR st={}", fst));
            }
            finish_completed_slot_locked(slot_idx);
            kanso_shims_tls_exit(guard);
            return;
        }
        kanso_shims_tls_exit(guard);
        svcSleepThread(if tries < 16 { 0 } else { 50_000 });
    }
    if WORK_ERR_LOGS.fetch_add(1, Ordering::Relaxed) < 16 {
        crate::shims::core::log_rust(format_args!("[ouncevk] work fence TIMEOUT"));
    }
    let guard = kanso_shims_tls_enter();
    let mut w_rc = vkWaitForFences(dev, 1, &fence, VK_TRUE, 2_000_000_000);
    if w_rc != VK_SUCCESS {
        if w_rc == VK_ERROR_DEVICE_LOST {
            DEVICE_LOST.store(true, Ordering::Release);
        }
        let idle_rc = vkDeviceWaitIdle(dev);
        if idle_rc == VK_ERROR_DEVICE_LOST {
            DEVICE_LOST.store(true, Ordering::Release);
        }
        w_rc = vkGetFenceStatus(dev, fence);
    }
    if w_rc == VK_SUCCESS || !DEVICE_LOST.load(Ordering::Acquire) {
        let _ = vkResetFences(dev, 1, &fence);
    }
    finish_completed_slot_locked(slot_idx);
    kanso_shims_tls_exit(guard);
}

pub(crate) unsafe fn work_acquire_slot_unlocked() -> usize {
    let s = OVK_VK.lock().cur_slot;
    wait_fence_fast_unlocked(s);
    let half = OVK_UPLOAD_CAP / OVK_FIF;
    let mut ws = WORK_STATE.lock();
    ws.upload_base = s * half;
    ws.upload_limit = ws.upload_base + half;
    ws.upload_off = ws.upload_base;
    ws.slices.clear();
    ws.batch_gen = ws.batch_gen.wrapping_add(1).max(1);
    s
}

pub(crate) unsafe fn work_drain_unlocked() {
    for i in 0..OVK_FIF {
        wait_fence_fast_unlocked(i);
    }
    {
        let guard = kanso_shims_tls_enter();
        crate::ovk_vk::tex::retired_buf_views_all_done_locked();
        kanso_shims_tls_exit(guard);
    }
    OVK_VK.lock().cur_slot = 0;
    let mut ws = WORK_STATE.lock();
    ws.upload_base = 0;
    ws.upload_limit = OVK_UPLOAD_CAP;
    ws.upload_off = 0;
    ws.slices.clear();
    ws.batch_gen = ws.batch_gen.wrapping_add(1).max(1);
}

pub(crate) unsafe fn drain_work_all() {
    if DEVICE_LOST.load(Ordering::Acquire) || !OVK_VK.lock().active {
        return;
    }
    static LOG_FIN: AtomicBool = AtomicBool::new(false);
    if !LOG_FIN.swap(true, Ordering::Relaxed) {
        crate::shims::core::log_rust(format_args!("[ouncevk] first nvnQueueFinish drain"));
    }
    work_lock();
    work_drain_unlocked();
    work_unlock();
}

pub(crate) unsafe fn flush_pending_reports() {
    if DEVICE_LOST.load(Ordering::Acquire) {
        return;
    }
    let has_pending = {
        let vk = OVK_VK.lock();
        vk.active && vk.slots.iter().any(|s| s.submitted && !s.pending_reports.is_empty())
    };
    if !has_pending {
        return;
    }
    static LOG_FL: AtomicBool = AtomicBool::new(false);
    if !LOG_FL.swap(true, Ordering::Relaxed) {
        crate::shims::core::log_rust(format_args!("[ouncevk] first nvnQueueFlush report drain"));
    }
    work_lock();
    for i in 0..OVK_FIF {
        let need = {
            let vk = OVK_VK.lock();
            vk.slots[i].submitted && !vk.slots[i].pending_reports.is_empty()
        };
        if need {
            wait_fence_fast_unlocked(i);
        }
    }
    work_unlock();
}

pub(crate) unsafe fn wait_for_seq_and_drain(target_seq: u64) {
    if target_seq == 0 {
        return;
    }
    work_lock();
    for i in 0..OVK_FIF {
        let need = {
            let vk = OVK_VK.lock();
            vk.slots[i].submitted && vk.slots[i].seq <= target_seq
        };
        if need {
            wait_fence_fast_unlocked(i);
        }
    }
    work_unlock();
}

/// Non-blocking poll for `nvnSyncWait(sync, 0)`. Returns `true` if `target_seq` is satisfied.
pub(crate) unsafe fn poll_seq_nonblocking(target_seq: u64) -> bool {
    if target_seq == 0 {
        return true;
    }
    work_lock();
    for i in 0..OVK_FIF {
        let (need, dev, fence) = {
            let vk = OVK_VK.lock();
            (vk.slots[i].submitted && vk.slots[i].seq <= target_seq, vk.dev, vk.slots[i].fence)
        };
        if need && !dev.is_null() && fence != VK_NULL_HANDLE {
            let guard = kanso_shims_tls_enter();
            let fst = vkGetFenceStatus(dev, fence);
            if fst == VK_SUCCESS {
                vkResetFences(dev, 1, &fence);
                finish_completed_slot_locked(i);
            } else if fst != 1 {
                if fst == VK_ERROR_DEVICE_LOST {
                    DEVICE_LOST.store(true, Ordering::Release);
                }
                finish_completed_slot_locked(i);
            }
            kanso_shims_tls_exit(guard);
        }
    }
    let satisfied = {
        let vk = OVK_VK.lock();
        vk.last_completed_seq >= target_seq || !vk.slots.iter().any(|s| s.submitted && s.seq <= target_seq)
    };
    work_unlock();
    satisfied
}

pub(crate) unsafe fn begin_work_cmd_locked(slot: usize) -> VkCommandBuffer {
    let cmd = OVK_VK.lock().slots[slot].cmd;
    let bi = VkCommandBufferBeginInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        pNext: null(),
        flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        pInheritanceInfo: null(),
    };
    vkResetCommandBuffer(cmd, 0);
    vkBeginCommandBuffer(cmd, &bi);
    cmd
}

pub(crate) unsafe fn submit_work_cmd_sync_locked(slot: usize) {
    let (dev, q, cmd, fence) = {
        let vk = OVK_VK.lock();
        (vk.dev, vk.q, vk.slots[slot].cmd, vk.slots[slot].fence)
    };
    vkEndCommandBuffer(cmd);
    let si = VkSubmitInfo {
        sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
        pNext: null(),
        waitSemaphoreCount: 0,
        pWaitSemaphores: null(),
        pWaitDstStageMask: null(),
        commandBufferCount: 1,
        pCommandBuffers: &cmd,
        signalSemaphoreCount: 0,
        pSignalSemaphores: null(),
    };
    set_ovk_abort_ctx("vkQueueSubmit(sync)");
    let sub_rc = vkQueueSubmit(q, 1, &si, fence);
    clear_ovk_abort_ctx();
    if sub_rc == VK_SUCCESS {
        gpu_sync_wait_log(dev, fence, "sync");
    }
    let w_rc = if sub_rc == VK_SUCCESS {
        vkWaitForFences(dev, 1, &fence, VK_TRUE, 3_000_000_000)
    } else {
        VK_ERROR_DEVICE_LOST
    };
    if sub_rc == VK_ERROR_DEVICE_LOST || w_rc == VK_ERROR_DEVICE_LOST {
        DEVICE_LOST.store(true, Ordering::Release);
    }
    if w_rc == VK_SUCCESS {
        vkResetFences(dev, 1, &fence);
    } else if WORK_ERR_LOGS.fetch_add(1, Ordering::Relaxed) < 16 {
        log_rust_locked(format_args!("[ouncevk] work submit/fence ERROR sub={} wait={}", sub_rc, w_rc));
    }
    finish_completed_slot_locked(slot);
    let mut ws = WORK_STATE.lock();
    ws.upload_off = ws.upload_base;
    ws.slices.clear();
}

pub(crate) unsafe fn submit_work_slot_async_locked(sc: &mut OvkSubmitCtx) -> i32 {
    let (q, cmd, fence, seq) = {
        let mut vk = OVK_VK.lock();
        let next_seq = vk.submit_seq.wrapping_add(1).max(1);
        vk.submit_seq = next_seq;
        let s = sc.slot;
        vk.slots[s].seq = next_seq;
        vk.slots[s].pending_reports = core::mem::take(&mut sc.pending_reports);
        vk.slots[s].cleanup_bufs = core::mem::take(&mut sc.cleanup_bufs);
        vk.slots[s].cleanup_mems = core::mem::take(&mut sc.cleanup_mems);
        (vk.q, vk.slots[s].cmd, vk.slots[s].fence, next_seq)
    };
    let _ = seq;
    vkEndCommandBuffer(cmd);
    let si = VkSubmitInfo {
        sType: VK_STRUCTURE_TYPE_SUBMIT_INFO,
        pNext: null(),
        waitSemaphoreCount: 0,
        pWaitSemaphores: null(),
        pWaitDstStageMask: null(),
        commandBufferCount: 1,
        pCommandBuffers: &cmd,
        signalSemaphoreCount: 0,
        pSignalSemaphores: null(),
    };
    set_ovk_abort_ctx("vkQueueSubmit(sync)");
    let sub_rc = vkQueueSubmit(q, 1, &si, fence);
    clear_ovk_abort_ctx();
    if sub_rc == VK_ERROR_DEVICE_LOST {
        DEVICE_LOST.store(true, Ordering::Release);
    }
    if sub_rc == VK_SUCCESS && GPU_SYNC.load(Ordering::Relaxed) {
        let dev = OVK_VK.lock().dev;
        gpu_sync_wait_log(dev, fence, "async");
    }
    if sub_rc == VK_SUCCESS {
        let mut vk = OVK_VK.lock();
        vk.slots[sc.slot].submitted = true;
        vk.cur_slot = (sc.slot + 1) % OVK_FIF;
    } else {
        if WORK_ERR_LOGS.fetch_add(1, Ordering::Relaxed) < 16 {
            log_rust_locked(format_args!("[ouncevk] work async submit ERROR sub={}", sub_rc));
        }
        finish_completed_slot_locked(sc.slot);
    }
    let mut ws = WORK_STATE.lock();
    ws.upload_off = ws.upload_base;
    ws.slices.clear();
    sub_rc
}

pub(crate) unsafe fn flush_work_cmd_locked(sc: &mut OvkSubmitCtx, reset_desc_pool: bool) {
    let _phase = crate::ovk_vk::progress::enter(crate::ovk_vk::progress::Phase::SyncWait);
    crate::ovk_vk::cmd_capture::watch_flush(sc);
    crate::ovk_vk::draw::end_rp_locked(sc);
    submit_work_cmd_sync_locked(sc.slot);
    crate::ovk_vk::cmd_capture::watch_flushed();
    if reset_desc_pool {
        let (dev, dp) = {
            let vk = OVK_VK.lock();
            (vk.dev, vk.slots[sc.slot].desc_pool)
        };
        if dp != VK_NULL_HANDLE {
            vkResetDescriptorPool(dev, dp, 0);
        }
    }
    sc.cur_pipe = VK_NULL_HANDLE;
    sc.cur_pipe_layout = VK_NULL_HANDLE;
    sc.dyn_vp_set = false;
    sc.dyn_sc_set = false;
    sc.dyn_blend_set = false;
    sc.dyn_stencil_set = false;
    sc.flush_count += 1;
    sc.cmd = begin_work_cmd_locked(sc.slot);
    sc.upload_off = WORK_STATE.lock().upload_off;
    // A draw can be in progress during this flush: give the new command buffer the depth bounds state it had.
    crate::ovk_vk::depth_bounds::reapply_after_begin(sc);
}

pub fn upload_ptr_base() -> *mut u8 {
    WORK_STATE.lock().upload_ptr
}

pub fn upload_buf_handle() -> VkBuffer {
    WORK_STATE.lock().upload_buf
}

/// The bytes of the staging buffer that one frame slot has in all (not what is free now).
pub fn upload_share() -> usize {
    let ws = WORK_STATE.lock();
    ws.upload_limit.saturating_sub(ws.upload_base)
}

pub fn current_upload_remaining() -> usize {
    let ws = WORK_STATE.lock();
    ws.upload_limit.saturating_sub(ws.upload_off)
}

pub(crate) unsafe fn alloc_upload_locked(bytes: usize, align: usize, init_data: *const u8) -> Option<usize> {
    let a = if align > 0 { align } else { 256 };
    let aligned = align_up_usize(if bytes > 0 { bytes } else { 256 }, a);
    let mut ws = WORK_STATE.lock();
    if aligned > ws.upload_limit.saturating_sub(ws.upload_base) || ws.upload_off + aligned > ws.upload_limit {
        return None;
    }
    crate::ovk_vk::progress::uploaded(aligned);
    let off = ws.upload_off;
    ws.upload_off += aligned;
    if !ws.upload_ptr.is_null() {
        if !init_data.is_null() && bytes > 0 {
            core::ptr::copy_nonoverlapping(init_data, ws.upload_ptr.add(off), bytes);
            crate::ovk_vk::upload_stats::STATS.copied(bytes as u64);
        }
        if aligned > bytes {
            core::ptr::write_bytes(ws.upload_ptr.add(off + bytes), 0, aligned - bytes);
            crate::ovk_vk::upload_stats::STATS.copied((aligned - bytes) as u64);
        }
    }
    Some(off)
}

pub(crate) unsafe fn alloc_upload_sc_locked(
    sc: Option<&mut OvkSubmitCtx>,
    size: usize,
    min_alloc: usize,
    init_data: *const u8,
) -> Option<usize> {
    let real_sz = size.max(min_alloc);
    let aligned = align_up_usize(if real_sz > 0 { real_sz } else { 256 }, 256);
    let need_flush = {
        let ws = WORK_STATE.lock();
        if aligned > ws.upload_limit.saturating_sub(ws.upload_base) {
            return None;
        }
        ws.upload_off + aligned > ws.upload_limit
    };
    if need_flush {
        let sc_ref = sc?;
        crate::ovk_vk::upload_stats::STATS.ring_flush();
        flush_work_cmd_locked(sc_ref, false);
    }
    crate::ovk_vk::progress::uploaded(aligned);
    let mut ws = WORK_STATE.lock();
    let off = ws.upload_off;
    ws.upload_off += aligned;
    if !ws.upload_ptr.is_null() {
        if !init_data.is_null() && size > 0 {
            core::ptr::copy_nonoverlapping(init_data, ws.upload_ptr.add(off), size);
            crate::ovk_vk::upload_stats::STATS.copied(size as u64);
        }
        if real_sz > size {
            let zlen = (real_sz - size).min(crate::ovk_vk::uniform_space::ZERO_TAIL);
            core::ptr::write_bytes(ws.upload_ptr.add(off + size), 0, zlen);
            crate::ovk_vk::upload_stats::STATS.copied(zlen as u64);
        }
    }
    Some(off)
}

/// Fast batch upload-slice lookup (exact or sub-range) without guest reads or hashing.
pub(crate) fn try_get_cached_slice(gpu_addr: u64, size: usize, cache_align: usize, min_alloc: usize) -> Option<usize> {
    let requested = size.min(8 * 1024 * 1024);
    if requested == 0 {
        return None;
    }
    WORK_STATE.lock().slices.get(gpu_addr, requested, cache_align, min_alloc)
}

/// Copies `size` bytes at `gpu_addr` into the upload buffer, taking at least `min_alloc` bytes, or gives the offset
/// of the copy made earlier in this slot. `cache_align` is the alignment a copy made earlier must have to be used.
/// `site` names what the draw reads the slice as (`upload_stats`).
pub(crate) unsafe fn upload_slice_cached_locked(
    sc: Option<&mut OvkSubmitCtx>,
    gpu_addr: u64,
    size: usize,
    min_alloc: usize,
    cache_align: usize,
    site: crate::ovk_vk::upload_stats::Source,
) -> Option<usize> {
    // An explicit range already copied into this batch needs no pool lookup or guest read.
    // A zero size means the rest of the pool, which must be resolved first.
    let requested = size.min(8 * 1024 * 1024);
    if requested != 0 {
        if let Some(off) = WORK_STATE.lock().slices.get(gpu_addr, requested, cache_align, min_alloc) {
            return Some(off);
        }
    }
    let mut avail = 0usize;
    let src = ovk_cpu_ptr_range(gpu_addr, &mut avail);
    if src.is_null() || avail == 0 {
        return None;
    }
    let mut copy_sz = if size == 0 || size > avail { avail } else { size };
    if copy_sz > (8 * 1024 * 1024) {
        copy_sz = 8 * 1024 * 1024;
    }
    if copy_sz != requested {
        if let Some(off) = WORK_STATE.lock().slices.get(gpu_addr, copy_sz, cache_align, min_alloc) {
            return Some(off);
        }
    }
    let off = crate::ovk_vk::upload_stats::with_source(site, 0, gpu_addr, || {
        let real_sz = copy_sz.max(min_alloc);
        let aligned = align_up_usize(if real_sz > 0 { real_sz } else { 256 }, 256);
        let need_flush = {
            let mut ws = WORK_STATE.lock();
            if aligned > ws.upload_limit.saturating_sub(ws.upload_base) {
                return None;
            }
            if ws.upload_off + aligned <= ws.upload_limit {
                crate::ovk_vk::progress::uploaded(aligned);
                let off = ws.upload_off;
                ws.upload_off += aligned;
                if !ws.upload_ptr.is_null() {
                    if copy_sz > 0 {
                        core::ptr::copy_nonoverlapping(src, ws.upload_ptr.add(off), copy_sz);
                        crate::ovk_vk::upload_stats::STATS.copied(copy_sz as u64);
                    }
                    if real_sz > copy_sz {
                        let zlen = (real_sz - copy_sz).min(crate::ovk_vk::uniform_space::ZERO_TAIL);
                        core::ptr::write_bytes(ws.upload_ptr.add(off + copy_sz), 0, zlen);
                        crate::ovk_vk::upload_stats::STATS.copied(zlen as u64);
                    }
                }
                ws.slices.insert(gpu_addr, copy_sz, off, min_alloc);
                return Some(off);
            }
            true
        };
        if need_flush {
            let sc_ref = sc?;
            crate::ovk_vk::upload_stats::STATS.ring_flush();
            flush_work_cmd_locked(sc_ref, false);
        }
        crate::ovk_vk::progress::uploaded(aligned);
        let mut ws = WORK_STATE.lock();
        let off = ws.upload_off;
        ws.upload_off += aligned;
        if !ws.upload_ptr.is_null() {
            if copy_sz > 0 {
                core::ptr::copy_nonoverlapping(src, ws.upload_ptr.add(off), copy_sz);
                crate::ovk_vk::upload_stats::STATS.copied(copy_sz as u64);
            }
            if real_sz > copy_sz {
                let zlen = (real_sz - copy_sz).min(crate::ovk_vk::uniform_space::ZERO_TAIL);
                core::ptr::write_bytes(ws.upload_ptr.add(off + copy_sz), 0, zlen);
                crate::ovk_vk::upload_stats::STATS.copied(zlen as u64);
            }
        }
        ws.slices.insert(gpu_addr, copy_sz, off, min_alloc);
        Some(off)
    })?;
    Some(off)
}

pub(crate) unsafe fn ensure_cap_buffer_locked(needed: usize) -> Option<(*mut u8, VkBuffer)> {
    if needed == 0 {
        return None;
    }
    let dev = OVK_VK.lock().dev;
    if dev.is_null() {
        return None;
    }
    let mut ws = WORK_STATE.lock();
    if ws.cap_buf != VK_NULL_HANDLE && ws.cap_size >= needed && !ws.cap_ptr.is_null() {
        return Some((ws.cap_ptr, ws.cap_buf));
    }
    if ws.cap_buf != VK_NULL_HANDLE {
        vkDestroyBuffer(dev, ws.cap_buf, null());
        ws.cap_buf = VK_NULL_HANDLE;
    }
    if ws.cap_mem != VK_NULL_HANDLE {
        if !ws.cap_ptr.is_null() {
            vkUnmapMemory(dev, ws.cap_mem);
            ws.cap_ptr = null_mut();
        }
        vkFreeMemory(dev, ws.cap_mem, null());
        ws.cap_mem = VK_NULL_HANDLE;
    }
    ws.cap_size = 0;
    drop(ws);

    let (buf, mem) = create_buffer(
        needed as u64,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    )?;
    let mut mapped = null_mut();
    if vkMapMemory(dev, mem, 0, needed as u64, 0, &mut mapped) != VK_SUCCESS || mapped.is_null() {
        vkDestroyBuffer(dev, buf, null());
        vkFreeMemory(dev, mem, null());
        return None;
    }
    let mut ws = WORK_STATE.lock();
    ws.cap_buf = buf;
    ws.cap_mem = mem;
    ws.cap_ptr = mapped as *mut u8;
    ws.cap_size = needed;
    Some((ws.cap_ptr, buf))
}

pub(crate) unsafe fn init_resources() -> bool {
    if RES_READY.load(Ordering::Acquire) {
        return true;
    }
    let (dev, phys) = {
        let vk = OVK_VK.lock();
        (vk.dev, vk.phys)
    };
    let cmd_pool = WORK_STATE.lock().cmd_pool;
    if dev.is_null() || phys.is_null() || cmd_pool == VK_NULL_HANDLE {
        return false;
    }

    let guard = kanso_shims_tls_enter();
    if RES_READY.load(Ordering::Acquire) {
        kanso_shims_tls_exit(guard);
        return true;
    }

    let mp = {
        let mut vk = OVK_VK.lock();
        vkGetPhysicalDeviceMemoryProperties(phys, &mut vk.mem_props);
        vk.mem_props
    };

    let mut work_cmds = [null_mut(); OVK_FIF];
    let cbai = VkCommandBufferAllocateInfo {
        sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        pNext: null(),
        commandPool: cmd_pool,
        level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        commandBufferCount: OVK_FIF as u32,
    };
    if vkAllocateCommandBuffers(dev, &cbai, work_cmds.as_mut_ptr()) != VK_SUCCESS {
        kanso_shims_tls_exit(guard);
        return false;
    }

    let fci = VkFenceCreateInfo { sType: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, pNext: null(), flags: 0 };
    for i in 0..OVK_FIF {
        let mut f = VK_NULL_HANDLE;
        if vkCreateFence(dev, &fci, null(), &mut f) != VK_SUCCESS {
            kanso_shims_tls_exit(guard);
            return false;
        }
        let mut vk = OVK_VK.lock();
        vk.slots[i].cmd = work_cmds[i];
        vk.slots[i].fence = f;
        vk.slots[i].submitted = false;
    }

    let up_usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT
        | VK_BUFFER_USAGE_TRANSFER_DST_BIT
        | VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT
        | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT
        | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT
        | VK_BUFFER_USAGE_INDEX_BUFFER_BIT
        | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
        | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    let Some((up_buf, up_mem, up_flags)) = create_host_buffer(OVK_UPLOAD_CAP as u64, up_usage) else {
        kanso_shims_tls_exit(guard);
        return false;
    };
    let mut mem_types_desc = alloc::string::String::new();
    let mt_cnt = (mp.memoryTypeCount as usize).min(mp.memoryTypes.len());
    for i in 0..mt_cnt {
        use core::fmt::Write;
        if i > 0 {
            mem_types_desc.push(' ');
        }
        let mt = mp.memoryTypes[i];
        let _ = write!(mem_types_desc, "{i}:0x{:x}@h{}", mt.propertyFlags, mt.heapIndex);
    }
    log_rust_locked(format_args!("[ouncevk] upload_buf mem_flags=0x{:x} mem_types=[{}]", up_flags, mem_types_desc));
    let mut up_ptr = null_mut();
    if vkMapMemory(dev, up_mem, 0, OVK_UPLOAD_CAP as u64, 0, &mut up_ptr) != VK_SUCCESS || up_ptr.is_null() {
        vkDestroyBuffer(dev, up_buf, null());
        vkFreeMemory(dev, up_mem, null());
        kanso_shims_tls_exit(guard);
        return false;
    }
    core::ptr::write_bytes(up_ptr as *mut u8, 0, OVK_UPLOAD_CAP);
    let prealloc_slices = SliceCache::new_preallocated();
    let old_slices = {
        let mut ws = WORK_STATE.lock();
        ws.upload_buf = up_buf;
        ws.upload_mem = up_mem;
        ws.upload_ptr = up_ptr as *mut u8;
        ws.upload_base = 0;
        ws.upload_limit = OVK_UPLOAD_CAP;
        ws.upload_off = 0;
        if ws.slices.buckets.is_empty() {
            Some(core::mem::replace(&mut ws.slices, prealloc_slices))
        } else {
            None
        }
    };
    drop(old_slices);

    let Some((dummy_buf, dummy_mem)) = create_buffer(
        65536,
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT
            | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT
            | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT
            | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    ) else {
        kanso_shims_tls_exit(guard);
        return false;
    };
    let mut dptr = null_mut();
    if vkMapMemory(dev, dummy_mem, 0, 65536, 0, &mut dptr) == VK_SUCCESS && !dptr.is_null() {
        core::ptr::write_bytes(dptr as *mut u8, 0, 65536);
        vkUnmapMemory(dev, dummy_mem);
    }

    let Some((support_buf, support_mem)) = create_buffer(
        OVK_SUPPORT_BUF_SIZE as u64,
        VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    ) else {
        vkDestroyBuffer(dev, dummy_buf, null());
        vkFreeMemory(dev, dummy_mem, null());
        kanso_shims_tls_exit(guard);
        return false;
    };
    let mut sptr = null_mut();
    if vkMapMemory(dev, support_mem, 0, OVK_SUPPORT_BUF_SIZE as u64, 0, &mut sptr) == VK_SUCCESS && !sptr.is_null() {
        fill_default_support_buffer(core::slice::from_raw_parts_mut(sptr as *mut u8, OVK_SUPPORT_BUF_SIZE));
        vkUnmapMemory(dev, support_mem);
    }
    let mut dummy_texel_view: VkBufferView = VK_NULL_HANDLE;
    let bvci = VkBufferViewCreateInfo {
        sType: VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
        pNext: null(),
        flags: 0,
        buffer: dummy_buf,
        format: VK_FORMAT_R32_UINT,
        offset: 0,
        range: 65536,
    };
    let _ = vkCreateBufferView(dev, &bvci as *const _ as *const core::ffi::c_void, null(), &mut dummy_texel_view);

    let pool_sizes = [
        VkDescriptorPoolSize { type_: VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, descriptorCount: 16384 },
        VkDescriptorPoolSize { type_: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount: 4096 },
        VkDescriptorPoolSize { type_: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, descriptorCount: 16384 },
        VkDescriptorPoolSize { type_: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, descriptorCount: 8192 },
        VkDescriptorPoolSize { type_: VK_DESCRIPTOR_TYPE_SAMPLER, descriptorCount: 8192 },
        VkDescriptorPoolSize { type_: VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, descriptorCount: 1024 },
        VkDescriptorPoolSize { type_: VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, descriptorCount: 4096 },
        VkDescriptorPoolSize { type_: VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, descriptorCount: 2048 },
    ];
    let dpci = VkDescriptorPoolCreateInfo {
        sType: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        pNext: null(),
        flags: 0,
        maxSets: 16384,
        poolSizeCount: pool_sizes.len() as u32,
        pPoolSizes: pool_sizes.as_ptr(),
    };
    for i in 0..OVK_FIF {
        let mut dp = VK_NULL_HANDLE;
        if vkCreateDescriptorPool(dev, &dpci, null(), &mut dp) != VK_SUCCESS {
            kanso_shims_tls_exit(guard);
            return false;
        }
        OVK_VK.lock().slots[i].desc_pool = dp;
    }

    let dslci = VkDescriptorSetLayoutCreateInfo {
        sType: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        pNext: null(),
        flags: 0,
        bindingCount: 0,
        pBindings: null(),
    };
    let mut empty_dsl = VK_NULL_HANDLE;
    if vkCreateDescriptorSetLayout(dev, &dslci, null(), &mut empty_dsl) != VK_SUCCESS {
        kanso_shims_tls_exit(guard);
        return false;
    }

    let ici = VkImageCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        pNext: null(),
        flags: 0,
        imageType: VK_IMAGE_TYPE_2D,
        format: VK_FORMAT_R8G8B8A8_UNORM,
        extent: VkExtent3D { width: 1, height: 1, depth: 1 },
        mipLevels: 1,
        arrayLayers: 1,
        samples: VK_SAMPLE_COUNT_1_BIT,
        tiling: VK_IMAGE_TILING_OPTIMAL,
        usage: VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
        sharingMode: VK_SHARING_MODE_EXCLUSIVE,
        queueFamilyIndexCount: 0,
        pQueueFamilyIndices: null(),
        initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
    };
    let mut dummy_img = VK_NULL_HANDLE;
    let mut dummy_img_mem = VK_NULL_HANDLE;
    let mut dummy_view = VK_NULL_HANDLE;
    if vkCreateImage(dev, &ici, null(), &mut dummy_img) == VK_SUCCESS {
        let mut req = VkMemoryRequirements::default();
        vkGetImageMemoryRequirements(dev, dummy_img, &mut req);
        let mt = find_mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if mt >= 0 {
            let mai = VkMemoryAllocateInfo {
                sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                pNext: null(),
                allocationSize: req.size,
                memoryTypeIndex: mt as u32,
            };
            if vkAllocateMemory(dev, &mai, null(), &mut dummy_img_mem) == VK_SUCCESS
                && vkBindImageMemory(dev, dummy_img, dummy_img_mem, 0) == VK_SUCCESS
            {
                let ivci = VkImageViewCreateInfo {
                    sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                    pNext: null(),
                    flags: 0,
                    image: dummy_img,
                    viewType: VK_IMAGE_VIEW_TYPE_2D,
                    format: VK_FORMAT_R8G8B8A8_UNORM,
                    components: VkComponentMapping::default(),
                    subresourceRange: VkImageSubresourceRange {
                        aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                        baseMipLevel: 0,
                        levelCount: 1,
                        baseArrayLayer: 0,
                        layerCount: 1,
                    },
                };
                let _ = vkCreateImageView(dev, &ivci, null(), &mut dummy_view);

                let white: u32 = 0xFFFF_FFFF;
                core::ptr::copy_nonoverlapping(&white as *const u32 as *const u8, up_ptr as *mut u8, 4);
                let cmd = begin_work_cmd_locked(0);
                cmd_barrier_image(
                    cmd,
                    dummy_img,
                    VK_IMAGE_ASPECT_COLOR_BIT,
                    1,
                    1,
                    VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                );
                let bic = VkBufferImageCopy {
                    bufferOffset: 0,
                    bufferRowLength: 0,
                    bufferImageHeight: 0,
                    imageSubresource: VkImageSubresourceLayers {
                        aspectMask: VK_IMAGE_ASPECT_COLOR_BIT,
                        mipLevel: 0,
                        baseArrayLayer: 0,
                        layerCount: 1,
                    },
                    imageOffset: VkOffset3D { x: 0, y: 0, z: 0 },
                    imageExtent: VkExtent3D { width: 1, height: 1, depth: 1 },
                };
                vkCmdCopyBufferToImage(cmd, up_buf, dummy_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
                cmd_barrier_image(
                    cmd,
                    dummy_img,
                    VK_IMAGE_ASPECT_COLOR_BIT,
                    1,
                    1,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                );
                submit_work_cmd_sync_locked(0);
            }
        }
    }

    let sci = VkSamplerCreateInfo {
        sType: VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        pNext: null(),
        flags: 0,
        magFilter: VK_FILTER_LINEAR,
        minFilter: VK_FILTER_LINEAR,
        mipmapMode: VK_SAMPLER_MIPMAP_MODE_LINEAR,
        addressModeU: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        addressModeV: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        addressModeW: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        mipLodBias: 0.0,
        anisotropyEnable: 0,
        maxAnisotropy: 1.0,
        compareEnable: 0,
        compareOp: 0,
        minLod: 0.0,
        maxLod: 16.0,
        borderColor: 0,
        unnormalizedCoordinates: 0,
    };
    let mut dummy_sampler = VK_NULL_HANDLE;
    let _ = vkCreateSampler(dev, &sci, null(), &mut dummy_sampler);

    {
        let mut vk = OVK_VK.lock();
        vk.empty_dsl = empty_dsl;
        vk.dummy_buf = dummy_buf;
        vk.dummy_buf_mem = dummy_mem;
        vk.support_buf = support_buf;
        vk.support_buf_mem = support_mem;
        vk.dummy_img = dummy_img;
        vk.dummy_img_mem = dummy_img_mem;
        vk.dummy_view = dummy_view;
        vk.dummy_storage_img = dummy_img;
        vk.dummy_storage_mem = dummy_img_mem;
        vk.dummy_storage_view = dummy_view;
        vk.dummy_texel_view = dummy_texel_view;
        vk.dummy_sampler = dummy_sampler;
        vk.cur_slot = 0;
        if let Some(r) = vk.replay.as_mut() {
            r.reset();
        } else {
            vk.replay = Some(crate::ovk_vk::replay::new_boxed_replay_state());
        }
    }

    crate::ovk_vk::upscale::upscale_init_locked();
    DEVICE_LOST.store(false, Ordering::Release);
    // What the driver does at the near plane: one measurement for each start, in the log.
    crate::ovk_vk::clip_probe::run_locked();
    crate::ovk_vk::upload_stats::STATS.start_window(crate::ovk_vk::progress::now_ms());
    RES_READY.store(true, Ordering::Release);
    kanso_shims_tls_exit(guard);
    let _ = OVK_MAX_SW_IMAGES;
    true
}

pub(crate) unsafe fn shutdown_resources() {
    if !RES_READY.load(Ordering::Acquire) {
        return;
    }
    work_lock();
    let guard = kanso_shims_tls_enter();
    if !RES_READY.load(Ordering::Acquire) {
        kanso_shims_tls_exit(guard);
        work_unlock();
        return;
    }
    let dev = OVK_VK.lock().dev;
    if !dev.is_null() {
        let _ = vkDeviceWaitIdle(dev);
        crate::ovk_vk::pipe::destroy_pipe_caches_locked();
        crate::ovk_vk::upscale::upscale_shutdown_locked();
        crate::ovk_vk::toast::toast_shutdown();
        crate::ovk_vk::tensor::tensor_shutdown_locked();

        let slot_cnt = NVN_TABLES.lock().tex_slots.len();
        for i in 0..slot_cnt {
            crate::ovk_vk::tex::destroy_slot_view_locked(i);
        }
        let tex_ptrs: Vec<*mut crate::ovk_types::OunceTexture> = {
            let mut tbl = NVN_TABLES.lock();
            tbl.textures
                .iter_mut()
                .filter(|t| t.in_use)
                .map(|t| &mut **t as *mut crate::ovk_types::OunceTexture)
                .collect()
        };
        for tp in tex_ptrs {
            crate::ovk_vk::tex::destroy_texture_work_locked(tp);
        }
        crate::ovk_vk::mem::mem_shutdown_locked();
        crate::ovk_vk::shader::destroy_shader_cache_locked();

        let mut vk = OVK_VK.lock();
        if vk.dummy_sampler != VK_NULL_HANDLE {
            vkDestroySampler(dev, vk.dummy_sampler, null());
        }
        if vk.dummy_view != VK_NULL_HANDLE {
            vkDestroyImageView(dev, vk.dummy_view, null());
        }
        if vk.dummy_img != VK_NULL_HANDLE {
            vkDestroyImage(dev, vk.dummy_img, null());
        }
        if vk.dummy_img_mem != VK_NULL_HANDLE {
            vkFreeMemory(dev, vk.dummy_img_mem, null());
        }
        if vk.empty_dsl != VK_NULL_HANDLE {
            vkDestroyDescriptorSetLayout(dev, vk.empty_dsl, null());
        }
        for slot in vk.slots.iter_mut() {
            if slot.desc_pool != VK_NULL_HANDLE {
                vkDestroyDescriptorPool(dev, slot.desc_pool, null());
            }
            if slot.fence != VK_NULL_HANDLE {
                vkDestroyFence(dev, slot.fence, null());
            }
            *slot = crate::ovk_types::OvkWorkSlot::default();
        }
        if vk.dummy_buf != VK_NULL_HANDLE {
            if vk.dummy_texel_view != VK_NULL_HANDLE {
                vkDestroyBufferView(dev, vk.dummy_texel_view, null());
            }
            vkDestroyBuffer(dev, vk.dummy_buf, null());
        }
        if vk.dummy_buf_mem != VK_NULL_HANDLE {
            vkFreeMemory(dev, vk.dummy_buf_mem, null());
        }
        if vk.support_buf != VK_NULL_HANDLE {
            vkDestroyBuffer(dev, vk.support_buf, null());
        }
        if vk.support_buf_mem != VK_NULL_HANDLE {
            vkFreeMemory(dev, vk.support_buf_mem, null());
        }
        vk.dummy_sampler = VK_NULL_HANDLE;
        vk.dummy_view = VK_NULL_HANDLE;
        vk.dummy_texel_view = VK_NULL_HANDLE;
        vk.gpu_written_ssbos.clear();
        crate::ovk_vk::draw::GPU_WRITTEN_SSBOS_LEN.store(0, Ordering::Relaxed);
        vk.dummy_img = VK_NULL_HANDLE;
        vk.dummy_img_mem = VK_NULL_HANDLE;
        vk.empty_dsl = VK_NULL_HANDLE;
        vk.dummy_buf = VK_NULL_HANDLE;
        vk.dummy_buf_mem = VK_NULL_HANDLE;
        vk.support_buf = VK_NULL_HANDLE;
        vk.support_buf_mem = VK_NULL_HANDLE;
    }

    {
        let mut ws = WORK_STATE.lock();
        if !dev.is_null() {
            if ws.upload_buf != VK_NULL_HANDLE {
                vkDestroyBuffer(dev, ws.upload_buf, null());
            }
            if ws.upload_mem != VK_NULL_HANDLE {
                if !ws.upload_ptr.is_null() {
                    vkUnmapMemory(dev, ws.upload_mem);
                }
                vkFreeMemory(dev, ws.upload_mem, null());
            }
            if ws.cap_buf != VK_NULL_HANDLE {
                vkDestroyBuffer(dev, ws.cap_buf, null());
            }
            if ws.cap_mem != VK_NULL_HANDLE {
                if !ws.cap_ptr.is_null() {
                    vkUnmapMemory(dev, ws.cap_mem);
                }
                vkFreeMemory(dev, ws.cap_mem, null());
            }
            for slab in ws.const_slabs.drain(..) {
                if slab.buf != VK_NULL_HANDLE {
                    vkDestroyBuffer(dev, slab.buf, null());
                }
                if slab.mem != VK_NULL_HANDLE {
                    if !slab.ptr.is_null() {
                        vkUnmapMemory(dev, slab.mem);
                    }
                    vkFreeMemory(dev, slab.mem, null());
                }
            }
        }
        *ws = WorkBufState::new();
    }
    RES_READY.store(false, Ordering::Release);
    DEVICE_LOST.store(false, Ordering::Release);
    kanso_shims_tls_exit(guard);
    work_unlock();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_support_buffer_sets_unit_render_scales_and_zero_frag_count() {
        let mut buf = [0xAAu8; OVK_SUPPORT_BUF_SIZE];
        fill_default_support_buffer(&mut buf);

        let frag_cnt = i32::from_le_bytes(buf[176..180].try_into().unwrap());
        assert_eq!(frag_cnt, 0);

        let scale0 = f32::from_le_bytes(buf[192..196].try_into().unwrap());
        assert_eq!(scale0, 1.0);

        let last_off = 192 + 72 * 16;
        for lane in 0..4 {
            let v = f32::from_le_bytes(buf[last_off + lane * 4..last_off + lane * 4 + 4].try_into().unwrap());
            assert_eq!(v, 1.0);
        }

        assert!(buf[1360..1380].iter().all(|&b| b == 0));
    }

    #[test]
    fn uniform_reuse_requires_the_same_data_length_and_enough_zero_padding() {
        let mut cache = SliceCache::new();
        cache.insert(0x4000, 576, 0, 4352);
        // A shorter uniform at the same address must not see the old payload in its zero tail.
        assert_eq!(cache.get(0x4000, 144, 256, 4352), None);
        assert_eq!(cache.get(0x4000, 576, 256, 4864), None);
        assert_eq!(cache.get(0x4000, 576, 256, 4352), Some(0));
        assert_eq!(cache.get(0x4000, 512, 256, 256), Some(0));
        cache.invalidate_range(0x4000 + 576, 256);
        assert_eq!(cache.get(0x4000, 576, 256, 4352), Some(0));
    }

    #[test]
    fn slice_cache_range_invalidation_keeps_unrelated_slices_and_updates_in_place() {
        // Measured in build/runs/2026-12-09-bdsp40/loader.log: BDSP updates small UBOs ~500-1000x
        // per frame and uploads >128 distinct slices per frame. Full cache invalidation forced
        // 117 MiB/frame of redundant vertex/SSBO re-uploads and 3.1 synchronous ring flushes.
        let mut cache = SliceCache::new();
        for i in 0..500u64 {
            let addr = 0x1_0000_0000 + i * 0x10000;
            cache.insert(addr, 4096, (i as usize) * 256, 4096);
        }
        for i in 0..500u64 {
            let addr = 0x1_0000_0000 + i * 0x10000;
            assert_eq!(cache.get(addr, 4096, 256, 4096), Some((i as usize) * 256));
        }

        // Alignment mismatch rejects hit, smaller align hits.
        cache.insert(0x2_0000_0000, 1024, 128, 1024);
        assert_eq!(cache.get(0x2_0000_0000, 1024, 256, 1024), None);
        assert_eq!(cache.get(0x2_0000_0000, 1024, 128, 1024), Some(128));

        // UpdateUbo touching [0x1_000a_0800 .. +256) invalidates only entry 10.
        let ubo_addr = 0x1_0000_0000 + 10 * 0x10000 + 0x800;
        cache.invalidate_range(ubo_addr, 256);
        assert_eq!(cache.get(0x1_0000_0000 + 10 * 0x10000, 4096, 256, 4096), None);
        assert_eq!(cache.get(0x1_0000_0000 + 9 * 0x10000, 4096, 256, 4096), Some(9 * 256));
        assert_eq!(cache.get(0x1_0000_0000 + 11 * 0x10000, 4096, 256, 4096), Some(11 * 256));

        // Re-inserting an invalidated address reuses its slot in-place.
        let keys_before = cache.keys.len();
        cache.insert(0x1_0000_0000 + 10 * 0x10000, 4096, 0xABC00, 4096);
        assert_eq!(cache.keys.len(), keys_before);
        assert_eq!(cache.get(0x1_0000_0000 + 10 * 0x10000, 4096, 256, 4096), Some(0xABC00));
    }

    #[test]
    fn fast_hash_bytes_is_deterministic_and_sensitive_to_every_byte() {
        for len in [71usize, 259] {
            let mut data = vec![0u8; len];
            for (i, b) in data.iter_mut().enumerate() {
                *b = (i as u8).wrapping_mul(13).wrapping_add(7);
            }
            let base = fast_hash_bytes(&data);
            assert_eq!(base, fast_hash_bytes(&data));
            assert_ne!(base, fast_hash_bytes(&[]));
            for i in 0..data.len() {
                data[i] ^= 0x01;
                assert_ne!(fast_hash_bytes(&data), base, "bit flip at byte {i} (len {len}) collided");
                data[i] ^= 0x01;
            }
        }
    }

    #[test]
    fn reusing_an_overlapping_slot_invalidates_the_old_mirror_not_the_source_hash() {
        // The character-select instance data moves by 0x400 between frames,
        // but each copy spans 0x600. The CPU can later restore the old bytes.
        let mut cache = StaticBufCache::new();
        for addr in [0xa300, 0xa700, 0xad00] {
            cache.upsert(StaticBufEntry {
                gpu_addr: addr,
                end: addr + 0x600,
                len: 0x600,
                live: true,
                synced: true,
                hash: 42,
                ..Default::default()
            });
        }
        cache.note_mirror_write(0xa700, 0x600);
        assert!(!cache.get_mut_live(0xa300).unwrap().synced);
        assert_eq!(cache.get_mut_live(0xa300).unwrap().hash, 42);
        assert!(cache.get_mut_live(0xa700).unwrap().synced);
        assert!(cache.get_mut_live(0xad00).unwrap().synced);
        cache.note_mirror_write(0xa300, 0x600);
        assert!(!cache.get_mut_live(0xa700).unwrap().synced);
    }

    #[test]
    fn static_buf_cache_tracks_stable_hits_mutations_and_range_invalidation() {
        let mut sc = StaticBufCache::new();
        let entry = StaticBufEntry {
            gpu_addr: 0x3_0000_0000,
            end: 0x3_0000_2000,
            len: 0x2000,
            hash: 0x1122_3344_5566_7788,
            probe_hash: 0x1122_3344,
            stable_hits: 1,
            last_batch: 1,
            synced: false,
            live: true,
            vk_buf: VK_NULL_HANDLE,
            poff: 0x100,
            ..StaticBufEntry::default()
        };
        sc.upsert(entry);
        assert_eq!(sc.live_count, 1);
        let hit = sc.get_mut_live(0x3_0000_0000).expect("live entry");
        hit.stable_hits = 2;
        hit.synced = true;
        assert_eq!(sc.get_mut_live(0x3_0000_0000).map(|e| e.synced), Some(true));

        // Overlapping invalidation drops only affected entry.
        sc.upsert(StaticBufEntry { gpu_addr: 0x3_0001_0000, end: 0x3_0001_1000, len: 0x1000, ..entry });
        assert_eq!(sc.live_count, 2);
        sc.invalidate_range(0x3_0000_1800, 0x100);
        assert!(sc.get_mut_live(0x3_0000_0000).is_none());
        assert!(sc.get_mut_live(0x3_0001_0000).is_some());
        assert_eq!(sc.live_count, 1);
    }

    #[test]
    fn pool_sync_and_dirty_pages_copies_only_dirty_4k_pages() {
        let mut cpu = vec![0xAAu8; 4096 * 3];
        let mut mapped = vec![0x00u8; 4096 * 3];
        let fake_vk_buf = 0x1234usize as VkBuffer;
        let mut pool = OuncePool {
            in_use: true,
            cpu: cpu.as_mut_ptr(),
            mapped: mapped.as_mut_ptr() as *mut core::ffi::c_void,
            size: cpu.len(),
            vk_buf: fake_vk_buf,
            vk_sz: cpu.len(),
            synced_pages: vec![0u64; 1],
            ..OuncePool::default()
        };
        unsafe {
            // Initial sync on page 0 and page 2 leaves page 1 untouched.
            assert!(pool_sync_pages_locked(&mut pool, 0, 128).is_some());
            assert!(mapped[..4096].iter().all(|&b| b == 0xAA));
            assert!(mapped[4096..8192].iter().all(|&b| b == 0x00));

            // Subsequent sync skips already-synced page 0 even if cpu changed without dirtying.
            cpu[0] = 0xBB;
            assert!(pool_sync_pages_locked(&mut pool, 0, 128).is_some());
            assert_eq!(mapped[0], 0xAA);

            // Marking page 0 dirty causes next sync to copy the updated page.
            pool_mark_dirty_pages(&mut pool, 0, 64);
            assert!(pool_sync_pages_locked(&mut pool, 0, 128).is_some());
            assert_eq!(mapped[0], 0xBB);
        }
    }

    #[test]
    fn find_pool_range_uses_sorted_pool_gpu_ranges() {
        let ranges =
            [(0x9_0000_0000, 0x9_0000_2000, 0), (0x9_1000_0000, 0x9_1000_3000, 3), (0x9_2000_0000, 0x9_2000_1000, 7)];
        assert_eq!(lookup_sorted_pool_range(&ranges, 0x8_FFFF_F000), None);
        assert_eq!(lookup_sorted_pool_range(&ranges, 0x9_0000_0000), Some((0x9_0000_0000, 0x9_0000_2000, 0)));
        assert_eq!(lookup_sorted_pool_range(&ranges, 0x9_0000_1FFF), Some((0x9_0000_0000, 0x9_0000_2000, 0)));
        assert_eq!(lookup_sorted_pool_range(&ranges, 0x9_0000_2000), None);
        assert_eq!(lookup_sorted_pool_range(&ranges, 0x9_0500_0000), None);
        assert_eq!(lookup_sorted_pool_range(&ranges, 0x9_1000_2800), Some((0x9_1000_0000, 0x9_1000_3000, 3)));
        assert_eq!(lookup_sorted_pool_range(&ranges, 0x9_2000_0FFF), Some((0x9_2000_0000, 0x9_2000_1000, 7)));
        assert_eq!(lookup_sorted_pool_range(&ranges, 0x9_2000_1000), None);
    }

    #[test]
    fn probe_hash_detects_start_middle_end_and_length_changes() {
        for &len in &[64usize, 256, 257, 4096, 131072] {
            let data: Vec<u8> = (0..len).map(|i| (i.wrapping_mul(37) ^ (i >> 3)) as u8).collect();
            let base = probe_hash_bytes(&data);
            if len <= 256 {
                assert_eq!(base, fast_hash_bytes(&data));
            }
            assert_ne!(probe_hash_bytes(&data[..len - 1]), base);
            let positions: Vec<usize> =
                [0, 256, 1024, 4096, 16384, 65536, len / 2, len - 1].into_iter().filter(|&p| p < len).collect();
            for pos in positions {
                let mut mutated = data.clone();
                mutated[pos] ^= 0x80;
                assert_ne!(probe_hash_bytes(&mutated), base, "pos={pos} len={len}");
            }
        }
    }

    #[test]
    fn static_buf_marks_churning_buffer_dynamic() {
        let mut sbc = StaticBufCache::new();
        let addr = 0x102ba_0000u64;
        sbc.upsert(StaticBufEntry {
            gpu_addr: addr,
            end: addr + 4096,
            len: 4096,
            hash: 1,
            probe_hash: 2,
            stable_hits: 1,
            last_batch: 1,
            churn_count: 0,
            dynamic: false,
            synced: false,
            live: true,
            vk_buf: VK_NULL_HANDLE,
            poff: 0,
        });
        let e = sbc.get_mut_live(addr).expect("live");
        for _ in 0..STATIC_DYNAMIC_CHURN_LIMIT {
            e.churn_count = e.churn_count.saturating_add(1);
            e.dynamic = e.churn_count >= STATIC_DYNAMIC_CHURN_LIMIT;
        }
        assert!(e.dynamic);

        sbc.invalidate_range(addr, 4096);
        assert!(sbc.get_mut_live(addr).is_none());
        let idx = sbc.find_slot(addr);
        assert!(idx.is_none());
        assert_eq!(sbc.entries[0].churn_count, 0);
        assert!(!sbc.entries[0].dynamic);
    }

    #[test]
    fn slice_cache_subrange_hit_respects_alignment_reserve_and_invalidation() {
        let mut sc = SliceCache::new_preallocated();
        let base = 0x102ba_0000u64;
        let total = 64 * 1024;
        sc.insert(base, total, 0x1000, 1);

        // Sub-ranges inside the uploaded 64 KiB slice hit with their relative offset.
        assert_eq!(sc.get(base + 0x8c0, total - 0x8c0, 1, 1), Some(0x1000 + 0x8c0));
        assert_eq!(sc.get(base + 0x960, total - 0x960, 1, 1), Some(0x1000 + 0x960));

        // Zero-padded short UBOs (reserve > size) never reuse a sub-range.
        assert_eq!(sc.get(base + 0x960, 64, 256, 256), None);

        // Strict alignment requirement rejects an unaligned sub-offset, while align=1 accepts natural alignment.
        assert_eq!(sc.get(base + 0x960, 1024, 256, 1), None);
        assert_eq!(sc.get(base + 0x960, 1024, 16, 1), Some(0x1000 + 0x960));

        // Invalidation inside the range drops the containing large slice.
        sc.invalidate_range(base + 0x900, 64);
        assert_eq!(sc.get(base + 0x8c0, total - 0x8c0, 1, 1), None);
        assert_eq!(sc.get(base + 0x960, total - 0x960, 1, 1), None);
    }

    #[test]
    fn static_buf_cache_subrange_hit_in_batch_and_invalidation() {
        let mut sbc = StaticBufCache::new();
        let base = 0x102ba_0000u64;
        let len = 64 * 1024usize;
        let fake_buf = 0x5678usize as VkBuffer;
        sbc.upsert(StaticBufEntry {
            gpu_addr: base,
            end: base + len as u64,
            len,
            hash: 11,
            probe_hash: 22,
            stable_hits: 3,
            last_batch: 7,
            synced: true,
            live: true,
            vk_buf: fake_buf,
            poff: 0x2000,
            ..StaticBufEntry::default()
        });
        let idx = sbc.find_slot(base).expect("inserted") as u32;
        sbc.note_batch_synced(7, idx);

        // Sub-range within same batch hits with relative pool offset.
        assert_eq!(sbc.find_containing_in_batch(7, base + 0x8c0, len - 0x8c0, 1), Some((fake_buf, 0x28c0)));
        // Wrong batch misses.
        assert_eq!(sbc.find_containing_in_batch(8, base + 0x8c0, len - 0x8c0, 1), None);
        // Alignment constraints are respected.
        assert_eq!(sbc.find_containing_in_batch(7, base + 0x8c0, len - 0x8c0, 256), None);
        assert_eq!(sbc.find_containing_in_batch(7, base + 0x8c0, len - 0x8c0, 16), Some((fake_buf, 0x28c0)));
        // Overlapping invalidation removes eligibility.
        sbc.invalidate_range(base + 0x900, 64);
        assert_eq!(sbc.find_containing_in_batch(7, base + 0x8c0, len - 0x8c0, 1), None);
    }
}
